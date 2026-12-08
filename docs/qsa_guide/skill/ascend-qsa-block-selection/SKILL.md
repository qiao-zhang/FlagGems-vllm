---
name: ascend-qsa-block-selection
description: >
  Implement and optimize QSA-style block selection on Ascend 910B with Triton:
  score a packed query against a paged, compressed K cache, then select the top-k
  logical columns. Trigger on QSA select, decode/prefill block selection, grouped
  score+select, seg-sort / persistent_topk routing, page-aligned score tiles,
  M/N padding, page lanes, sync_block handshakes, top-k fusion, 910B kernel
  tuning, paged compressed cache selection, or "make indexer selection faster".
---

# QSA block selection on Ascend (Triton)

A QSA-style selector is small on math and heavy on data movement:

```
score[r, c] = ( Σ_h relu( q[r,h,:] · k[page(c), token(c), :] ) ) / sqrt(D)
top-k over c < visible[r]  →  block_indices[r, 0:k]
```

`c` is a **logical column** (`page = c / page_size`, `token = c % page_size`),
`physical = page_table[request, page]`. The output stores columns, never pages.

This skill is the distilled playbook from building the FlagGems-vllm QSA
decode/prefill operators end-to-end (correctness + CANN-baseline performance).
The long-form material lives in `docs/qsa_guide/` of that repo:
`00`–`10` concepts, `optimizations/*` per-change records, `walkthrough/*` code tours.

---

## 0. When this applies

Use it when you have:

- a paged cache with **compression** (one page = N tokens bucketed into 1 vector),
- a score that is a **sum of per-head relu dots**, then a **top-k over columns**,
- Ascend 910B + Triton (FlagTree/triton-ascend), bf16 and/or int8.

It also transfers to any "cheap score + expensive selection" kernel on Ascend:
the grouped/handshake ideas are generic.

Do **not** start from the optimizations if correctness is still moving. The
order below assumes a working, bit-accurate baseline.

---

## 1. Thirty-second cost model

| quantity | formula | deployment value |
| --- | --- | --- |
| columns | `pages × page_size` | 88 × 192 = 16896 |
| block_topk | `token_topk / compress_ratio` | 2048 / 4 = 512 |
| MAC per page (decode) | `heads × D × page` | 4×128×192 = 98,304 |
| K bytes per page | `page × D × elt` | 192×128×2 = 48 KiB bf16 |
| arithmetic intensity | `2·MAC / bytes` | **4 FLOP/B** (decode) |
| same, prefill packed 16 rows | `2·4·16·128·192 / 48KiB` | **64 FLOP/B** |

The cube:HBM ratio on 910B is on the order of **100+ FLOP/B**, so decode is
bandwidth/latency bound, not compute bound. Reverse-check from a measurement:
512 rows, average ~65 visible pages, 48 KiB/page ⇒ ~1.6 GB; a ~0.95 ms score
kernel implies **~1.7 TB/s**, the same order as HBM peak.

**Rule of thumb**: if a change does not reduce bytes, handshakes, or launches,
it will not move the needle. "Faster math" is almost never the answer here.

---

## 2. Decision tree

```
Is the kernel slower than expected?
├─ Compute AI = 2*MAC/bytes. If AI << 100 FLOP/B  → reduce bytes:
│    • BLOCK_N = page width (16-aligned), not next_pow2
│    • unmasked interior loads (gate on PAGE_SPAN / pool size)
│    • int8 instead of bf16 (halves bytes; check epilogue cost)
├─ Is the top-k on the critical path?  → fuse selection into scoring (grouped):
│    • store relu'd products per group, sort per group, merge
│    • hand-written sync_block per group (needs PATCH_V4)
├─ Is the batch tail dominated by one unlucky row?  → page/group lanes
├─ Does one page of K serve only one query row?  → pack 16 rows (prefill)
├─ Too many launches at small batch?  → chunk budget, skip owners,
│    cache row_starts, direct seg-sort route (3 launches)
└─ Only then: unroll / num_stages / num_warps sweeps (last 3–5%)
```

Measure each step with an **interleaved same-process A/B** (see §6).

---

## 3. Playbook (ordered by payoff)

### 3.1 Make the score tile the page: `BLOCK_N = page_size`

A 192-column page padded to `next_pow2 = 256` reads, dots, and fixpipes 64 dead
rows (**+33%**). A plain `tl.dot` accepts N=192 (16-aligned); the old "N must be
a power of two" belief came from a **TensorView gather** limitation, not dot.

- decode bf16: −9%…−16%; prefill bf16: **−17%…−33%**, int8 −9%…−26%.
- 192 also makes `PAGE_SPAN = 1`, which unlocks the unmasked load for all pools.

### 3.2 Never pad M beyond the real heads

`tl.dot`'s M only has to cover the real rows; the cube pads M to its fractal
internally. Padding 4 heads to 16 quadruples the **epilogue and fixpipe**
(relu, int32→fp32, q_scale multiply, head reduce run on 16 rows).

- pad = `max(4, next_pow2(heads))` on 910B; keep 16 elsewhere until verified.
- decode score: int8 **−12.0%**, bf16 −3.4%; logits bit-identical.
- prefill: 18-case mean 1.023x bf16 / 1.075x int8; grouped rows unaffected
  (their M is `GROUP_ROWS`, not heads).

### 3.3 Drop the mask on interior pages

Masking is per-lane predicates; an unmasked load is one descriptor. Only the
last `PAGE_SPAN = ceil(BLOCK_N/page_size)` pages can run past the cache.

```python
if INTERIOR_UNMASKED and clamped_page <= num_pages - PAGE_SPAN:
    keys = tl.load(k_ptrs)                      # one descriptor
else:
    keys = tl.load(k_ptrs, mask=offs_p[:, None] < PAGE_SIZE, other=0.0)
```

- 256 tile: +25% bytes, wins only while K is cache-resident (2712 pages +7%,
  16384 −4%); gate at ~8192 pages.
- 192 tile: span 1, same bytes ⇒ enable for both dtypes, all pools
  (int8 **−5.0…−7.1%**, bf16 neutral).

### 3.4 Fix the epilogue before tuning knobs

- bf16: `libdevice.relu(x)` lowers into fixpipe `pre_relu` (free);
  `tl.maximum(x, 0.0)` lowers to `maxnumf` = vmax + vcmp/vsel and **blocks the
  fusion**.
- int8: relu on the exact **int32** dot; scales are positive so
  `relu(dot)·qs·ks = relu(dot·qs·ks)`. Apply `k_scale` **after** the head sum
  (`Σ_h d_h q_h · ks = (Σ_h d_h q_h)·ks`), and replace `/sqrt(D)` by a
  precomputed reciprocal.
- measured int8 epilogue alone: kernel mean 0.582 → **0.703** speedup
  (rows 512: 2.36 → 1.89 ms).

### 3.5 Page lanes for batch tail

When `rows >= cores`, split each row's page stream across `grid[1]` lanes
(`for page in range(pid1, pages, num_lanes)`). Rows' `visible` differ up to 2×,
so the batch ends on the unluckiest row otherwise.

| case | lanes | effect |
| --- | --- | --- |
| bf16 wide | 2 (mid 48–79 rows: 3) | −6%…−10% |
| int8 rows ≥ 256 | 1 | −1.7%…−3.5% |
| lanes = 8 | — | +20% (do not) |
| rows < cores | `min(8, cores//rows)` | one-row decode still fills the device |

### 3.6 Fuse selection into scoring (grouped) — the big one

The separate top-k can only start after every score is written: it is always on
the critical path. Store the relu'd products of a **2048-column group** (10
pages) in GM; the vector side sums heads, sorts 2048 → 512 candidates, and the
sort overlaps the next group's dots.

```python
for g in tl.static_range(0, GROUPS):          # g must stay constexpr
    if g % GSPLIT == tl.program_id(1):
        ... 10 pages: dot → store [4, 192] at (row,g) slot offset i*192 ...
        al.sync_block_set("cube", "vector", 1 + g, PIPE_FIX, PIPE_MTE2)
        al.sync_block_wait("cube", "vector", 1 + g, PIPE_FIX, PIPE_MTE2)
        x = load slot; score = sum(x); sort(score); store 2*TOPK proposals
```

Rules that make it correct:

- **one workspace slot per (row, group)** (144 MiB fp32 at 512 rows; bf16 opt-in is 72) — no overwrite races;
- **event id = 1+g must be compile-time** (static loop); a dynamic `g` silently
  breaks the handshake (capture drops to 0.674);
- group count must be 8–9: the shared merge is exact only to 7 ways, and a
  one-kernel three-level merge faults;
- 8 groups: `got_b` already holds group 8 — do **not** pass its length as a third
  way (double merge; latent until rows < 56 started using the path);
- `GSPLIT=2` (CTA0 groups 0/2/4/6/8, CTA1 1/3/5/7) lowers the row threshold
  from ~56 to **8**;
- manual sync needs the bytecode-v4 patch; scope it to this kernel's compilation
  and fall back to the auto-sync form on failure.

Measured: manual sync −18%…−22.6% at 128–512 rows; group lanes −6.7%…−17.7% at
8–64 rows; fused merge −0.4%…−4%.

### 3.7 Route wide batches around the ~11-launch top-k pipeline

Shared `top_k_per_row_prefill` switches to a threshold pipeline past 64 rows.
Call its seg-sort route directly: pad + sort + merge = **3 launches** instead of
4 (persistent) or ~11.

Guards (re-check them; it is a private API): `k == 512`, `columns <= 32768`,
`segs <= 7` (**8 segments silently drops part of the answer**), props scratch
`rows·slots·2k·4 <= 96 MiB`. Any failure → set a process-wide flag and fall
back to `persistent_topk`, warn once.

Measured: top-k 186→130 us (128 rows), 574→457 us (512 rows); decode mean
0.692→0.724 bf16, 0.854→0.891 int8.

### 3.8 Prefill: pack 16 rows of one request

For dql > 1, consecutive rows share the page table. A `[16, 128] × [128, 192]`
dot computes 16 rows against one page of K: **K bytes /16**, arithmetic intensity
4 → 64 FLOP/B. Four heads are done separately and summed element-wise
(`[G,4,BN]` reduce scalarizes on this backend).

- `GROUP_ROWS = 16` because q 16 KiB + K 64 KiB + acc 16 KiB + tmp 16 KiB
  ≈ 116 KiB of 192 KiB UB; 32 rows does not fit;
- per-request tiling: a tile never mixes requests; the `rows % 16` tail falls back
  to the per-row body;
- one store of `[16, 192]` (12 KiB) instead of 16 × 768 B.

### 3.9 Host-side wins that are easy to miss

- chunk by budget, not by a fixed 16/32 rows: `min(rows, 512MiB/(width·4),
  128MiB/20480)` → a 512-row batch becomes 1 launch instead of ~80;
- size the top-k workspace by rows (20,480 B/row) — persistent_topk's radix route
  does not offset later batches, so an undersized workspace silently keeps stale
  rows;
- skip the owners kernel when `max_query_len == 1` (identity) or the grouped
  kernel will be used (it reads `query_start_loc` only);
- cache the all-zero `row_starts` buffer (one launch, ~137 us at small batches);
- `@triton.jit(do_not_specialize=[...])` on shape scalars to avoid recompiles;
- skip scoring rows whose `visible <= block_topk` (top-k's trivial route).

### 3.10 Reuse across operators when the workload matches

`dql=1` prefill chunks **are** the decode workload (one row per request,
8–9 groups). Calling the decode grouped op per chunk lifts the 18-case prefill
bf16 mean 1.289 → **1.360** (512×16896: 0.845 → 1.059). Gate on bf16, k=512,
width ≥ 15360, rows ≥ 8, H ≤ 16, capacity ≤ 17280; wrap in try/except so the
operator still works when the other module is absent.

---

## 4. Invariants (break these and you get silent wrong answers)

1. `columns = page_table.shape[1] * page_size`; `visible` and `block_indices`
   are in **columns**, not pages.
2. `block_indices.stride(0) == block_topk` (kernels address `row * TOPK`).
3. innermost stride must be 1; otherwise the dot scalarizes.
4. `page_table` out-of-range values are out of contract; clamp + `live` mask
   keeps the read in bounds but the result is "page 0".
5. `persistent_topk` accepts `k ∈ {512, 1024, 2048}` only.
6. A top-k over a union is the merge of per-segment top-k — only if every
   segment contributes its **valid length**, and 8 segments are excluded.

---

## 5. Top pitfalls (symptom → cause → fix)

| symptom | likely cause | fix |
| --- | --- | --- |
| all tests pass but perf is the fallback's | a swallowed exception rerouted the path | assert the route taken; env switch to force each |
| only 8-segment widths wrong | shared merge holds 7 ways | route `segs == 8` to persistent_topk |
| capture 0.674 at small rows | 8-group double merge, or dynamic sync event id | `N_REST == 1` branch; static `1+g` |
| int8 slower than bf16 at same bytes | epilogue dominates | relu-on-int32, factor k_scale, one reciprocal |
| "N must be pow2" | TensorView gather limit misattributed to dot | plain dot accepts 192 |
| stalled/incorrect grouped at 2 lanes | auto-sync path reuses one slot | `GSPLIT=1` unless manual sync |
| silent stale rows past ~61 | undersized top-k workspace, no batch offset | 20,480 B/row, cap 128 MiB |
| `LLVM ERROR: Unknown PIPE!` | `tl.dot` + any TLE op in one kernel | keep them in separate kernels |
| `sync_block_*` fails to compile | CANN 9.2.1 cannot parse v6 bytecode | run under the v4 patch runner |
| benchmark numbers move between branches without code change | kernel source hash changed → recompile / drift | interleaved A/B in one process, same cache dir |

Fuller list: `references/pitfalls.md`.

---

## 6. Measurement discipline

- **Interleaved A/B in one process**: alternate the two variants per iteration,
  take median of ≥3 rounds. Cross-process drift on a shared box is ±5–12%.
- Report the **route that was taken**, not just time. A 1.0x result often means
  "the fast path never ran".
- Correctness for selection is **set/capture**, not elementwise equality: ties
  legitimately reorder. Bit-identical scores are a stronger claim and worth
  checking when you only change a tile.
- Kernel mode (`do_bench_npu` sums kernel durations) vs operator mode (includes
  dispatch/allocations) answer different questions; state which one.
- Compile cost is real: first call per shape/dtype recompiles; do not switch
  worktrees/branches while a benchmark is running (Triton source hash).
- **Diff the environment before blaming the code**: `flag_gems` exports
  `TRITON_ALL_BLOCKS_PARALLEL=1`, which drops multi-stage pipelining and costs
  ~13%. Whether it is still set at your kernel's compile depends on import
  order. Print it, then scope a pop/restore around your own compile window
  (`references/tooling.md`).

---

## 7. Toolbox

- `docs/qsa_guide/assets/run_with_bytecode_patch.py` — run any pytest/bench under
  the bytecode-v4 patch (`PATCH_V4=1`); required for `sync_block`.
- Env switches: `FLAGGEMS_ASCEND_QSA_GROUPED_SYNC=0` (force auto-sync / disable
  grouped), `FLAGGEMS_ASCEND_QSA_TOPK=persistent` (force top-k fallback),
  `VLLM_QSA_NO_GROUP=1` (prefill per-row), `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`.
- Reference code map: `references/code-map.md`.

---

## 8. References

- [`references/hardware-model.md`](references/hardware-model.md) — 910B units,
  fractals, UB, fixpipe, DMA, the cost formulas.
- [`references/shape-and-layout.md`](references/shape-and-layout.md) —
  coordinates, strides, padding/grouping/packing equivalence, worked example.
- [`references/optimization-playbook.md`](references/optimization-playbook.md) —
  each technique with the real code pattern and measured effect.
- [`references/pitfalls.md`](references/pitfalls.md) — every trap hit in this
  project, with symptom and fix.
- [`references/tooling.md`](references/tooling.md) — triton-ascend quirks, error
  signatures, profiling and benchmark harnesses.
- [`references/measurement.md`](references/measurement.md) — A/B protocol,
  capture metric, reporting template.
- [`references/code-map.md`](references/code-map.md) — FlagGems-vllm QSA file
  map and the long-form docs.
