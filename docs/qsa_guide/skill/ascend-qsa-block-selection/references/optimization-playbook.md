# Optimization playbook (with code patterns and measured effects)

All numbers are same-process interleaved A/B on 910B4 unless stated; the CANN
`npu_lightning_indexer` is the baseline where a speedup is quoted.

## 1. Page-aligned N

```python
page_size = k_cache.shape[1]
block_n = page_size if page_size % 16 == 0 else triton.next_power_of_2(page_size)
block_n = min(_SCORE_MAX_BLOCK_N, max(128, block_n))      # 192
```

Why: a 192 page padded to 256 reads/dots/fixpipes 64 dead rows (+33% bytes).
Plain `tl.dot` accepts 192. Effects: decode bf16 −9…−16%, prefill bf16
−17…−33%, int8 −9…−26%. When `BLOCK_N == page_size`, `PAGE_SPAN = 1`.

Caveats: >256 pages still tile inside the page body; non-16-aligned widths fall
back to pow2; re-sweep unroll/lanes afterwards.

## 2. M = real heads

```python
def pad_heads(device_index, heads):
    wide = max(16, triton.next_power_of_2(heads))
    narrow = max(4, triton.next_power_of_2(heads))
    if narrow >= wide: return wide
    return narrow if is_910b(device_index) else wide
```

Effects: decode score int8 −12.0%, bf16 −3.4%, logits maxdiff 0;
prefill 18-case mean 1.023x bf16 / 1.075x int8.

## 3. Unmasked interior K

```python
PAGE_SPAN = (BLOCK_N + PAGE_SIZE - 1) // PAGE_SIZE
if INTERIOR_UNMASKED and clamped_page <= num_pages - PAGE_SPAN:
    keys = tl.load(k_ptrs)                                  # one descriptor
else:
    keys = tl.load(k_ptrs, mask=offs[:, None] < PAGE_SIZE, other=0.0)
```

Gate: contiguous cache, `tiles_per_page == 1`, and
`num_pages <= 8192 or BLOCK_N == page_size` (192 ⇒ span 1, same bytes).
Effects: 256 tile +7% at 2712 pages, −4% at 16384; 192 tile int8 −5.0…−7.1%,
bf16 neutral. Lesson: an "int8 regresses +5%" result measured under M=16 flipped
after the epilogue shrank — re-measure switches after structural changes.

## 4. Epilogue

```python
# bf16
score = tl.sum(libdevice.relu(prod), axis=0)
# int8: relu on exact int32, q_scale per head, k_scale once per column
prod = tl.maximum(tl.dot(qt, tl.trans(keys), out_dtype=tl.int32), 0).to(tl.float32)
score = tl.sum(prod * qs[:, None], axis=0) * ks
inv = 1.0 / score_divisor
```

Effects: int8 kernel mean 0.582 → 0.703; per shape −15…−24%. `tl.maximum`
lowers to `maxnumf` (3 vector ops) and blocks fixpipe `pre_relu`; `libdevice.relu`
folds into fixpipe.

## 5. Page lanes

```python
grid0 = min(rows, cores)
lanes = 2
if not is_int8 and cores <= rows < GROUPED_MIN_ROWS: lanes = 3
if is_int8 and rows >= 256: lanes = 1
grid1 = lanes if rows >= cores else max(1, min(8, cores // grid0))
grid = (grid0, grid1)
```

Kernel loop: `for page in range(tl.program_id(1), pages, tl.num_programs(1))`.
Effects: 4 lanes −9.6/−7.7/−8.2% at 256/320/512; final tuning 2 lanes (mid 3),
int8 1 lane ≥256; 8 lanes +20%. `rows < cores` uses `cores//rows` capped at 8.

## 6. Grouped score+select

Geometry: `GP = 2048 // page_size` (10), `group_cols = 1920`, `groups = 9`,
`slots = groups + 2`.

```python
for g in tl.static_range(0, GROUPS):
    if g % GSPLIT == tl.program_id(1):
        for i in tl.range(0, n_here, loop_unroll_factor=UNROLL):
            ... dot per page; store relu'd [PAD_HEADS, BLOCK_N] at slot + i*PAGE_SIZE ...
        al.sync_block_set("cube", "vector", 1 + g, PIPE_FIX, PIPE_MTE2)
        al.sync_block_wait("cube", "vector", 1 + g, PIPE_FIX, PIPE_MTE2)
        x = tl.load(slot)                 # [PAD_HEADS, SEG]
        score = tl.sum(x, axis=0)         # invalid -> -inf
        proposals = sort_1d_pack(score, ..., TOPK, g*GROUP_COLS, ...)
        tl.store(props + (row*SLOTS + g)*2*TOPK, proposals)
```

Workspace: `rows × groups × PAD_HEADS × SEG × 4B` = 144 MiB at 512 rows
(fp32 by default; bf16 is an explicit opt-in that rounds each head's product
before the head sum and can invert near-ties).
Effects: auto-sync −5% (sort still on the path); manual sync −18%…−22.6%
(fp32 workspace costs ~7% at 512 rows vs bf16, paid for exact scores);
`GSPLIT=2` extends the path down to 8 rows (−6.7%…−17.7%); fused pair/final merge
−0.4%…−4%. Needs PATCH_V4 for `sort + sync_block + dot`.

## 7. Direct seg-sort route

```python
def can_direct(rows, width, k):
    if k != 512 or width > SEGSORT_MAX_VOCAB: return False
    seg_len = SEGSORT_SEG if width <= 8*SEGSORT_SEG else 2*SEGSORT_SEG
    if cdiv(width, seg_len) > 7: return False        # 8 segments inexact
    slots = segs + (1 if segs > 4 else 0)
    return rows * slots * 2 * k * 4 <= 96 * 1024 * 1024
```

3 launches (pad+sort+merge) instead of 4 (persistent) or ~11 (threshold route).
Any failure: disable for the process, warn once, fall back.
Effects: decode top-k 186→130 us (128 rows), 574→457 us (512); decode mean
0.692→0.724 bf16 / 0.854→0.891 int8; prefill top-k 1.10–1.35x.

## 8. Prefill packing

```python
for request in range(pid, NUM_REQUESTS, grid0):
    for group in range(full):
        q0..q3 = load [16,128] per head
        for page in visible pages:
            keys = block_ptr [192,128] -> [128,192]
            prod  = relu(dot(q0,kt)); prod += relu(dot(q1,kt)); ...
            store [16,192] at Out + rows[:,None]*width + columns[None,:]
    per-row tail for rows % 16
```

Effects: K read 16× less (129 MiB → 8.1 MiB for a 64-row request at 43 pages);
AI 4 → 64 FLOP/B; measured 1024-row case 944.6 us vs CANN 1186.4 us.
UB budget: q 4×4 KiB + K 64 KiB (256 tile; 48 at 192) + acc 16 KiB + tmp 16 KiB
≈ 112–116 KiB of 192 KiB ⇒ `GROUP_ROWS=16`, not 32.

## 9. Host-side

```python
chunk_rows = min(rows, budget_mb*MiB // (width*4))                 # 512 MiB
chunk_rows = min(chunk_rows, TOPK_WS_MAX // 20480)                 # 128 MiB
identity = max_query_len == 1 and page_table.shape[0] == rows
grouped  = single_chunk and _would_group(...)
owners   = None if (identity or grouped) else build_owners(...)
```

Effects: 512-row batch ~80 launches → 1; skip owners −15.1% at 32 rows;
skip fully-selected rows −3.3% at width 768 (mixed batch); cached zero
`row_starts` saves ~137 us at small batches.

## 10. Reuse decode grouped for dql=1 prefill

Gate: bf16, k=512, width ≥ 15360, rows ≥ 8, H ≤ 16, capacity ≤ 17280, contiguous.
Effect: prefill 18-case bf16 mean 1.289 → 1.360; weakest case 0.845 → 1.059.
Wrap the import/call in try/except so the operator survives without the decode
module (that fallback costs the −21…−23% on those shapes).

## 11. Knob sweeps (last)

- `unroll`: bf16 4 (8 costs +25% at 512, 16 fails); int8 16 for rows ≥ 32, 8 below.
- `num_stages=1` after M shrank; unroll and stages must move together.
- `num_warps`: 1/2/4/8 noise-level — not a lever.
- `k_scale` path for int8: not a lever (K is byte-bound).
- Grid waves: 40 blocks (2×20) is −5% vs 20 for prefill; decode rows=1 regresses.

## 12. What did NOT work (don't repeat)

- Full fusion of score+select in one kernel (needs a 3-level merge; faults).
- Fused sort+merge in one kernel for all group counts (shared UB scratch).
- TensorView gather to feed dot (non-pow2 N, cbuf/ub only).
- `sub_vec_id` split of one row across two AIVs.
- fixpipe dequant for int8 (HW has VDEQF16; HIVM IR does not expose it).
- decode `make_block_ptr` (mask is constant, address math already cheap).
- Radix/histogram selection (selection is ~25–40%, not the bottleneck).
