# Pitfalls: every trap hit while building this, with the fix

Grouped by where they bite. "Silent" means tests pass and only the numbers (or a
capture check) reveal it.

## A. Routing / silent fallbacks

| # | symptom | cause | fix |
| --- | --- | --- | --- |
| A1 | Perf equals the fallback, tests green | an `except` swallowed a `NameError`/compile failure and routed to `persistent_topk` | assert the route taken (call counter, warning, env switch); run A/B with the fast path forced |
| A2 | 8-segment widths slightly wrong | shared merge's second level holds 7 ways; 8 segments drop part of the last way (capture 0.9978) | exclude `segs > 7` in the route predicate |
| A3 | one vocab size permanently slow | a compile failure added the vocab to a bad-vocab set | expected; clear the set if the kernel is fixed |
| A4 | grouped "on" but time unchanged | predicate fails on a sub-condition (block_topk≠512, rows<8, int8, non-contiguous) | log/assert the geometry tuple; test each predicate |
| A5 | capture 0.674 at small rows | 8-group double merge, or a dynamic sync event id | `N_REST == 1` branch; keep `g` in `tl.static_range` |
| A6 | prefill silently slower after branch split | decode module absent ⇒ reuse falls back | expected and reported; or vendor the helper (loses independence) |

## B. Math / merge

| # | symptom | cause | fix |
| --- | --- | --- | --- |
| B1 | groups > 7 merge wrong | shared merge exactness limit | QSA's own pair/final merge; never one-kernel 3-level merge (faults) |
| B2 | 8th group merged twice | `got_b` already contains group 8, passed again as `N_REST` | `if N_REST == 1: use got_a/got_b` |
| B3 | tie-heavy shapes differ from reference | unstable tie-break across sort implementations | compare capture/set, not elementwise; worst seen 0.999992 |
| B4 | int8 scores wrong sign/magnitude | relu applied after scales (rounding), or k_scale inside the head sum | relu on int32; `qs` per head, `ks` per column |
| B5 | `relu` costs 3 extra vector ops | `tl.maximum(x, 0.0)` → `maxnumf` | `libdevice.relu` (fixpipe pre_relu) |
| B6 | near-tie top-k differs from the exact path | bf16 grouped workspace rounds per-head products before the sum | fp32 workspace (default), or declare bf16 approximate |

## C. Shapes / coordinates

| # | symptom | cause | fix |
| --- | --- | --- | --- |
| C1 | output off by one page | `visible` treated as pages | it is columns; `pages = cdiv(visible, page_size)` |
| C2 | indices point at wrong tokens | physical page written out instead of logical column | store `c`, not `p` or `physical` |
| C3 | wrong row written | `block_indices.stride(0) != k` | contract check in host |
| C4 | dot scalarizes / very slow | strided or gathered operand | contiguous innermost dim; affine blocks |
| C5 | N=192 "not allowed" | belief inherited from TensorView gather | plain dot accepts 16-aligned N |
| C6 | packed tile reads past cache | unmasked load with `BLOCK_N > page_size` and no span check | gate on `physical <= num_pages - PAGE_SPAN` |
| C7 | grouped rows scored zero when `query_start_loc[0] > 0` | kernel indexes packed buffers with raw offsets | rebase every request on `starts[0]` |

## D. Host / workspace

| # | symptom | cause | fix |
| --- | --- | --- | --- |
| D1 | rows past ~61 keep stale values | 1 MiB top-k workspace; radix batches do not offset | size 20,480 B/row, cap 128 MiB |
| D2 | workspace thrash / OOM | exact-row cache keys | bucket rows to a power of two; byte budget |
| D3 | owners launch wasted | grouped kernel never reads owners | one shared `_would_group` predicate; skip build |
| D4 | `torch.zeros` per call | row_starts rebuilt | cache per (device, rows) |
| D5 | recompiles per shape | shape scalars specialized | `@triton.jit(do_not_specialize=[...])` |
| D6 | chunk too large | only the logits budget considered | also bound by top-k workspace and dtype |
| D7 | serving RSS/HBM grows over hours | exact-row workspace caches | bucket rows (64) + byte budget + LRU (done) |

## E. Compiler / toolchain

| # | symptom | cause | fix |
| --- | --- | --- | --- |
| E1 | `LLVM ERROR: Unknown PIPE!` in 0.3 s | `tl.dot` + any TLE op (`sort_1d_pack`, `sync_block`) in one kernel | separate kernels; or scope the v4 patch |
| E2 | v6 bytecode parse error | CANN 9.2.1 bishengir cannot parse `sort + sync_block + dot` | run under `run_with_bytecode_patch.py` (`PATCH_V4=1`) |
| E3 | `vector core exception`, `rtDeviceSynchronizeWithTimeout` | illegal vector op (e.g. grid≥80 half-segment) or a real out-of-bounds | rerun single case; check grid/UB; device may need reset |
| E4 | device wedged after a crash | pending context | wait/reset (`npu-smi info`, new process with `ASCEND_RT_VISIBLE_DEVICES`) |
| E5 | UB overflow at compile | q+K+acc+tmp > 192 KiB | 16 rows not 32; 192 tile not 256 |
| E6 | TensorView gather fails | non-pow2 N, cbuf/ub target | cannot feed dot; do not build on it |
| E7 | same code, new base, **~13% slower** | `flag_gems < 5.5.0.dev1` leaks `TRITON_ALL_BLOCKS_PARALLEL=1` at import (fixed in `f383bce35c`) → no pipeline | upgrade FlagGems; if stuck, scope a pop/restore (`tooling.md`, `09.10`) |
| E8 | compile never finishes (10–40 min, 100% CPU) | int8 dot / odd epilogue + `sort_1d_pack` in one kernel | not fixable from Triton on this bishengir; keep the two-kernel route |
| E9 | every compile suddenly slow | orphaned `bishengir-compile` from a killed run | `ps -eo pid,etime,pcpu,args \| grep bishengir`, kill it |
| E10 | `vector core exception` right after replacing the env pop with `enable_auto_blockify=False` | the TTIR pass reads the env itself; kernel blockified, launcher not | keep the env pop; the option only fixes the cache key (`09.10.1`) |

## F. Measurement

| # | symptom | cause | fix |
| --- | --- | --- | --- |
| F1 | numbers move ±10% between runs | shared box / different process | interleaved same-process A/B, median of 3 |
| F2 | "branch is slower" with identical code | switched branches mid-run; Triton re-hashed sources | never switch worktrees while benchmarking; same cache dir |
| F3 | 1.0x after a real change | fast path not taken (A1) or kernel time dominated by a fallback stage | print the route; measure stages separately |
| F4 | microbenchmark says faster, end-to-end not | kernel mode vs operator mode | report both; host launches matter at small batch |
| F5 | profiler slows everything | `mspti` missing → torch_npu profiler fallback | expect parse overhead; do not mix with timing runs |
