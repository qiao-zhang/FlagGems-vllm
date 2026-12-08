# Measurement protocol

## Why the protocol matters

On a shared 910B box, the same kernel can differ **±5–12% between processes**.
Any claim of the form "A is faster than B" must come from an interleaved,
same-process comparison; otherwise you are measuring the machine, not the code.

## The only acceptable A/B

```
build both variants in one process (compile both shapes/dtypes first)
for round in 1..3:
    alternate: tA = bench(A); tB = bench(B)
    record median per variant
report tA/tB, plus per-shape deltas
```

- `do_bench_npu(fn)` already warms up; 3 medians is enough for a 1–2% effect,
  1 round is enough for >5%.
- Compile first, time second: first-call compilation is seconds and hides the
  effect.
- Keep the same `TRITON_CACHE_DIR` for A and B unless the code differs; a source
  change re-hashes and recompiles.

## Kernel mode vs operator mode

| mode | includes | use for |
| --- | --- | --- |
| kernel | sum of kernel durations | tile/epilogue/grouped changes |
| operator | dispatch, allocations, launches | chunking, workspace, route changes |

Host wins (skip owners, cached row starts, one chunk) are invisible in kernel
mode. Quote both when a change touches launches.

## Selection correctness

- Compare **capture**: overlap of the selected set with the reference top-k,
  divided by k. Ties legitimately reorder; worst observed 0.999992.
- When only a tile/padding changed and the math is unchanged, demand
  **bit-identical logits or block_indices** (maxdiff 0.0). This is a stronger
  and cheaper check than tolerance.
- Structural assertions: every index `< visible` or `-1`; lengths match.

## Reporting template

```
change: <one line>
route:  <which path actually ran; env switch used to force it>
shapes: <rows × dql × columns, dtypes>
A/B:    interleaved, N rounds, median
kernel: A=x us  B=y us  Δ=z%
op:     A=...   B=...
correctness: capture / bit-identical / tests
caveat: <pool size, SKU gate, compile patch>
```

## Reference numbers from the project (for calibration)

| measurement | value |
| --- | --- |
| decode 14-shape mean (bf16/int8) | 0.986–1.008 / 0.999–1.004 vs CANN (fp32 workspace) |
| prefill 18-case mean | bf16 1.377 / int8 1.457 on the working tree; 1.305 / 1.449 without decode reuse |
| decode score, 512 rows | ~0.95 ms, implied ~1.7 TB/s |
| int8 epilogue alone | 0.582 → 0.703 |
| grouped manual sync | −18…−22.6% |
| seg-sort direct | top-k −20…−25% |
| 192 tile | decode bf16 −9…−16%; prefill −17…−33% |

Numbers are for orientation only; re-measure on your box before quoting.

## Common measurement mistakes

1. Comparing two runs minutes apart on a shared machine.
2. Switching branches/worktrees while a benchmark is running (Triton reads
   kernel source by path at compile time).
3. Reporting only the mean when one shape regressed; always show per-shape.
4. Forgetting the compile patch (`PATCH_V4`) so the "fast" variant silently
   compiled a fallback.
5. Quoting kernel numbers as end-to-end.
