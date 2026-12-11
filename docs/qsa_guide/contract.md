# QSA select prefill (Ascend override): behavioural contract

This is the contract of the Ascend override; the NVIDIA implementation follows
upstream vLLM. Performance numbers live in the optimization notes.

## Score

```
baseline: score_c = sum_h w_h * relu(qs_h * ks_c * (q_h . k_c)),  w_h = 1/sqrt(D)
ours:     ks_c * sum_h qs_h * relu(sum_d q . k)                    (no 1/sqrt(D))
```

bf16 uses `qs = ks = 1`; int8 supplies one `q_scale` per row/head and one
`k_scale` per column. `w_h`, `qs_h`, `ks_c` are positive, so the relu and the
constant factor can be pulled out of the sum; the selected set is the same.
Visibility is `[0, min(visible, width))`; output is the compressed-column
index, padded with `-1`.

## Boundaries

These are contract-level differences, not bugs.

1. **`visible` is a precondition, not validated.**
   `visible <= min(page-table capacity, ceil(max_seq_len / compress_ratio))`.
   The score kernel writes `min(visible, width)` columns, but top-k uses the
   raw `visible` (seg-sort `row_ends`, radix `N`; radix clamps its `msl` to the
   logits width but not `N`). A larger `visible` therefore makes top-k read
   past the chunk's row. Top-k only reads: it never writes out of bounds and
   never corrupts neighbouring rows or inputs.

   How far it reads depends on the scratch bucket. Prefill passes `slack=0`
   and the logits buffer is `_scratch_rows(chunk_rows)` (rounded up to 64):
   - `chunk_rows` exactly fills the bucket (e.g. 256) -> the last row can read
     past the allocation;
   - the bucket has padding (e.g. 195 -> 256) -> the stray columns stay inside
     the padding rows: wrong result, but memory-safe.

   The only defence is this caller precondition. The kernel does not clamp
   `visible`: that would need a device reduction per row.
2. **Tie order is unspecified.** Returned indices are not guaranteed sorted by
   score, nor stable across calls or kernels. The packed tile sums the four
   heads with explicit adds, the per-row body uses `tl.sum`, and the decode
   reuse path multiplies `1/sqrt(D)` and sums in another order, so scores can
   differ by a few ulps and the tie landing can move.
3. **`1/sqrt(D)` is omitted.** Multiply by it yourself for a numeric comparison
   with the baseline; the selected set does not change. The decode reuse path
   does multiply, so scores are not bit-identical across paths.
4. **int8 scales must be finite and non-negative, and the exact formula is**
   `int8 x int8 -> INT32 dot -> FP32 q_scale per head -> relu -> head sum ->
   FP32 k_scale`. This is not an FP16 pre-dequant. A negative `q_scale` breaks
   `relu(dot * qs) == relu(dot) * qs`; the operator does not validate it at
   runtime (that would need a device sync).

## Reference

`tests/test_qsa_select_paged_prefill.py::ascend_reference_scores` implements the
formula above. The Ascend suites compare the selection against it (capture
ratio), not against CANN per index: `npu_lightning_indexer` is a performance
baseline only and is not promised to match index by index.
