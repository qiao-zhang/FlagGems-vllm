# Code map (FlagGems-vllm, branch `qsa_pad_plus_topk`)

## Layering

```
flaggems_vllm.qsa_select_paged_{decode,prefill}
  └─ src/flaggems_vllm/ops/qsa_select_paged_*.py        # generic contract + eager path
       └─ runtime.replace_customized_ops(globals())      # swaps in the Ascend symbol
            └─ src/flaggems_vllm/runtime/backend/_ascend/ops/qsa_select_paged_*.py
```

The generic file also owns `_MAX_BLOCK_TOPK` (4096) and the cached fp32 logits
(`_get_logits`, keyed by power-of-two row bucket).

## decode backend (`qsa_select_paged_decode.py`)

| symbol | role |
| --- | --- |
| `qsa_select_paged_decode` | host: validate → shapes → early exits → workspaces → geometry → launch → top-k |
| `_qsa_mqa_paged_score_page_kernel` | per-page score; unmasked interior K, page lanes, epilogue |
| `_qsa_grouped_score_select_kernel` | score + grouped select (store products, sort per group, sync_block) |
| `_qsa_grouped_merge_kernel` (and `_pairs`/`_final`) | two-level merge of 8–9 group candidates |
| `_run_grouped_score_select` | geometry, workspace, manual-sync retry, launch kwargs |
| `_grouped_geometry`, `_grouped_gsplit`, `_grouped_manual_sync` | routing/params |
| `_get_grouped_ws/props/got`, `_get_topk_workspace`, `_get_row_starts` | caches |
| `_score_pad_heads`, `_score_programs`, `_is_910b` | SKU/geometry helpers |
| `_select_topk`, `_run_segsort_nopad`, `_segsort_geometry`, `_tle_topk_safe` | top-k routing |
| `_fill_visible_indices` | all-select fast path (also exported to prefill) |

Key constants: `_SCORE_MAX_BLOCK_N=256`, `_INTERIOR_UNMASKED_MAX_PAGES=8192`,
`_SCORE_UNROLL=4`, `_SCORE_UNROLL_INT8=16`, `_SCORE_NUM_STAGES=1`,
`_SCORE_PAGE_LANES=2`, `_SCORE_MID_LANES=3`, `_SCORE_PAGE_LANES_INT8=1`,
`_GROUPED_SEG=2048`, `_GROUPED_SYNC_MIN_ROWS=8`, `_GROUPED_GSPLIT=2`,
`_GROUPED_MIN/MAX_GROUPS=8/9`.

## prefill backend (`qsa_select_paged_prefill.py`)

| symbol | role |
| --- | --- |
| `qsa_select_paged_prefill` | host: validate → width → all-select → chunk → reuse/score → top-k |
| `_score` | per-chunk dispatcher: block_n/block_h/programs, grouped vs per-row |
| `_paged_score_910b` | per-row score (owners/identity, block_ptr, page loop) |
| `_paged_score_group_910b` | 16-row packed tile (4 heads, elementwise sum, per-row tail) |
| `_would_group` | shared predicate (routing + skip owners) |
| `_request_owners`, `_build_owners` | owners build (skipped when possible) |
| `_get_logits`, `_get_topk_workspace`, `_get_row_starts` | caches |
| `_score_block_n`, `_score_pad_heads`, `_score_programs`, `_is_910b` | tile/geometry |
| `_qsa_can_direct`, `_qsa_segsort_exact` | top-k route guards |
| `_relu_dot`, `_relu_dot_scaled` | per-head dot + relu (+ scale) |

Key constants: `_SCORE_UNROLL=4`, `_SCORE_WAVES=2`, `_SCORE_MAX_PROGRAMS=40`,
`_SCORE_STAGES=1`, `_SCORE_GROUP_ROWS=16`, `_QSA_SEGSORT_ROWS=64`,
`_TOPK_WS_BYTES_PER_ROW=20480`, `_TOPK_WS_MAX_BYTES=128 MiB`.

## Shared / external

| file | role |
| --- | --- |
| `runtime/backend/_ascend/ops/persistent_topk.py` | radix top-k fallback (`k ∈ {512,1024,2048}`) |
| `runtime/backend/_ascend/ops/top_k_per_row_prefill.py` | TLE range entry + shared seg-sort route |
| `benchmark/qsa_cann_ascend_baseline.py` | CANN `npu_lightning_indexer` baseline |
| `tests/test_qsa_select_paged_{decode,prefill}.py` | accuracy, grouping, route geometry |
| `benchmark/test_qsa_select_paged_{decode,prefill}.py` | 14 / 18 deployment shapes |

## Long-form documentation in the repo

| path | content |
| --- | --- |
| `docs/qsa_guide/00`–`10` | concepts: hardware, cost, shapes, K movement, grouped, selection, prefill, failed ideas, CANN comparison, toolchain, appendix |
| `docs/qsa_guide/optimizations/{decode,prefill}/*` | one note per performance commit: before/after code, measurement, boundaries |
| `docs/qsa_guide/walkthrough/decode.md` | end-to-end decode code tour |
| `docs/qsa_guide/walkthrough/prefill.md` | end-to-end prefill code tour |
| `docs/qsa_guide/walkthrough/shapes_and_layouts.md` | coordinates, strides, equivalence proofs, worked example |
| `docs/qsa_guide/assets/run_with_bytecode_patch.py` | PATCH_V4 runner |
| `docs/qsa_guide/assets/tle_dot_sort_coexist_repro.py` | minimal dot+TLE crash repro |
| `docs/qsa_guide/assets/fixpipe_dequant_probe.py` | fixpipe dequant IR probe |

## Branches

- `pr/qsa-decode`: code-only PR branch; also carries the corrected
  `persistent_topk` (byte-identical to the upstream
  `fix/ascend-persistent-topk-correctness` branch) so the two PRs merge
  without touching that file twice.
- `pr/qsa-prefill`: code-only PR branch, no `persistent_topk` changes.
- `qsa_pad_plus_topk`: full working branch (code + shared top-k + docs).

## Applying this skill to a new operator

1. Write the reference (torch) and structural tests first (indices < visible | -1).
2. Start from a plain `[M,128] × [128,page]` tile kernel; get bit-identical scores.
3. Run the decision tree in `SKILL.md` §2 in order; measure each step.
4. Keep the fallback route and an env switch for every optimization.
5. Document the route taken next to every number.
