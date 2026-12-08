# Ascend 910B model for selection kernels

## Units

| unit | role | what it means for us |
| --- | --- | --- |
| AIC (cube) | matrix engine, one per core | only `tl.dot` runs here; M/N/K tiles are its food |
| AIV (vector) | elementwise/relu/reduce/sort | epilogue and top-k run here |
| UB | per-core on-chip buffer, **192 KiB** | q + K tile + acc + temps must fit; 16 rows pack, 32 do not |
| L1 | per-core cache between GM and L0 | K tiles are staged here by DMA |
| L0A/L0B/L0C | cube operands / accumulator | L0C result leaves through **fixpipe** |
| fixpipe | L0C exit: cast, `pre_relu`, (HW) dequant | free relu if you use `libdevice.relu` |
| MTE2 / MTE1 / MTE3 | GM↔L1 / L1↔L0 / UB→GM | descriptors prefer contiguous 2D blocks |
| HBM | external memory | the real limit for decode |

Cube fractals are 16×16. Consequences:

- **M does not have to be 16**: the cube pads M internally. A 4-head decode can
  use M=4; padding to 16 only widens the epilogue and fixpipe traffic.
- **N does not have to be a power of two**: 192 works if it is 16-aligned. The
  "pow2 N" rule belongs to TensorView gather, not `tl.dot`.
- K must match the contraction dim exactly (128 here); `tl.dot` does not mask K.

## Roofline for this workload

```
MACs per page   = heads × D × page = 4 × 128 × 192 = 98,304
FLOPs per page  = 196,608
bytes per page  = page × D × elt = 192 × 128 × 2 = 49,152 B (bf16)
AI              = 196,608 / 49,152 = 4 FLOP/B
```

Cube:HBM on 910B is roughly 100+ FLOP/B, so **decode is memory/latency bound**.
Measured reverse-check: 512 rows × ~65 pages × 48 KiB ≈ 1.6 GB over a ~0.95 ms
score kernel ⇒ **~1.7 TB/s** implied, same order as HBM peak.

int8 halves the bytes (24 KiB/page) and keeps the dot exact in int32:

```
|dot| <= 128 × 127 × 127 = 2,064,384 < 2^31
```

so relu can run on the integer result without precision loss.

Prefill packing changes the ratio: one page of K feeds 16 query rows, so
AI = 64 FLOP/B. It is still not compute bound in practice (measured ~9 TFLOP/s
on the 1024-row case), which is why prefill work targets launches and reuse.

## What costs what

| operation | cost driver | note |
| --- | --- | --- |
| masked `tl.load` | per-lane predicates + scalar address math | one descriptor if unmasked |
| `tl.dot` | M×N×K, but also fixpipe M×N | zero-padded M/N still pays |
| head sum / relu | M×N vector ops per tile | shrinks with M and N |
| `tl.maximum(x,0)` | `maxnumf` → vmax + vcmp/vsel | **blocks** fixpipe pre_relu |
| `libdevice.relu` | folds into fixpipe `pre_relu` | free |
| per-page cube↔vector handshake | fixed cost per work item | grouped amortizes it |
| top-k | sort + merge, scalar-heavy | ~25–40% of a per-page decode |
| `torch.zeros` (row starts) | one launch (~137 us small) | cache it |
| owners kernel | one launch | skip for identity/grouped |

## SKU gating

M<16 was only verified on 910B; other SKUs keep M=16 (`_is_910b` predicate).
`_score_programs` reads `cube_core_num`/`aic_core_num` and saturates at 20 with a
safe fallback. Do not hardcode 20 in new code; use the helper.

## Counts seen in production

- 4 indexer heads, D=128, page 192, 88 table columns ⇒ 16896 columns.
- `token_topk=2048`, `compress_ratio=4` ⇒ `block_topk=512`.
- decode `decode_query_len=1`; prefill `dql` up to 64 in the trace.
- two physical pool layouts: 2712 shared pages, 512 small pool.
