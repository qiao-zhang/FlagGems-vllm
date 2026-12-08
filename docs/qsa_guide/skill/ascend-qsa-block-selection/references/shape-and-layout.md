# Coordinates, shapes and layouts

## Four coordinate systems

| coordinate | range | used by |
| --- | --- | --- |
| row | `0..rows-1` | `q`, `logits`, `block_indices` |
| request | `0..requests-1` | `page_table`, `query_start_loc` |
| logical column `c` | `0..columns-1` | scores, top-k, output values |
| logical page `p` | `0..pages-1` | `page_table` second dim |
| page token `t` | `0..page_size-1` | `k_cache` second dim |
| physical page | `0..num_pages-1` | `k_cache` first dim |

```
columns  = pages * page_size          # 16896 = 88 * 192
p        = c // page_size             # 200 -> 1
t        = c %  page_size             # 200 -> 8
physical = page_table[request, p]
```

Traps:

- `visible_blocks` is **columns**; `visible=1000` covers 6 pages, the 6th cut at t=39.
- `block_indices` stores **columns**, not pages.
- decode: `request = row // dql`; prefill: rows are packed, resolve via
  `owners` or `query_start_loc` (and grouped kernels rebase on `starts[0]`).

## Strides (contiguous deployment shapes)

| tensor | shape | strides | address |
| --- | --- | --- | --- |
| `q` | `[rows,4,128]` | `(512,128,1)` | `row*512 + h*128 + d` |
| `k_cache` | `[pages,192,1,128]` | `(24576,128,128,1)` | `physical*24576 + t*128 + d` |
| `k_scale` | `[pages,192,1]` | `(192,1,1)` | `physical*192 + t` |
| `page_table` | `[requests,88]` | `(88,1)` | `req*88 + p` |
| `logits` | `[rows,columns]` | `(columns,1)` | `row*columns + c` |
| `block_indices` | `[rows,k]` | `(k,1)` | `row*k + j` |

Innermost stride 1 is not cosmetic: with a stride or a gather the address stream
stops being an affine 2D block, the load degenerates to per-lane gathers, and
`tl.dot` is scalarized. `block_indices.stride(0) == k` is required because the
fill/top-k kernels compute `row * TOPK`.

## Block dictionary

| constant | dim | value | why |
| --- | --- | --- | --- |
| `BLOCK_D` | K | 128 | head_dim, pow2, no K masking in dot |
| `PAD_HEADS` | M (decode/per-row) | `max(4, next_pow2(heads))` = 4 | cube pads M internally |
| `GROUP_ROWS` | M (prefill packed) | 16 | 4 heads × 16 rows = one fragment; UB limit |
| `BLOCK_N` | N | page width 192 (or 32 conservative) | one page per tile |
| `SEG` | N (grouped/top-k) | 2048 | pow2 sort width |
| `GP` | pages per group | 10 | `SEG // page_size`; 10×192=1920 ≤ 2048 |
| `TOPK` | output width | 512 | contract |
| `SLOTS` | workspace slots | `groups + 2` | 9 groups + 2 merge scratch |

M is rows, N is columns, K is head_dim. Decode's M is the head count; prefill
packing's M is 16 query rows. Do not mix them.

## Shape pipelines

decode per page:

```
q[row] -> [4,128]
K page -> [192,128] -> trans -> [128,192]
dot    -> [4,192]
relu + sum over heads -> [192]
store  -> logits[row, page*192 : page*192+192]
```

decode grouped:

```
[4,192] per page -> workspace slot at offset i*192
group  -> [4,2048] -> sum heads -> [2048] -> sort -> 2*512 proposals
9 groups -> merge (4-way pairs, then 2-3-way final) -> [512]
```

prefill packed:

```
q0..q3 -> 4 × [16,128]
K page -> [192,128] -> [128,192]
dot    -> 4 × [16,192] -> elementwise sum -> [16,192]
store  -> Out[rows0:rows0+16, page*192:...]
tail (rows%16) -> per-row [4,192] -> [192]
```

## Equivalence proofs (each maps to one code line)

1. **PAD_HEADS** — padded q rows are zero ⇒ dot rows zero ⇒ relu zero ⇒ sum unchanged.
2. **PAD N** — dead columns are dropped by `live` at store; unmasked loads may
   read neighbours but those columns never reach logits.
3. **`tl.trans(keys)`** — a view change for the dot's B operand; no data moved.
4. **relu ∘ positive scale** — `relu(dot·qs·ks) = relu(dot)·qs·ks` for qs,ks > 0.
5. **k_scale outside head sum** — `Σ_h (d_h·q_h)·ks = (Σ_h d_h·q_h)·ks`.
6. **int8 exact** — `128·127·127 < 2^31`, so int32 accumulation is lossless.
7. **16-row packing** — dot is independent per M row; store addresses equal 16
   separate `row*width + c`; only K read count changes (×1/16).
8. **grouped + merge** — if x is in the global top-k it is in its own group's
   top-k (otherwise k elements in that group are ≥ x). Merge valid lengths
   `l_i = min(k, valid_i)`; 8 segments exceed the merge's 7 ways.
9. **chunking** — rows are independent; `offset` only remaps row indices.
10. **dql=1 prefill == decode** — `row == request`, same visibility semantics.

Ties: different implementations may pick different equal-score elements; judge
by capture/set overlap, not elementwise equality. Worst observed 0.999992.

## Worked example (page=4, D=2, heads=2, columns=8, visible=6, k=2)

```
q = [[[1,0],[0,1]]]
physical page 0: (1,0) (0,1) (1,1) (2,0)
physical page 1: (0,2) (1,1) (0,0) (3,3)
page_table = [[1, 0]]
score(c) = (relu(q0·k) + relu(q1·k)) / sqrt(2)
```

| c | p | phys | t | k | score |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 1 | 0 | (0,2) | 1.414 |
| 1 | 0 | 1 | 1 | (1,1) | 1.414 |
| 2 | 0 | 1 | 2 | (0,0) | 0 |
| 3 | 0 | 1 | 3 | (3,3) | **4.243** |
| 4 | 1 | 0 | 0 | (1,0) | 0.707 |
| 5 | 1 | 0 | 1 | (0,1) | 0.707 |
| 6 | 1 | 0 | 2 | (1,1) | 1.414 (invalid) |
| 7 | 1 | 0 | 3 | (2,0) | 1.414 (invalid) |

top-2 = c3 and c0/c1 (tie). Grouped with SEG=4: group0 top-2 = c3,c0; group1
valid = c4,c5 (l1 = min(2, 6-4) = 2); merge → c3,c0. Same answer.
