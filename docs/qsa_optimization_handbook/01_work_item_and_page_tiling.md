# 01. 工作项与页对齐 tile：让一次 dot 吃满一整页

> 对应代码：`src/flaggems_vllm/runtime/backend/_ascend/ops/qsa_select_paged_decode.py`
> 的 `_qsa_mqa_paged_score_page_kernel`。
> 相关提交：`9e9345b`（visible 当 row ends）、页对齐 BLOCK_N（`aabe077` 之后的页几何）。

## 0. 一句话

把"一个 (行, 128 列 tile) 一个工作项"改成"**一行一个工作项、页循环里一页一次 dot**"，
把 BLOCK_N 从 128 提到 256（覆盖整页 192 列），score 阶段快了约 **1.7~1.9×**。
2026-12-07 又发现 **N=192 的 dot 本身可用**，于是 BLOCK_N 直接用页宽 192，
省掉 33% padding，bf16 再快 **9~17%**（§7）。

## 1. 优化前（`(row, tile)` 工作项，BLOCK_N=128）

```python
# 伪代码，保留原结构：grid = (rows, columns // BLOCK_N)
@triton.jit
def score_before(q, k_cache, page_table, visible, logits, ..., BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)              # 每个 128 列一个 program
    # ⚠️ 每个 tile 都要重新读一遍行级元数据
    visible_row = tl.load(visible + row)
    request = row // dql
    page = (tile * BLOCK_N) // PAGE      # 128 列的 tile 可能跨页
    physical = tl.load(page_table + request * stride_table + page)
    # ⚠️ 128 列的 tile 覆盖 2 页时，"页号"变成 per-lane 向量：
    #    k_ptrs 不再是 affine 地址 → tl.dot 的 K 操作数退化成 gather
    offset_in_page = (tile * BLOCK_N) % PAGE + tl.arange(0, BLOCK_N)
    k_ptrs = k_cache + physical * s0 + offset_in_page[:, None] * s1 + dims[None, :]
    keys = tl.load(k_ptrs, mask=..., other=0.0)
    prod = tl.dot(qt, tl.trans(keys), out_dtype=tl.float32)
    tl.store(logits + row * stride + tile * BLOCK_N + tl.arange(0, BLOCK_N),
             tl.sum(libdevice.relu(prod), axis=0) / score_divisor)
```

三个结构性浪费（当时实测都不小）：

1. **每页被切成 2 个 tile**：PAGE=192，BLOCK_N=128 → 一页要 2 个 dot，第二个只有 64 列有效
   （50% 的列是 padding）；dot 次数比"一页一次"多一倍。
2. **页号可能 per-lane**：128 列跨页时，`physical_page` 变成向量 → K 的地址不再 affine，
   后端无法用一条 DMA 描述符，退化成逐 lane 地址（scalar 爆炸）。
3. **行级元数据重复读**：`visible`/`q`/`page_table` 每个 tile 都读一次；一行 88 页就有 ~176 个 tile。

## 2. 优化后（一行一个工作项，BLOCK_N=256，一页一次 dot）

```python
@triton.jit
def _qsa_mqa_paged_score_page_kernel(
    q_ptr, k_cache_ptr, ..., PAGE_SIZE: tl.constexpr, TILES_PER_PAGE: tl.constexpr,
    BLOCK_N: tl.constexpr, ...,
):
    for row in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        visible = tl.load(visible_blocks_ptr + row)
        if visible > block_topk:                    # ← 整行都进 top-k 的行不打分（见 09）
            request = row // decode_query_len
            qt = tl.load(q_ptr + row * stride_q_row + heads[:, None] * stride_q_head
                         + dims[None, :], mask=heads[:, None] < NUM_HEADS, other=0.0)
            # 只走 visible 以内的页：页数是 C 语言式整除，循环上界是标量
            num_tiles = tl.cdiv(visible, PAGE_SIZE) * TILES_PER_PAGE
            for tile in tl.range(lane_page, num_tiles, page_stride, loop_unroll_factor=UNROLL):
                page = tile // TILES_PER_PAGE      # ← 标量页号（BLOCK_N≥PAGE 时一页一个 tile）
                offs_p = (tile % TILES_PER_PAGE) * BLOCK_N + offs
                physical_page = tl.load(page_table_ptr + request * stride_table_req + page)
                clamped_page = tl.minimum(tl.maximum(physical_page, 0), num_pages - 1)
                # ⚠️ 关键：以页为基址、页内偏移是 affine → 一条 DMA 描述符
                k_ptrs = k_cache_ptr + clamped_page.to(tl.int64) * stride_cache_block \
                         + offs_p[:, None] * stride_cache_token + dims[None, :]
                keys = tl.load(k_ptrs, mask=offs_p[:, None] < PAGE_SIZE, other=0.0)
                prod = tl.dot(qt, tl.trans(keys), out_dtype=tl.float32)   # 16×256×128
                score = tl.sum(libdevice.relu(prod), axis=0)
                tl.store(logits_ptr + row * stride_logits_row + cols, score * inv_score_divisor,
                         mask=live)
```

对应的 host 侧选择：

```python
page_size = k_cache.shape[1]
block_n = page_size if page_size % 16 == 0 else triton.next_power_of_2(page_size)
block_n = min(_SCORE_MAX_BLOCK_N, max(128, block_n))
# page=192 → BLOCK_N=192（正好一页，0 padding），TILES_PER_PAGE=1
tiles_per_page = triton.cdiv(page_size, block_n)
```

## 3. 为什么这样就快

| 变化 | 直接结果 |
| --- | --- |
| 一页一个 tile | dot 次数、页表读、flag/同步次数都 **减半** |
| 页号是标量 | K 的地址 affine → 后端用一条 DMA 描述符（而不是 256 条 per-lane 地址） |
| 行级元数据只读一次 | 一行 88 页只付一次 q/visible/page_table 的读 |
| dot N=256 覆盖 192 列 | 25% padding（而 128 列 tile 是 50% padding）；§7 之后改成 N=192，0 padding |

实测（910B4，rows=512，columns=16896）：score 从 ~4.6 ms 量级降到 ~1.9 ms（早期数据），
后续再叠加其他优化后到现在的 ~1.1 ms。BLOCK_N 的 A/B 当时是 64/128/256 三档，
256 最好——但 2026-12-07 发现这是"补到 2 的幂"的误判：plain dot 支持 N=192，
直接用页宽又快 9~17%（§7）。

## 4. 参考实现 / 对照

- **厂商 AscendC**（`attention/lightning_indexer/arch22/..._service_cube_arch22.h`）：
  它的 L1 里 K 是 `S2_BASIC_BLOCK=256` 列的 tile，dot 的 N 也是 256；我们
  2026-12-07 之后改用 N=192（页宽），比它窄 25% 且没有 padding（§7）。
  差别是它会在 L1 里**跨页拼装**（`KeyNd2NzForPA`），我们一页一 tile；见
  `11_cann_ascendc_comparison.md`。
- **我们的 prefill**（`qsa_select_paged_prefill.py`）：2026-12-07 也改成页宽
  **BLOCK_N=192**（同样去掉 25% padding），并保留 `make_block_ptr`（见 `05`）。

## 5. 可泛化的思想

> **让每个 tile 的地址保持"base + affine 偏移"，并把 tile 对齐到硬件的自然粒度（页）。**

具体三条：

1. 顶层循环的上界/基址应该是**标量**，per-lane 只允许出现在"连续维度"的偏移里；
2. tile 宽度不要小于数据结构的自然块（页），否则 padding 和固定开销双输；
3. 大得多的 tile（比如 2 页）不一定更好——它要求跨页拼装，会破坏第 1 条（见 `10` 的
   TensorView 实验）。

## 6. 适用边界与坑

- 页大小不是 2 的幂（192）时，**优先直接用页宽**（16 对齐即可）；只有不满足
  16 对齐才退回 `next_pow2(PAGE)`。如果页大于 256，`_SCORE_MAX_BLOCK_N=256`
  会退回多 tile/页（`TILES_PER_PAGE>1`）。
- `mask=offs_p[:, None] < PAGE_SIZE` 在 BLOCK_N=PAGE 时是常量掩码，编译器能折进描述符；
  但它仍然让"第 4 个 64 列"不被写入——mask 不能省。
- 这一版之后，per-page 的**标量链**成了唯一瓶颈（AIC scalar 90%），
  后续所有优化都在和它打交道（`03`、`10`）。


## 7. 2026-12-07 修正：BLOCK_N 直接用页宽 192（不再补到 256）

**之前的误判**：`10.4` 的 TensorView 实验里，`tile=[2,192,128]`（N=384）编译失败，
我们据此认为"dot 的 N 必须是 2 的幂"，于是把 192 页补到 256。但那次失败是
**gather view** 的上下文；一个普通的 `tl.dot(q[4,128], k[192,128].T)` 在
910B 上**可以编译且数值正确**（maxdiff 7.6e-6）。

**新规则**：

```python
page_size = k_cache.shape[1]
block_n = page_size if page_size % 16 == 0 else triton.next_power_of_2(page_size)
block_n = min(_SCORE_MAX_BLOCK_N, max(128, block_n))
```

page=192 → BLOCK_N=192：K tile 从 `[256,128]`（64 KiB）降到 `[192,128]`（48 KiB），
**MTE1/fixpipe 字节直接少 25%**，而且 logits/workspace 的列也不再需要 padding。

**A/B（同进程，full op，3 轮取最小）**：

| dtype | rows | BLOCK_N=256 | BLOCK_N=192 | 差 |
| --- | ---: | ---: | ---: | ---: |
| bf16 | 8 | 47.7 µs | 41.4 | **−13.2%** |
| bf16 | 32 | 117.9 | 107.6 | **−8.8%** |
| bf16 | 53 | 178.0 | 158.1 | **−11.2%** |
| bf16 | 64 | 207.1 | 183.6 | **−11.3%** |
| bf16 | 128 | 369.7 | 321.0 | **−13.2%** |
| bf16 | 512/2712 | 1326.1 | 1116.5 | **−15.8%** |
| bf16 | 512/512 | 1117.0 | 925.3 | **−17.2%** |
| int8 | 8~512 | — | — | −0.3~−3.6% |

benchmark（14 shape 均值）：bf16 **0.896 → 1.027**、int8 **0.974 → 0.976**；
28 个 (shape,dtype) 合计 **0.935 → 1.002**。int8 收益小是因为它的 K 只有 1 字节，
MTE1 本来就不是唯一瓶颈。

**可泛化的教训**：一个"必须 2 的幂"的限制，可能只在某个操作形态（gather view）
成立；换个形态（普通 dot）要重新验证，不要把它当成全局约束。
