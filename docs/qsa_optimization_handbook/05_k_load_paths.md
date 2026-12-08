# 05. K 的载入路径：内页去 mask、make_block_ptr、按池大小切换

> 对应代码：`qsa_select_paged_decode.py` 的 `INTERIOR_UNMASKED` 分支与
> `_INTERIOR_UNMASKED_MAX_PAGES`；`qsa_select_paged_prefill.py` 的 `make_block_ptr` 版本。
> 相关提交：`aabe077`（内页去 mask）、`8d6b1fa`/`b6489f5`（按池大小选载入）、
> prefill P12（`make_block_ptr`）。

## 0. 一句话

K tile 的载入有两种写法：**带边界 mask**（安全、每行要一条 mask 比较）和
**单描述符无 mask**（快）。BLOCK_N=256 时无 mask 会多读 64 行（33%），选哪个
取决于 K 池会不会被重复读——小池子用无 mask，大池子用带 mask。

> **2026-12-08 更新**：BLOCK_N 改成页宽 192 之后，"多读 64 行"这件事**不存在了**
> （`BLOCK_N == PAGE_SIZE` → `PAGE_SPAN == 1`，两种写法读的字节完全一样）。
> 重测（rows=512，四个池子）：int8 无 mask 在 2712/8192/16384/32768 上分别
> **−7.1%/−6.3%/−6.2%/−5.0%**；bf16 中性（+0.2~0.5%）。
> 所以门控改成"**int8 在 tile 正好一页时无条件启用**"，大池不再被迫回退；
> bf16 保留原池上限。
**2026-12-07 之后 BLOCK_N=192 正好等于页宽，无 mask 不再多读，这个取舍对
page=192 变成中性**（见 §4 注）。

## 1. 优化前（只有带 mask 的写法）

```python
k_ptrs = k_cache_ptr + safe_page * stride_cache_block \
         + offs_p[:, None] * stride_cache_token + dims[None, :]
keys = tl.load(k_ptrs, mask=offs_p[:, None] < PAGE_SIZE, other=0.0)   # 每行一个 mask
```

`mask=offs_p < PAGE_SIZE` 在 BLOCK_N=256、PAGE=192 时意味着"读 256 行、只要前
192 行"；BLOCK_N=192 时 mask 变成全真，读的正好是整页。
后端要按边界检查生成 DMA（或者退化成 per-lane），比"整块搬 256 行"贵。

## 2. 机会：多读 33% 字节，换一条干净的 DMA

```python
# 无 mask：直接读 BLOCK_N=256 行（页 192 行 + 下一页的 64 行）
keys = tl.load(k_ptrs)          # 多读 64/192 = 33% 的字节
```

代价与收益都是可预测的：

- 多读 33% 的 K 字节；
- 省掉边界检查 / mask；
- **只有当这 33% 能命中缓存时才划算**——页池小（2712 页 × 48 KB ≈ 130 MB，
  会被反复读）时，多读的部分大概率在 L2 里；池子很大（每页只读一次）时就是纯多读。

> 下面的表是 **BLOCK_N=256** 的历史数据。2026-12-07 改用 BLOCK_N=192 后，
> 无 mask 与带 mask 都只读 192 行，8192/16384 页实测持平（±0.3%），这个
> 阈值对 page=192 不再有性能意义，保留是为了小页/多 tile 的形状。

实测（bf16，rows=512，page=192，BLOCK_N=256）：

| K 池页数 | 无 mask 相对带 mask |
| ---: | ---: |
| 2712 | **+7%** |
| 4096 | +6% |
| 6144 | +2% |
| 8192 | 持平 |
| 16384 | −4% |

所以 host 侧加了开关：

```python
_INTERIOR_UNMASKED_MAX_PAGES = 8192
one_page_tile = block_n == page_size             # 正好一页 → 不多读任何字节
interior_unmasked = (
    k_cache.is_contiguous()                      # 跨页相邻性只对连续 cache 成立
    and tiles_per_page == 1                      # 一页一个 tile 才"内页"概念
    and (
        k_cache.shape[0] <= _INTERIOR_UNMASKED_MAX_PAGES   # 老规则：小池
        or (is_int8 and one_page_tile)                     # int8：一页 tile 时总是更快
    )
)
```

kernel 里：

```python
if INTERIOR_UNMASKED:
    if clamped_page <= num_pages - PAGE_SPAN:      # 整块 256 行都落在 pool 内
        keys = tl.load(k_ptrs)                     # 单描述符
    else:
        keys = tl.load(k_ptrs, mask=offs_p[:, None] < PAGE_SIZE, other=0.0)  # 只有最后一页走这条
```

`PAGE_SPAN = cdiv(BLOCK_N, PAGE_SIZE)`：256 行会跨到下一页，所以"内页"要求
`page <= num_pages - PAGE_SPAN`。

## 3. 参考实现 / 另一条路：`make_block_ptr`

prefill 里把同样的 load 改成了 block pointer：

```python
k_tile = tl.make_block_ptr(
    base=k_cache + physical_page * stride_cache_block,
    shape=(PAGE, HEAD_DIM), strides=(stride_cache_token, 1),
    offsets=((tile % tiles_per_page) * BLOCK_N, 0),
    block_shape=(BLOCK_N, HEAD_DIM), order=(1, 0),
)
keys = tl.load(k_tile, boundary_check=(0,), padding_option="zero")   # 192..255 自动补 0
```

数据：prefill bf16 512×16896 **−9.0%**（2.112→1.921 ms）、128×8192 −8.3% 等；
decode 上同样的改法**无收益**（0.566→0.561，噪声）——因为 decode 的地址本来就
affine 且 mask 是常量，描述符构造的收益抵不过开销。

## 4. 为什么两条路在不同算子/形状上结论不同

| | decode（一行一页） | prefill（多行一页） |
| --- | --- | --- |
| 地址 | 页 + 页内偏移，天然 affine | 每 chunk 行不同、页表在 kernel 里 |
| mask | 常量（`offs_p < PAGE`） | 行尾/页尾都要判 |
| 无 mask 的代价 | BLOCK_N=256 时多读 33%；BLOCK_N=192 时为 0 | 同上，但 prefill 的 K 复用更高 |
| 结论 | 小池 +7%，大池 −4% | `make_block_ptr` 稳定 −8~9% |

## 5. 可泛化的思想

> **"多读一点、换一条更简单的 DMA"是一个可以量化的交易，判据是缓存命中率。**

- 交易的收益端：少一次边界检查、少一条 mask、单描述符；
- 代价端：字节数 × 多读比例（这里是 33%）；
- 判据：数据被重复读的比例（池子越小越重复）——所以要做成**按池大小切换**，
  而不是全局打开或关闭。
- 另一个可泛化的点：**同一个 load 在"地址 affine 且 mask 常量"时，block_ptr 不一定更好**；
  要先看 mask 是否已经是常量（常量 mask 会被折进描述符）。

## 6. 边界与坑

- 无 mask 路径要求 `k_cache.is_contiguous()`（否则"下一页"不邻接）且 `tiles_per_page==1`；
  多 tile/页时页内偏移会越界。
- BLOCK_N=192（=页宽）时无 mask 不多读任何字节，但**仍要求 contiguous + 一页一 tile**；
  最后一页的 mask 也变成全真，边界检查开销可以忽略。
- 最后一页必须回退到带 mask（`clamped_page > num_pages - PAGE_SPAN`），否则读越界。
- int8 曾因为 tile 只有 32 KiB、epilogue 更重而被排除在无 mask 路径之外（早期实测
  强开 +105 µs）。**这条结论在 2026-12-05 重测时反转**：decode 的 dot M 收到真实
  4 头、epilogue 重调之后，int8 的 mask 版本反而更慢：

  | int8 kernel（14 shape，同批 CANN） | 带 mask | 无 mask |
  | --- | ---: | ---: |
  | 均值 SpeedUp | 0.829 | **0.854** |
  | rows=512 | 1.570 ms | **1.467 ms** |
  | rows=53 | 211 us | **185 us** |
  | rows=32 | 137 us | **125 us** |

  逐档 −3%~−13%（rows=1 持平）。16384 页时两者持平，所以共享的 8192 页阈值对
  int8 同样适用。**结论：缓存/流水改动之后，载入路径的 A/B 必须重跑**；
  对应提交 `bf6c5ac`。
