# Decode 优化 6：用页宽 192 做 tile、按新 tile 重调、int8 大 pool 的"无 mask"

> 对应提交：`pr/qsa-decode` 的 `3dc6ff8`（上一步 `645f05f`，也是 decode 分支的最后一个提交）。

**一句话结论**：decode 的 score tile 一直取 `next_pow2(192)=256`，每个 192 列的页白白多读
64 行。把 `BLOCK_N` 直接设成页宽之后，bf16 单项 −9%…−16%；代价是之前所有基于 256 的参数
（int8 unroll、3-lane 区间）都要重扫。同一提交里还顺手把 int8 的无 mask 载入放宽到
"tile 恰好等于一页"的所有 pool 大小。

---

> **形状与内存（就地复习）**：`BLOCK_N` 是 dot 的 N（列）。192 时 tile 是 `[192, 128]`
> = 48 KiB；256 时是 `[256, 128]` = 64 KiB（+33% 字节，其中 64 行是死列）。
> `PAGE_SPAN` 从 2 变 1，于是"无 mask"的 slack 需求从"最后 2 页"变成"最后 1 页"；
> 地址公式不变：`physical*24576 + t*128 + d`，只是 t 不再越过 191。

## 1. 192 vs 256：64 行死数据的账

### 改之前

```python
block_n = min(
    _SCORE_MAX_BLOCK_N,                        # 256
    max(128, triton.next_power_of_2(k_cache.shape[1])),   # next_pow2(192) = 256
)
tiles_per_page = triton.cdiv(k_cache.shape[1], block_n)   # 1
```

每个 tile 是 `[256, 128]`，K 搬 256 行，dot 算 256 列，fixpipe 出 256 列——其中 **64 列是死的**
（页只有 192 列）。多出来的字节：`64/192 = 33%`。

### 改之后

```python
page_size = k_cache.shape[1]
block_n = (
    page_size if page_size % 16 == 0 else triton.next_power_of_2(page_size)
)
block_n = min(_SCORE_MAX_BLOCK_N, max(128, block_n))   # 192
```

### 为什么以前不敢

早期结论是"`tl.dot` 的 N 必须是 2 的幂"。后来定位到那次失败来自 **TensorView gather**
（非 pow2 的 N 在 view 上不支持），不是 plain dot——`tl.dot` 接受 N=192，只要 16 对齐。
`_SCORE_MAX_BLOCK_N=256` 的上限还在，页宽 > 256 时仍在页体内切 tile；非 16 对齐的页宽退回 pow2。

### 实测（同进程 A/B，整 op，3 轮）

| rows | 8 | 32 | 53 | 64 | 128 | 512 | 512（小 pool） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bf16 | −13.2% | −8.8% | −11.2% | −11.3% | −13.2% | **−15.8%** | **−17.2%** |
| int8 | −0.3% | | | | | −3.6% | |

int8 赚得少：它的 K tile 只有 1 字节/元素，MTE1 不是主要成本（又是"按 dtype 分开看"）。

benchmark（对 CANN，kernel 模式）：bf16 0.896 → **1.027**，int8 0.974 → 0.976；28 个
(shape, dtype) 的算术均值 0.935 → **1.002**（几何 0.965，中位 0.906，按延迟加权 0.879）。

---

## 2. 重扫：int8 的 unroll 和 bf16 的 3-lane 区间都移动了

`BLOCK_N` 从 256 变 192，每页的字节和 epilogue 都变了，旧的甜点全部失效：

### int8 unroll：8 → 16（rows ≥ 32）

```python
_SCORE_UNROLL_INT8 = 16
_SCORE_INT8_UNROLL16_ROWS = 32      # rows<32 仍用 8
_SCORE_UNROLL_INT8_SMALL = 8
```

rows 64/128/256/320/512 用 16 有 **2%…10%** 的收益；rows 2/4/8/16 用 16 反而 **+9%…10%**，
所以小 batch 保持 8。

### bf16 的 3-lane：从 12/24/32 行移到 48–79 行

```python
def _grouped_gsplit(rows, cores):
    if 48 <= rows < 80:
        return 3
    return _GROUPED_GSPLIT      # 2
```

- 48–79 行：rows=56 −5.1%、64 −6.2%、53 −1.9%；
- 32 行用 3 lane 是 +1.7%，80 行 +1.1%，128 行持平；
- 旧规则（12/24/32 行用 3）是按 256 宽 tile 的波效率推的，现在错了。

最终 benchmark：bf16 **1.031**、int8 **1.003**；28 项算术均值 **1.017**（几何 0.986、
中位 0.939、延迟加权 0.909）。

---

## 3. int8 大 pool：tile 等于一页之后，闸门没有存在意义了

`01` 篇的闸门是"pool ≤ 8192 页才无 mask"，因为 256 宽的 tile 会多读 25% 的字节。
`BLOCK_N` 变成 192 之后：

```python
PAGE_SPAN = (BLOCK_N + PAGE_SIZE - 1) // PAGE_SIZE   # 1
```

无 mask 读的字节和有 mask **完全一样**，但指令更少。于是闸门放宽：

```python
one_page_tile = block_n == page_size
interior_unmasked = (
    k_cache.is_contiguous()
    and tiles_per_page == 1
    and (
        k_cache.shape[0] <= _INTERIOR_UNMASKED_MAX_PAGES   # 旧闸门（bf16）
        or (is_int8 and one_page_tile)                     # int8：只要 tile 正好一页
    )
)
```

实测（rows=512，2712/8192/16384/32768 页，交替 3 轮）：int8 无 mask **快 5.0%…7.1%**；
bf16 中性（+0.2…+0.5%），所以 bf16 保留历史闸门，不动。

> 强制把闸门设成 0 / ∞ 对比：16384 页时 int8 两边时间相同——说明"闸门不再挡住它"，
> 而不是"闸门被删了但代码没走"。这类"证明路径真的走了"的检查比调参本身更重要。

---

## 4. 同一提交里的 grouped 回退修复

`04` 篇的"手工同步失败 → 自动同步重试"分支有两个问题：

1. 重试时 `GSPLIT=1`，但 grid 宽度还是手工同步的 2 条 lane——多出来那条 CTA 进了
   `g % 1 == program_id(1)` 的恒假分支，空转；
2. 40 行的 launch 参数写了两遍，两份会漂移。

```python
def _launch(ws, manual_sync, lanes, ws_slots):
    # 一份 launch kwargs；重试只换 workspace / 同步模式 / lane 数
    ...
```

另外 `_GROUPED_UNROLL` 之前是死变量（kernel 里用的是 `_SCORE_UNROLL`），现在生效；
`_SCORE_FALLBACK_M` 之类的旧形式也一并清掉。

---

## 5. 边界与坑

- **N=192 只在 16 对齐时成立**；页宽 200 这种仍然退回 pow2。
- **tile 不能再跨页**：`tiles_per_page != 1` 时无 mask 会越界，闸门里必须保留这一条。
- **192 改变了 int8 的平衡**：unroll、lane、闸门三处都要重扫，"只改 tile"是不存在的。
- **大 pool 的 bf16 不要跟着放宽**：int8 赚 5–7%，bf16 是 0。

---

## 6. 自己验证

```bash
pytest -q tests/test_qsa_select_paged_decode.py -k "accuracy or large_pool or page_tail"
```

源码位置（`pr/qsa-decode`）：

- `block_n` / `one_page_tile` / `interior_unmasked`（host）
- `_SCORE_UNROLL_INT8*`、`_SCORE_MID_LANES`、`_grouped_gsplit`
- `_run_grouped_score_select._launch`
