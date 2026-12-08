# Decode 优化 3：int8 也走无 mask 载入、int8 单 lane、宽 batch 直连 segsort

> 对应提交：`pr/qsa-decode` 的 `a02d439`（上一步 `5edcaa2`）。
> 三件事都围绕同一个判断：**epilogue 变便宜之后，int8 的最优配置和搬运策略都变了**。

**一句话结论**：int8 现在的瓶颈更偏"每页的固定开销"而不是"字节数"，所以（1）它也吃无 mask
的单 descriptor 载入，（2）宽 batch 用更少的页 lane，（3）大于 64 行时不再绕道
`persistent_topk`，而是直接调共享 seg-sort 的 3 次发射。

---

> **形状与内存（就地复习）**：top-k 的输入是 `[rows, 16896]` fp32 logits（行 stride = 16896），
> 输出是 `[rows, 512]` int32（行 stride 必须正好是 512）。seg-sort 的"段"是**列**的分段：
> `SEG=2048`、`segs=9`；每段候选写到 props 的 `(row*slots + g)*1024`，`slots=10`（9 段 + 1 暂存）。
> `block_indices` 里存的是列号，不是页号；短行补 −1。

## 1. int8 重新打开无 mask 载入

`01` 篇里 int8 被排除，理由是当时测到 +5~7%。那是 **M=16、epilogue 很重**的时候：
mask 省下来的 25% 字节被更重的 epilogue 掩盖了。M 收到 4 之后重测，结论翻转。

```python
# 改前
interior_unmasked = (
    not is_int8
    and k_cache.is_contiguous()
    and tiles_per_page == 1
    and k_cache.shape[0] <= _INTERIOR_UNMASKED_MAX_PAGES
)
# 改后
interior_unmasked = (
    k_cache.is_contiguous()
    and tiles_per_page == 1
    and k_cache.shape[0] <= _INTERIOR_UNMASKED_MAX_PAGES
)
```

实测（rows=512、2712 页）：

- 14 形状 kernel 均值 0.829 → **0.854**；
- rows=512 1.570 → **1.467 ms**，rows=53 211 → **185 us**，rows=32 137 → **125 us**；
- rows=1 持平（score 本身只有 14–15 us，两种载入都一样）。

同时验证了 pool 闸门对 int8 也成立：16384 页时 masked 与 unmasked 打平，所以共用 8192 的阈值。

> 一个隐藏前提：这里的"多读 25%"是指 `BLOCK_N=256 > PAGE=192` 的旧 tile。等到 `06` 篇把
> `BLOCK_N` 改成 192 之后，`PAGE_SPAN` 变成 1，无 mask 读的字节和有 mask **完全一样**，
> 于是闸门被进一步放宽（大 pool 的 int8 也走无 mask）。这就是"闸门应该跟着 tile 形状走，
> 而不是跟着 dtype 走"。

---

## 2. int8 宽 batch：从 2 条页 lane 降到 1 条

`02` 篇把两种 dtype 统一到 2 条 lane。但 int8 的 tile 只有 bf16 一半字节，一页更"轻"，
batch 铺满 4 个 core 宽度之后，一条 lane 顺序扫页反而更好：

```python
_SCORE_PAGE_LANES_INT8 = 1
_SCORE_INT8_ONE_LANE_ROWS = 256
...
lanes = _SCORE_PAGE_LANES
if is_int8 and rows >= _SCORE_INT8_ONE_LANE_ROWS:
    lanes = _SCORE_PAGE_LANES_INT8
```

| 整 op，3 轮交替 | rows=256 | rows=320 | rows=512 |
| --- | --- | --- | --- |
| int8 1 lane vs 2 | −1.7…−4.1% | −3.5% | −2.1…−3.5% |

rows=128 是掷硬币（两轮 +2.6% / −2.8%），64/53/32 仍偏好 2 条，所以阈值放在 256。
整 op 的 int8 均值 0.891 → **0.92**（三轮中位）。bf16 不动（0.716–0.724）。

---

## 3. 宽 batch 直连共享 segsort：4 次发射变 3 次

### 背景：top-k 有两条路

- **TLE 路径**（≤ 64 行）：`_top_k_per_row_prefill` 的 range 版本，把
  `visible_blocks` 直接当 row ends 传进去，省掉 ranges kernel；
- **> 64 行**：共享流水线会切到它的"阈值流水线"，一次调用 ~11 个 launch。QSA 以前干脆
  退回 `persistent_topk`（trivial + seg_sort + merge_level + merge_final，**4 次发射**）。

但共享模块里其实有更便宜的入口：`_run_segsort_route`（pad + sort + merge，**3 次发射**），
用的是同一个硬件排序，只要几何正确（≤7 段）结果就精确。

### 改动

```python
def _qsa_segsort_direct(columns: int, rows: int, k: int) -> bool:
    if not _QSA_SEGSORT_DIRECT or k != 512 or columns > SEGSORT_MAX_VOCAB:
        return False
    seg_len = SEGSORT_SEG if columns <= 8 * SEGSORT_SEG else 2 * SEGSORT_SEG
    if triton.cdiv(columns, seg_len) > 7:
        return False                      # 8 段会静默丢结果
    slots = segs + (1 if segs > 4 else 0)
    return rows * slots * 2 * k * 4 <= _QSA_SEGSORT_BYTES   # 96 MB props scratch
```

命中后：

```python
_run_segsort_route(logits, _get_row_starts(...), visible_blocks, block_indices,
                   rows, logits.stride(0), block_topk, columns)
```

三条纪律，缺一不可：

1. **重新检查共享模块自己的前提**（k、vocab、段数、scratch 大小）——它是 private API，
   不能假设 QSA 的入参一定满足；
2. **8 段必须排除**：第二层归并只有 7 路，8 段时结果不精确；
3. **任何异常都退回 `persistent_topk`**，并把 `_QSA_SEGSORT_DIRECT` 置 False（进程内不再尝试），
   只 warning 一次——编译失败不能把整个算子带崩。

### 实测

| | 改前 | 改后 |
| --- | --- | --- |
| top-k，128×16896 | 186 us | **130 us** |
| top-k，512×16896 | 574 us | **457 us**（−20…−25%） |
| decode 整 op bf16 均值 | 0.692 | **0.724** |
| decode 整 op int8 均值 | 0.854 | **0.891** |

rows ≤ 64 不变（它们本来就走共享路径）。

---

## 4. 边界与坑

- **`_run_segsort_route` 是别人的私有函数**：升级上游时要重新核对它的前提；
  这里的 guard 是"防御性复制"，不是重复实现。
- **props scratch 是 `rows * slots * 2k * 4` 字节**：rows=512、10 slots 时约 20 MB，
  96 MB 的上限允许到 ~2400 行；再大就自动走 persistent。
- **int8 的 lane 阈值 256 依赖当前 epilogue**：如果以后 epilogue 再变（比如 fixpipe 反量化
  真正落地），这个数要重扫。

---

## 5. 自己验证

```bash
pytest -q tests/test_qsa_select_paged_decode.py -k "accuracy or page_tail or segsort"
```

源码位置（`pr/qsa-decode`）：

- `_QSA_SEGSORT_BYTES`、`_QSA_SEGSORT_DIRECT`、`_qsa_segsort_direct`、`_select_topk`
- `_SCORE_PAGE_LANES_INT8`、`_SCORE_INT8_ONE_LANE_ROWS`
- `interior_unmasked` 的 host 闸门
