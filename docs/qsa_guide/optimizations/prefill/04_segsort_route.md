# Prefill 优化 4：宽 chunk 直连共享 segsort（4 次发射变 3 次）

> 对应提交：`pr/qsa-prefill` 的 `9349ab8`（上一步 `d4352af`）。
> 与 `decode/03` 的第三小节是同一个改动，只是作用在 prefill 的 chunk 上。

**一句话结论**：prefill 的 chunk 超过 64 行时，共享 top-k 的入口会切到 ~11 次发射的
"阈值流水线"，QSA 于是绕道 `persistent_topk`（4 次发射）。其实共享模块里还有
`_run_segsort_route`（pad + sort + merge，**3 次发射**），几何正确时结果精确。
直连之后 top-k 单项 1.10–1.35x，端到端 bf16 均值 1.061 → 1.092。

---

> **形状与内存（就地复习）**：top-k 吃 `[rows, width]` 的 logits（width 是 64 对齐的列数），
> 段是**列**的分段（`segs = ceil(width / 2048)`），每段候选写到 `(row*slots + g)*1024`。
> 直连 seg-sort 只改发射次数（4 → 3），不改任何形状或结果。

## 1. 背景：top-k 的三条路

| 路径 | 发射次数 | 适用 |
| --- | --- | --- |
| TLE range 入口（`_tle_top_k_with_ranges`） | 1 | `rows <= 64`，QSA 的热路径 |
| 共享流水线（自动选路） | ~11 | 共享模块自己的阈值策略 |
| `persistent_topk` | 4（trivial+sort+merge_level+merge_final） | QSA 原来的大 chunk 兜底 |
| `_run_segsort_route` | **3**（pad+sort+merge） | 共享模块内部、≤7 段、props 装得下 |

QSA 的 chunk 常常 >64 行（`prefill/01` 把 chunk 放到上千行），所以第 3 条是常态。
把第 4 条拿出来直接用，就省掉一次发射和一次中间落盘。

---

## 2. 改动

```python
if _TLE_TOPK_OK and count <= _QSA_SEGSORT_ROWS and _qsa_segsort_exact(width):
    _tle_top_k_with_ranges(...)          # 小 chunk：1 次发射
elif _TLE_TOPK_OK and _qsa_can_direct(count, width, k):
    try:
        _run_segsort_route(chunk, row_starts[:count], visible_chunk, output_chunk,
                           count, chunk.stride(0), k, width)
    except Exception as exc:             # 任何失败：退回 persistent_topk
        global _QSA_SEGSORT_DIRECT
        _QSA_SEGSORT_DIRECT = False
        warnings.warn(...)
        persistent_topk(...)
else:
    persistent_topk(...)
```

`_qsa_can_direct` 重新检查共享模块的前提（它依赖的常量在
`top_k_per_row_prefill.py` 里）：

```python
def _qsa_can_direct(rows, width, k):
    if not _QSA_SEGSORT_DIRECT or k != 512 or width > SEGSORT_MAX_VOCAB:
        return False
    seg_len = SEGSORT_SEG if width <= 8 * SEGSORT_SEG else 2 * SEGSORT_SEG
    if triton.cdiv(width, seg_len) > 7:
        return False                     # 8 段不精确
    slots = segs + (1 if segs > 4 else 0)
    return rows * slots * 2 * k * 4 <= 96 * 1024 * 1024
```

三条纪律：

1. **私有 API 的前提要自己复核**（k、vocab、段数、scratch）；
2. **8 段必须排除**——归并第二层只有 7 路，8 段会静默丢结果；
3. **失败只降级不抛错**：置 `_QSA_SEGSORT_DIRECT=False`，进程内不再尝试，warning 一次。

---

## 3. 实测

top-k 单项（同进程、输入相同）：

| 形状 | 改前 | 改后 |
| --- | --- | --- |
| 128×8192 | 68 us | **62 us** |
| 128×16896 | 174 us | **129 us** |
| 512×8192 | 243 us | **213 us** |
| 512×16896 | 563 us | **453 us**（1.10x–1.35x） |

端到端（kernel 模式，同一 CANN 基线）：

- bf16 均值 1.061 → **1.092**；rows 128/256/512 的 case −2%…−8%
  （512×16896 1923 → **1841 us**，128×8192 274 → **254 us**）；
- int8 均值 1.314 → 1.317；rows≥128 的 case −3%…−10%（512×16896 1686 → **1530 us**）。

≤64 行的 chunk 不变（它们本来就走 TLE 入口）。均值被小形状拉平，因为小形状上
CANN 基线本身很弱（见 `08` 章）。

---

## 4. 坑

- **`_run_segsort_route` 是上游私有函数**：升级时要重读它的实现，确认三个前提没变；
  这里的 guard 是"防御性复制"，不是重复实现。
- **props scratch 随 rows 线性增长**：96 MB 上限大约能覆盖 2600 行，再大自动退回。
- **失败降级是进程级的**：一次编译失败之后整个进程都不再尝试直连，这是有意的
  （避免每个 chunk 都撞一次编译错误）。

---

## 5. 自己验证

```bash
pytest -q tests/test_qsa_select_paged_prefill.py -k "topk or segsort"
```

源码位置（`pr/qsa-prefill`）：`_qsa_can_direct`、`_QSA_SEGSORT_DIRECT`、
`qsa_select_paged_prefill` 的 chunk 循环。
