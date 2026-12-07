# persistent_topk：把 decode 的 grid 调优反哺到 fix/ascend-persistent-topk-correctness

> **2026-12-07 注**：本补丁最终**未应用**。仓库现在使用 PR 原版
> （`_PSEGMERGE_GRID=40`，不做额外修改）。以下内容保留作实验记录。

> 面向分支：`YangLong114514/FlagGems-vllm`，`fix/ascend-persistent-topk-correctness`
> （commit `6e5d3ec5 [Ascend] Fix persistent_topk sort and merge correctness`）。
> Patch：`docs/ascend_persistent_topk_grid_patch.diff`，**一次 apply，包含实现 + 新测试**：
>
> ```bash
> cd <该分支的工作区>
> git apply docs/ascend_persistent_topk_grid_patch.diff   # 或 patch -p1
> pytest -q tests/test_persistent_topk_ascend.py
> ```
>
> 该分支本身已经带正确性修复，所以 patch 是"在它之上的纯性能增量 + 补一个
> 能覆盖 k>1024 半段路线的测试"，不需要额外的先后步骤。

## 1. 这个 patch 做了什么

只动 **两个模块常量和两处 grid 选择**，**不改任何函数签名、不改 `persistent_topk(...)`
的调用接口、不改导出**：

- 新增 `_PSEGMERGE_GRID = 200`（原来是 40）、`_PSEGMERGE_GRID_SMALL = 40`、
  `_PSEGMERGE_SMALL_ROWS = 128`、`_PSEGMERGE_GRID_HALF = 40`；
- `_persistent_topk_segmerge_persistent`（k==512 的长行路由）：按 batch 行数选 grid，
  `rows >= 128` 用 200，否则 40；
- `_merge_segments`：在函数体内按 `(k, num_rows)` 选同样的 grid，**签名不变**；
- `_persistent_topk_segmerge_persistent_half`（k>1024）：所有 launch 固定 40。

分支里已有的正确性修复（错误的 merge、跳过空段、half 路线）全部保留。

## 2. 为什么：910B4 实测（columns=16896）

| rows | 40 CTAs | 200 CTAs | 200 相对 |
| ---: | ---: | ---: | ---: |
| 8 | 19.7 µs | 39.4 µs | +100% |
| 32 | 43.3 | 58.4 | +35% |
| 64 | 78.0 | 79.8 | +2% |
| 128 | 144.4 | 129.3 | **−10.5%** |
| 256 | 271.5 | 230.7 | **−15.0%** |
| 320 | 337.2 | 291.1 | **−13.7%** |
| 512 | 533.2 | 457.3 | **−14.2%** |

所以按行数分档：小 batch 用 40（200 只会多出空 wave），≥128 行用 200。

k>1024 的半段路线固定 40：

| 形状 | 40 | 200 | 400 |
| --- | ---: | ---: | ---: |
| k=2048 rows=32 cols=16896 | 70.9 µs | 77.9 | 115.0 |
| k=2048 rows=32 cols=32768 | 96.2 | 99.1 | 134.1 |
| k=2048 rows=8 cols=16896 | 30.0 | 55.6 | 105.6 |

原因：半段路线的 merge level 每个 CTA 占 128 KiB UB，20 个核上放不下第二个 CTA，
grid 调大只会多排 wave。全段路线（k=512）的 merge 只用 32 KiB，可以共驻。

## 3. 打上 patch 后的验证（同机、同 shape，逐行对比 `torch.topk`）

| 形状 | 原分支（40） | patch 后 | 差 | 逐行精确 |
| --- | ---: | ---: | ---: | --- |
| k=512 rows=512 cols=16896 | 535.8 µs | 460.1 µs | **−14.1%** | 16/16 |
| k=512 rows=320 | 336.7 | 290.9 | **−13.6%** | 16/16 |
| k=512 rows=256 | 272.6 | 234.0 | **−14.2%** | 16/16 |
| k=512 rows=128 | 142.2 | 131.1 | **−7.8%** | 16/16 |
| k=512 rows=64 | 78.0 | 76.9 | −1.4% | 16/16 |
| k=512 rows=8 | 19.7 | 19.3 | −2.1% | 8/8 |
| k=1024 rows=32 | 50.1 | 49.4 | −1.4% | 16/16 |
| k=2048 rows=32 cols=16896 | 70.6 | 71.7 | +1.6%（噪声） | 16/16 |
| k=2048 rows=32 cols=32768 | 95.9 | 96.0 | +0.1% | 16/16 |

"逐行精确"= 每行选出的索引集合与该行 `torch.topk(logits[r, :visible], k)` 完全一致。

## 4. patch 里包含的测试

新增 `tests/test_persistent_topk_ascend.py`（新文件，不会和任何已有测试冲突）：

- 直接拿 `flaggems_vllm.persistent_topk` 逐行比较**索引集合**与
  `torch.topk(logits[r, :visible], k)`，而不是只比"选中值之和"；
- 覆盖 `k=2048 / cols=16896（5 段）`、`k=2048 / cols=32768（8 段）` 的
  **k>1024 半段路线**（本树旧实现的这条路会直接 vector core fault 或选错行），
  以及 `k=512 / 8、128 行` 的全段路线（8 行不超过阈值用 40，128 行起用 200）。

在打了 patch 的分支文件上：**5 passed**；把同一测试放到本树旧实现上会
vector core fault——说明它确实能守住这次修的东西。

> 已有 `tests/test_persistent_topk.py` 因为 `pytestmark` 依赖
> `tl.histogram(mask=...)`，在 Ascend 构建上整体 skip，这也是旧实现
> 半段路线的错误一直没被测试抓到的原因；新文件不带那个 gate。

## 5. 复现

```bash
cd <该分支的工作区>
git apply docs/ascend_persistent_topk_grid_patch.diff
pytest -q tests/test_persistent_topk_ascend.py

# 计时（本仓库的验证脚本思路）：随机 logits [rows, cols]、
# visible ∈ [cols/2, cols]，用 do_bench_npu 计时，同进程交替比较 patch 前后。
# 上表就是这套流程跑出来的（910B4 / CANN 9.2.1 / FlagTree 0.7.2a1）。
```
