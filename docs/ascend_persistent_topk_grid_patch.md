# persistent_topk：把 decode 的 grid 调优反哺到 fix/ascend-persistent-topk-correctness

> 面向分支：`YangLong114514/FlagGems-vllm`，`fix/ascend-persistent-topk-correctness`
> （commit `6e5d3ec5 [Ascend] Fix persistent_topk sort and merge correctness`）。
> Patch：`docs/ascend_persistent_topk_grid_patch.diff`（`patch -p1` / `git apply` 均可）。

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

## 4. 建议的落地顺序

1. 先合 `6e5d3ec5` 的正确性修复（本树现有实现的 **k>1024 半段路线在
   `cols=16896`/`segs=5` 上是错的**：rows=32 时只有 1/8 行与 `torch.topk` 一致；
   分支版本 8/8 正确）；
2. 再叠加本 patch（纯 grid 调优，无接口变化）。

## 5. 复现

```bash
# 把分支文件放在任意路径，patch 只依赖文件内容
git apply docs/ascend_persistent_topk_grid_patch.diff      # 或在分支仓库根目录 patch -p1

# 验证脚本（本仓库 docs/qsa_tutorials/assets/ 里没有，随 patch 一起给出思路）：
#   随机 logits [rows, cols]，visible 在 [cols/2, cols]，
#   逐行比较 persistent_topk 的输出与该行 torch.topk 的索引集合，
#   用 do_bench_npu 计时。见 patch 提交说明里的命令。
```
