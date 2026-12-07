# 07. 选择：分段排序 + 持续化归并（segmerge）

> 对应代码：`src/flaggems_vllm/runtime/backend/_ascend/ops/persistent_topk.py`
> 的 `segmerge_persistent` 系列；dispatch 在 `qsa_select_paged_decode.py` 的
> `_select_topk()` 与 `persistent_topk()`。
> 相关提交：`9ea4aa0`（跳过空段）、`ff8c7eb`（grid 40→200）、
> `14d4579`（QSA 私有直调）、`9147246`（去 pad）。

## 0. 一句话

Top-k 没有用"通用选择算法"，而是用**硬件的分段排序 + 归并原语**：一行切 5 段 4096 列，
每段用设备 sort op 排出前 k=512 个候选，再做 4 路耗尽归并。几个优化点：
**grid 200**（persistent 快 −15%）、**跳过整段填充**、**k>1024 的半段路线留在
grid 40**，以及当前生产用的 **QSA 私有直调（2 个 launch、无 pad）**。

## 1. 为什么是"排序"而不是"radix 选择"

先试过 O(n) 的直方图选择路线（`radix_hist`：多块部分直方图 + 3 步 11/11/10 位收敛 +
rank 落位）。它在**同形状下要 71.5 ms**，比 segmerge 的 568 µs 慢 **125 倍**——
因为 `tl.histogram` 在这个后端是灾难性实现，而且"按 rank 落位"是逐 lane 散写
（我们单独测过 scatter：16896 个值一次压缩要 8276 µs）。

硬件 sort/merge 原语（`sort_1d_pack` / `merge_exhaust_sort4`，底层是 Ascend 的
sort32+MrgSort 族）是唯一能把 512 个索引"稠密"产出的路径。

## 2. 算法结构

```
一行（columns=16896）
├── 段 0 [0, 4096)      → sort_1d_pack → 512 proposals (value, idx)
├── 段 1 [4096, 8192)   → 512 proposals
├── 段 2 [8192, 12288)  → 512 proposals
├── 段 3 [12288, 16384) → 512 proposals
└── 段 4 [16384, 16896) → 512 proposals     ← 只有 visible 覆盖时才排
        │
        └── 4 路耗尽归并（merge_exhaust_sort4）→ 512
              └── 再与第 5 段的 512 归并 → 512
                    └── unpack_sort → 512 个 int32 索引
```

为什么是 4096：`sort_1d_pack` 的实现按 4096 元素设计（`S4096_K129_512`），
k=512 时 UB 只要 `4*512*2 + 1024*4 + 4*512*2 = 12288` floats（48 KB）。
（k=2048 的另一档 `S4096_K1_128_K2048` 要 144 KB，是另一条路线，见 §5。）

> **2026-12-07 最终状态**：按需求重新应用了 grid patch，`persistent_topk`
> 保持 PR 版实现 + **grid 200/40**（不修改 PR 的 correctness 代码）。decode/
> prefill 的热路径走共享 seg-sort，所以端到端 benchmark 基本不变（±1% 漂移）；
> 8 段 / k>1024 的回退仍使用 PR 的正确实现，测试全绿。

## 3. 优化 A：持久化 grid 40 → 200

```python
# 优化前
_PSEGMERGE_GRID = 40          # = 物理核数（40 AIV），一个核一个 CTA

# 优化后
_PSEGMERGE_GRID = 200         # k<=1024 路线：5 倍超额订阅
_PSEGMERGE_GRID_HALF = 40     # k>1024 的半段路线必须留在 40（见 §5）
```

数据（k=512，columns=16896）：top-k **−15.5%**（668→565 µs），整个 decode
在 rows=128/256/512 分别 **−4.9%/−5.1%/−5.3%**。三个子 kernel
（seg_sort / merge_level / merge_final）都变快 15~24%。

为什么多开 CTA 更快：tasks = rows × segs（512×5=2560）铺在 200 个 CTA 上，
每个 CTA 的任务变短，**等待与搬运能被别的 CTA 盖住**；40 个 CTA 时每个
CTA 要串行处理 64 个任务，尾块和等待都暴露在外。

## 4. 优化 B：跳过"整段都在 n_eff 之外"的排序

```python
# 优化前：只要行是宽行，5 段全排
if n_eff > TOPK:
    seg_off = seg * SEG
    ... 排 4096 元素 ...

# 优化后：整段都在有效长度之外 → 只发布 nv=0，不排
if n_eff > TOPK and seg_off < n_eff:
    ... 排 ...
else:
    tl.store(nv_ptr + t, 0)     # 归并把 nv=0 当作空流
```

注意判据是 `seg_off < n_eff`（段**起点**在有效范围内）而不是"整段有效"——
**部分有效的段必须排**，它可能含赢家。

数据：top-k **−1.2~−3.0%**（rows 128~512）。比预期小得多——空段的排序在
这个硬件上本来就很快（-inf 在排序网络里没有特殊代价），所以这是"顺手去掉白干的活"，
不是大优化。

## 5. 优化 C：k>1024 的半段路线单独限 grid

k=2048 时一整段排序需要 144 KB UB，kernel 编不过；于是把每段拆成两个半段
（2048 元素，72 KB），各自出 k 个候选再两路合并。此时**每个 CTA 的 UB 占用到
~120 KB，没有空间给 co-resident CTA**：实测 grid≥80 直接 `vector core exception`，
所以这条路线固定 `_PSEGMERGE_GRID_HALF = 40`。k=2048 的性能因此不变。

## 6. 数据总表（rows=512，k=512，columns=16896）

| 版本 | top-k 时长 |
| --- | ---: |
| grid=40 | 664.7 µs |
| grid=40 + 跳过空段 | ~655 µs |
| **grid=200 + 跳过空段** | **568.4 µs** |
| QSA 私有共享 segsort（任意行数，pad+sort+merge，3 launch） | **457 µs** |
| **同上 + 去 pad（当前生产，2 launch）** | **453 µs** |

组成：persistent 路线的 seg_sort 397.7 / merge_final 94.4 / merge_level 63.0 /
trivial 填充 20.5 µs；当前 QSA 路线是 sort 375.7 + merge 68.1 = 453.1 µs
（rows=512，2026-12-07 同进程复测）。瓶颈：seg_sort 是**向量饱和**（88%），
归并是 **scalar 受限**（40~64%）。

## 7. 参考实现 / 对照

- **CANN AscendC**（`..._service_vector_arch22.h`）：同一族做法——每行
  `MergeSort` + `Extract`，**但排序宽度固定 2048**：
  `virTopK = isSparseCountOver2K ? sparseCount : BASE_TOPK(2048)`。
  这就是为什么它 `sparse_count` 从 8 扫到 2048 总时长不动（定宽 + 与 score 并行）。
  它每个 AIV 处理 `s1BaseSize_/2 = 4` 行，我们一行一个 CTA（这个差异见 `10`）。
- **QSA 私有直调（当前生产）**：共享管线在 rows>64 时会切到 ~11 launch 的
  threshold，所以 QSA 直接调 `_run_segsort_nopad`（sort + merge，**2 launch**；
  logits 多留一个 segment 的 slack，sort 直接读尾部，不再有 pad kernel）。
  guard 是 `k==512`、`columns<=32768`、`segs<=7`（8 段不精确）、props ≤ 96 MB，
  失败自动回退 persistent：

  | topk-only（cols=16896，k=512） | persistent | 共享 segsort（无 pad） |
  | --- | ---: | ---: |
  | rows=128 | 186 us | **126 us** |
  | rows=512 | 574 us | **452 us** |

  整算子：kernel bf16 **0.692→0.724**、int8 **0.854→0.891**（直调那一步）；
  去 pad 再让 int8 14-shape 均值 0.918→0.938、rows=8 的 topk −10%（`9147246`）。
  现在 bf16 rows≥8 会直接走分组路径（`14`），只有 rows<8 和 int8 走这条。

  prefill 同一套改动（`7b0f450`）：topk-only 128x8192 68→62us、128x16896
  174→129us、512x8192 243→213us、512x16896 563→453us；整算子 kernel bf16
  **1.061→1.092**、rows≥128 逐档 −2~−8%（512x16896 1923→1841us）；int8 均值
  1.314→1.317，rows≥128 逐档 −3~−10%（512x16896 1686→1530us）。

## 8. 可泛化的思想

> **在专用硬件上，"用对原语"比"算法更聪明"重要；然后靠"超额订阅 + 跳过白干的活"榨干它。**

- 先用硬件原语（sort32/MrgSort）搭出正确结构，再谈算法复杂度；
- grid 不是"等于核数"最好——超额订阅（5×）能让等待互相填补，**但受 UB 限制**
  （半段路线只能 40）；
- 跳过"可证明无贡献"的任务（整段空），但别高估它（−1~3%）。

## 9. 边界与坑

- `persistent_topk` 只接受 `k ∈ {512,1024,2048}`；别的 k 会 raise。
- 当前 QSA 路线支持 **1~7 段**（`k==512`）；`segs>7`、`k≠512`、props>96 MB 才回退
  persistent。早先"segs ≤4 走短行、>4 走 persistent"的分界已经不存在。
- 8 段（columns≈32768）时 segsort 结果不精确（capture 0.9978），guard 已排除；
  这个形状走 persistent（修正版支持 k=2048 的半段路线，见 `12.4/12.5`）。
- QSA 走共享 segsort 是 **私有调用**（依赖 `_run_segsort_nopad`），不改共享算子的
  默认窗口，也不影响其它调用方；异常时把该列宽记入 `_TLE_TOPK_BAD_VOCAB` 并回退
  persistent_topk（进程内不再重试）。
- 去 pad 的前提是 **logits 多分配一个 segment 的 slack**；如果调用方自己分配
  logits 且没留 slack，必须走 `pad_rows>0` 的旧形态，否则最后两行会越界。
