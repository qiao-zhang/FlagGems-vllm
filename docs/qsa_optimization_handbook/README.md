# QSA Decode / Prefill 优化手册

这套文档的目标：**把当前版本的每一个优化，从"机会 → 原因 → 参考实现 → 可泛化思想"
讲清楚**，并且把做过的、没落地的实验也解释透（为什么没落地）。每篇都配"优化前/优化后"
的源码片段（带就地注释），数据来自本机（Ascend 910B4-1、CANN 9.2.1、triton-ascend 3.5.1）。

读法建议：

- 想快速知道"现在有多快、时间花在哪" → 本文件的 §2、§3；
- 想看某个优化的来龙去脉 → 直接跳到对应编号（索引见 §5）；
- 想看"为什么某些看起来更牛的做法没做" → `10_experiments_not_landed.md`；
- 想和厂商的 AscendC 实现对照 → `11_cann_ascendc_comparison.md`；
- 想看 decode 离 0.95 SpeedUp 还差什么 → `13_decode_gap_to_095.md`；
- 遇到不认识的硬件/工具链名词 → 本文件 §4 的术语表。

---

## 1. 被优化的算子是什么

两个算子共用一套"打分 + 选 top-k"的结构：

| 算子 | 输入 | 输出 | 说明 |
| --- | --- | --- | --- |
| `qsa_select_paged_decode` | q `[rows, H=4, D=128]`、paged K cache、page table、每行可见列数 `visible` | 每行 k=512 个列索引 | 每行是一个独立请求（页表不同），DQL=1 |
| `qsa_select_paged_prefill` | 同上，但多行属于同一请求（`query_start_loc`） | 同上 | 多 token 请求可共享 K 页 |

打分的数学（CANN 的 LightningIndexer 语义）：

```
score[row, c] = ( Σ_h relu( q[row,h] · k[c] ) * w[h] ) / sqrt(D)
```

然后对每行的 `visible` 个列取前 k 个。注意 `relu` 在求和**之前**，所以这一项
不能折进 Q 或 K 的线性变换里——这是后面很多取舍的根源。

---

## 2. 当前性能（本手册写作时的状态）

decode，rows=512、columns=16896（88 页 × 192）、k=512，**kernel 模式、各 kernel 时长之和**：

| 阶段 | bf16 | 占比 | int8 | 占比 |
| --- | ---: | ---: | ---: | ---: |
| score kernel | ~1.10 ms | ~66% | ~1.00 ms | ~64% |
| 选择（sort + 两级归并 + 填充） | 575.6 µs | ~34% | 568.5 µs | ~36% |
| 合计 | ~1.67 ms | | ~1.57 ms | |

对 CANN `npu_lightning_indexer` / `npu_quant_lightning_indexer` 的算术平均加速比
（14 个 benchmark shape、kernel 模式）：**bf16 0.682、int8 0.810**。
作为参照：本手册整理前是 0.660 / 0.778，再往前（本轮优化开始时）是 0.638 / 0.716。
拆解见 `10_experiments_not_landed.md` §10.9。

选择阶段内部（bf16）：

| kernel | 时长 | 占选择 | 瓶颈 |
| --- | ---: | ---: | --- |
| `_psegmerge_seg_sort` | 397.7 µs | 69% | 向量 88% |
| `_psegmerge_merge_final` | 94.4 µs | 16% | scalar 64% |
| `_psegmerge_merge_level` | 63.0 µs | 11% | scalar 40% / mte2 24% |
| `_radix_hist_trivial_all` | 20.5 µs | 4% | 纯 launch 开销 |

score 阶段内部（bf16，管道重叠，**不能相加**）：

| 管道 | 时间 | 占窗口 | 含义 |
| --- | ---: | ---: | --- |
| **AIC scalar** | 1038 µs | 0.90 | 每页的地址/掩码/命令/同步链 |
| AIC mte1 / mte2 | 696 / 695 µs | 0.60 | K、Q 的分层搬运 |
| AIC fixpipe | 294 µs | 0.26 | L0C 出口 |
| AIC mac | 221 µs | 0.19 | 真正的乘加 |
| AIV mte2 / mte3 | 253 / 233 µs | 0.22 / 0.20 | UB 侧搬运 |
| AIV scalar / vec | 210 / 75 µs | 0.18 / 0.07 | 尾部归约 |

---

## 3. 优化清单（当前版本实际生效的）

按"影响从大到小"排，每项都有单独文档：

| # | 技术 | 一句话收益 | 文档 |
| --- | --- | --- | --- |
| 1 | dot 的 M 只补到真实 head 数 | decode score int8 −12%、bf16 −3.4%；prefill 平均 1.02×/1.08× | `04_dot_m_padding.md` |
| 2 | 页对齐 tile（BLOCK_N=256，一页一次 dot） | score 约 1.7~1.9× | `01_work_item_and_page_tiling.md` |
| 3 | 行作为工作项 + 页 lane 划分 | 大 batch 的 DMA 与页流均衡 | `02_parallel_shape.md` |
| 4 | 流水参数（unroll / num_stages / lane） | op 级 1.03×（M 收窄后重扫） | `03_pipeline_and_launch_params.md` |
| 5 | K 的两种载入（内页去 mask / make_block_ptr） | 小池 −6~9%，大池回退 | `05_k_load_paths.md` |
| 6 | int8 反量化尾巴（int32 relu、k_scale 外提） | int8 kernel 均值 0.582→0.703 | `06_int8_epilogue.md` |
| 7 | 选择：分段排序 + 持续化归并（grid 200/40、跳过空段） | top-k −15.5%（k=512） | `07_topk_segmerge.md` |
| 8 | prefill 的 16 行 × 4 头打包 + owners/short-row 跳过 | prefill 1.15~1.23× | `08_prefill_grouped.md` |
| 9 | host 侧：workspace 缓存、TLE 路由阈值、device index | 小批量 −30~60 µs | `09_host_and_workspace.md` |

没落地但值得知道的：`10_experiments_not_landed.md`；厂商 AscendC 对照：
`11_cann_ascendc_comparison.md`；工具链缺陷与复现：`12_toolchain_bugs.md`。

---

## 4. 术语表（看别的文档前先扫一眼）

**硬件/单元**

- **AIC（AI Core / cube 核）**：执行矩阵乘（`tl.dot`）的核。`AIC scalar` 指它的标量
  指令发射单元——地址计算、描述符构造、flag 设置、循环控制都算这里。
- **AIV（vector 核）**：执行逐元素/归约/搬运的核。910B4 上 20 个 AIC、40 个 AIV，
  一个"mix" block 占 1 AIC + 2 AIV（profiler 里 `Mix Block Num = 2 × Block Num`）。
- **UB**：向量核的片上缓冲，192 KB。**L1**：cube 的输入缓冲，512 KB。
  **L0A/L0B**：矩阵乘的两个操作数缓冲；**L0C**：累加结果。
- **MTE1**：L1→L0；**MTE2**：GM→L1/UB；**MTE3**：UB→GM。
- **fixpipe**：L0C 的出口流水线（可顺带做类型转换/relu/量化，见 `12`）。

**我们算子里的名词**

- **page / PAGE=192**：压缩 KV 的一页 = 192 个 token；物理页由 `page_table` 映射。
- **visible**：该行实际可见的列数（≤ columns=16896）。
- **logits**：score kernel 的输出矩阵 `[rows, columns]`（fp32），仅 `visible` 列有效。
- **proposals**：排序算子对一段 4096 列给出的候选（value, encoded index 对），
  我们取每段前 k=512 个。
- **segmerge**：我们的选择路线——把一行切成若干 4096 列段，每段排序出 k 个候选，
  再 k 路归并成最终 top-k。
- **TLE**：Triton 的 Ascend 扩展库（`triton.experimental.tle`），提供排序/归并
  自定义算子、UB buffer、跨核同步等。
- **mix / AIC_1_2**：一个 block 同时占 1 个 cube 核和 2 个 vector 核的调度形态。

**profiler 口径**

- `Task Duration`：该 kernel 的墙钟时长；`aicore_time`/`aiv_time`：**每核平均忙碌窗口**；
  `*_ratio`：以该窗口为分母的占比。**不同管道会重叠，所以占比相加可以 >1。**

---

## 5. 文档索引与阅读路径

| 文件 | 内容 |
| --- | --- |
| `01_work_item_and_page_tiling.md` | 工作项=行、页对齐 BLOCK_N=256、一页一次 dot |
| `02_parallel_shape.md` | grid 形状、页 lane、小 batch 的拆分 |
| `03_pipeline_and_launch_params.md` | unroll、num_stages、lane 的重扫（含"为什么旧调参失效"） |
| `04_dot_m_padding.md` | dot 的 M 从 16 收到真实 head 数（decode+prefill） |
| `05_k_load_paths.md` | 内页去 mask、`make_block_ptr`、按池大小切换 |
| `06_int8_epilogue.md` | int8 反量化：int32 relu、k_scale 只乘一次、倒数折进 q_scale |
| `07_topk_segmerge.md` | 分段排序 + 持续化归并、grid 200/40、跳过空段、TLE 短行路由 |
| `08_prefill_grouped.md` | prefill 的 16 行 × 4 头打包、owners 跳过、短行跳过、chunk 预算 |
| `09_host_and_workspace.md` | logits/workspace 复用、TLE 路由阈值、device index 归一化 |
| `10_experiments_not_landed.md` | 融合选择、手写流水、TensorView、`sub_vec_id`、fixpipe 反量化、radix 选择… |
| `11_cann_ascendc_comparison.md` | 官方 AscendC 源码结构、常量、差距归因、可搬/不可搬 |
| `12_toolchain_bugs.md` | `dot+TLE` 崩溃、bytecode v4、8 段排序丢结果、UB 溢出 |

典型阅读路径：

1. **只想懂"为什么快"**：`01` → `04` → `07`；
2. **想接手继续优化**：`README §2` → `03` → `10` → `11`；
3. **想给上游报 bug**：`12`（每个都有最小复现）。

---

## 6. 历史文档说明

`docs/` 下还有若干早期文档（`qsa_decode_score_kernel_analysis.md`、
`qsa_select_paged_decode_optimization_log.md`、`qsa_select_paged_decode_pipeline_optimization.md`、
`qsa_decode_vs_cann_indexer_analysis.md`、`qsa_select_paged_decode_tensorview_opportunities.md`、
`qsa_decode_vs_cann_lightning_indexer_source.md` 等）。它们记录了**过程**（每轮实验的原始数据、
当时的判断、后来的订正），本手册把它们**结论化**了。两者冲突时以本手册为准；
需要追溯"当时为什么这么想"再回去看旧文档。
