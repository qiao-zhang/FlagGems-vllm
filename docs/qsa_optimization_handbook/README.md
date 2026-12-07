# QSA Decode / Prefill 优化手册

这套文档的目标：**把当前版本的每一个优化，从"机会 → 原因 → 参考实现 → 可泛化思想"
讲清楚**，并且把做过的、没落地的实验也解释透（为什么没落地）。每篇都配"优化前/优化后"
的源码片段（带就地注释），数据来自本机（Ascend 910B4-1、CANN 9.2.1、
triton-ascend/FlagTree 0.7.2a1）。

读法建议：

- 想快速知道"现在有多快、哪个形状走哪条路、时间花在哪" → 本文件的 §2；
- 想看某个优化的来龙去脉 → 直接跳到对应编号（索引见 §5）；
- 想看"为什么某些看起来更牛的做法没做" → `10_experiments_not_landed.md`；
- 想和厂商的 AscendC 实现对照 → `11_cann_ascendc_comparison.md`；
- 想看 decode 离 0.95 SpeedUp 还差什么 → `13_decode_gap_to_095.md`；
- 想知道"分组 score+select"这个最大的一笔怎么做 → `14_grouped_score_select.md`；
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

## 2. 当前性能与路由（2026-12-07，BLOCK_N=192 后）

14 个 benchmark shape（kernel 模式、算术平均）：**bf16 1.031、int8 1.003**；
28 个 (shape, dtype) 合在一起 **1.017**（几何 0.986、中位 0.939、延迟加权 0.909）。
最终依赖是 **PR 版 `persistent_topk` + 我们的 grid 200/40 patch**（correctness
代码不动）。prefill 也把 BLOCK_N 改到 192，并对 dql=1 的宽 bf16 chunk 复用 decode
的 grouped score+select：18-case 均值 **bf16 1.360 / int8 1.418**（见 `08`）。同一 commit 未改动的形状也会有 ±5~12% 的漂移，
**绝对均值只作趋势，结论一律以同进程 A/B 为准**（纪律见 §6）。
逐形状的数字与路由见 `13_decode_gap_to_095.md` §11。

decode，rows=512、columns=16896（88 页 × 192）、k=512，**kernel 模式**：

| 路径 | 组成 | 合计 | 备注 |
| --- | --- | ---: | --- |
| bf16（grouped，默认） | grouped kernel（score + 组内 sort）982 µs + merge 95~132 µs | 1093~1125 µs | rows≥8，BLOCK_N=192 |
| bf16（旧路径，对照） | score 950 µs + topk 469 µs | 1419 µs | grouped 的收益来源 |
| int8（旧路径） | score 925 µs + topk 451 µs | 1266~1325 µs | 旧路径；unroll 16 |

小 batch 的另一种拆法（rows=32）：grouped kernel 106 µs + merge 7 µs = 113 µs，
旧路径是 score 83 + topk 47 = 130 µs；**48~79 行用 3 条组 lane**（56/64 实测
−5~−6%），rows=32 和 128+ 用 2 条。

> 2026-12-07 还试过把 merge 融进 grouped kernel（rows≥256，1 个 launch）：
> 隔离 A/B 有 −3~−9%，但整轮 sweep 会间歇触发 aicore VEC fault，已移除。
> 记录见 `10_experiments_not_landed.md` §10.12.5。

路由表（`is_int8`、行数、几何决定）：

| 条件 | score | 选择 | launch 数 |
| --- | --- | --- | ---: |
| bf16，rows ≥ 8，contiguous，一页一 tile（BLOCK_N=192），k=512 | grouped kernel（cube 写乘积，vector 组内求和+排序，2/3 条组 lane） | 同 kernel + 1 个 fused merge | 2 |
| bf16，rows < 8 | 逐页 score | shared seg-sort（**无 pad**，sort+merge） | 3 |
| int8（任意行数） | 逐页 score | shared seg-sort（无 pad） | 3 |
| 几何不安全（columns>32768、segs>7、props>96MB、k≠512）或运行异常 | 逐页 score | `persistent_topk` 回退 | 4 |

选择阶段内部（旧路径，bf16，rows=512，同进程今天复测）：
`_ascend_topk_seg_sort_kernel` **375.7 µs**（83%，向量受限）+
`_ascend_topk_seg_merge_kernel` **68.1 µs**（15%，scalar 受限）= 453.1 µs。
pad kernel 已经去掉（`9147246`），所以只有两个 launch。

> 下面的 msprof 是 **BLOCK_N=256** 时测的；192 之后 K tile 48 KiB（少 25%），
> MTE1 的 roofline 会相应下移。

grouped kernel 的瓶颈（msprof，rows=512，bf16，详见 `13` §10.2）：

| 管道 | 占比 | 含义 |
| --- | ---: | --- |
| AIC MTE1（L1→L0） | 60% | K tile 搬运，**cube 有 92% 时间在等它** |
| AIC MTE2（GM→L1） | 71% | 页表寻址后的 K 读入 |
| AIV vec | 50% | 组内 reduce + 硬件排序（仍有余量） |
| AIC cube（mac） | 19% | 已贴在 L1→L0 ≈ **2.0 TB/s** 的 roofline 上 |

对 CANN `npu_lightning_indexer` / `npu_quant_lightning_indexer` 的拆解、还差什么，
见 `13` §1~§2；厂商实现的源码级对照见 `11`。

---

## 3. 优化清单（当前版本实际生效的）

按"影响从大到小"排，每项都有单独文档：

| # | 技术 | 一句话收益 | 文档 |
| --- | --- | --- | --- |
| 1 | BLOCK_N=页宽 192（dot N=192，不再补到 256） | bf16 **−9~−17%**；均值 0.896→**1.031** | `01_work_item_and_page_tiling.md` §7 |
| 2 | 分组 score+select（cube 写乘积、vector 组内排序，2/3 条组 lane，手写同步 + v4 补丁） | rows=512 −18~−23% | `14_grouped_score_select.md` |
| 3 | dot 的 M 只补到真实 head 数 | decode score int8 −12%、bf16 −3.4%；prefill 1.02×/1.08× | `04_dot_m_padding.md` |
| 4 | 页对齐 tile（一页一次 dot；128→256→192 的演进） | score 约 1.7~1.9×（再叠加 §7 的 192） | `01_work_item_and_page_tiling.md` |
| 5 | 行作为工作项 + 页 lane 划分（含小 batch cap 8、中档 3 条） | rows=1 −13~−16%，rows=32/53 −4.5~−5.1% | `02_parallel_shape.md` |
| 6 | 流水参数（unroll / num_stages / lane；192 后 int8 unroll 16） | op 级 1.03×；int8 大档再 −5~10% | `03_pipeline_and_launch_params.md` |
| 7 | K 的两种载入（内页去 mask / make_block_ptr） | 小池 −6~9%；192 后无 mask 不再多读 | `05_k_load_paths.md` |
| 8 | int8 反量化尾巴（int32 relu、k_scale 外提） | int8 kernel 均值 0.582→0.703 | `06_int8_epilogue.md` |
| 9 | 选择：分段排序 + 合并（grid 200/40、跳过空段、去 pad） | top-k −15.5%（grid），去 pad 小 batch −10% | `07_topk_segmerge.md` |
| 10 | 两段式 merge：grid 200 + 两级合成一个 kernel | merge −15%，整算子 −0.4~−4% | `13` §10.4/§10.4.1 |
| 11 | prefill 的 16 行 × 4 头打包 + owners/short-row 跳过 | prefill 1.15~1.23× | `08_prefill_grouped.md` |
| 12 | host 侧：workspace 缓存、路由阈值、device index | 小批量 −30~60 µs | `09_host_and_workspace.md` |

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
- **proposals**：排序算子对一段列给出的候选（value, encoded index 对），
  我们取每段前 k=512 个。
- **segmerge / seg-sort**：选择路线——把一行切成若干 2048/4096 列段，每段排序出 k 个
  候选，再 ≤7 路归并成最终 top-k。
- **grouped path**：把"选择"融进 score kernel 的路径——列按 10 页（1920 列）分组，
  cube 把每组 relu 后的乘积写 GM，vector 在组边界求和 + 排序（见 `14`）。
- **TLE**：Triton 的 Ascend 扩展库（`triton.experimental.tle`），提供排序/归并
  自定义算子、UB/L1 buffer、跨核同步等。
- **mix / AIC_1_2**：一个 block 同时占 1 个 cube 核和 2 个 vector 核的调度形态。

**profiler 口径**

- `Task Duration`：该 kernel 的墙钟时长；`aicore_time`/`aiv_time`：**每核平均忙碌窗口**；
  `*_ratio`：以该窗口为分母的占比。**不同管道会重叠，所以占比相加可以 >1。**

---

## 5. 文档索引与阅读路径

| 文件 | 内容 |
| --- | --- |
| `01_work_item_and_page_tiling.md` | 工作项=行、页对齐 BLOCK_N=256、一页一次 dot |
| `02_parallel_shape.md` | grid 形状、页 lane、小 batch 的拆分与上限 |
| `03_pipeline_and_launch_params.md` | unroll、num_stages、lane 的重扫（含"为什么旧调参失效"） |
| `04_dot_m_padding.md` | dot 的 M 从 16 收到真实 head 数（decode+prefill） |
| `05_k_load_paths.md` | 内页去 mask、`make_block_ptr`、按池大小切换 |
| `06_int8_epilogue.md` | int8 反量化：int32 relu、k_scale 只乘一次、倒数折进 q_scale |
| `07_topk_segmerge.md` | 分段排序 + 硬件归并、grid 200/40、跳过空段、去 pad 的两 launch 路由 |
| `08_prefill_grouped.md` | prefill 的 16 行 × 4 头打包、owners 跳过、短行跳过、chunk 预算 |
| `09_host_and_workspace.md` | logits/workspace 复用、路由阈值、device index 归一化 |
| `10_experiments_not_landed.md` | 融合选择、手写流水、TensorView、`sub_vec_id`、fixpipe 反量化、radix 选择… |
| `11_cann_ascendc_comparison.md` | 官方 AscendC 源码结构、常量、差距归因、可搬/不可搬 |
| `12_toolchain_bugs.md` | `dot+TLE` 崩溃、bytecode v4、8 段排序丢结果、UB 溢出（都带最小复现） |
| `13_decode_gap_to_095.md` | 阶段账本、msprof、旋钮扫描、0.95 差距、**路由 map + 最终数字**（§11） |
| `14_grouped_score_select.md` | 分组 score+select：结构、手写同步、v4 补丁、回退、数据 |

典型阅读路径：

1. **只想懂"为什么快"**：`01` → `04` → `07` → `14`；
2. **想接手继续优化**：`README §2` → `13`（§10/§11）→ `14` → `10` → `11`；
3. **想给上游报 bug**：`12`（每个都有最小复现）。

---

## 6. 验证纪律（每次改动都必须做）

这个仓库的性能数字有三个坑，文档里所有结论都按下面的方法得到：

1. **绝对均值会漂**：同一 commit、未改动的形状，两次完整 benchmark 可以差 5~12%。
   所以**结论只用同进程交替 A/B**（`old(); new(); old(); new()`，取 min 或中位），
   跨 session 的均值只当趋势。
2. **测试全绿 ≠ 优化生效**：一次清理死代码时把 `_SORT_PAD_DUMMY` 删掉，
   `_get_sort_pad_dummy` 抛 `NameError` 被 `_select_topk` 的 `except` 吞掉，
   路由静默回退 `persistent_topk`——测试 140 项仍全绿，但性能数字是旧路径的。
   现在 A/B 里同时断言"**实际走了哪条路**"和"**选择逐行相同**"：

   ```python
   old(); new(); torch.npu.synchronize()
   same = int((out_old.sort(1).values == out_new.sort(1).values).all(1).sum())
   assert same == rows, same            # bit-identical 选择
   ```

3. **别把 launch 数/固定开销当噪声**：小 batch 上少一个 kernel launch 就是 3~10%，
   但它在 operator 模式里会被 host 时间淹掉；要么看 kernel 模式，要么用
   `do_bench_npu` 的 device 计时。

测试入口（当前 decode 142 passed / 13 skipped；decode+prefill+persistent 共
193 passed / 153 skipped）：

```shell
ASCEND_RT_VISIBLE_DEVICES=0 pytest -q tests/test_qsa_select_paged_decode.py
ASCEND_RT_VISIBLE_DEVICES=0 pytest -q tests/test_qsa_select_paged_prefill.py
ASCEND_RT_VISIBLE_DEVICES=0 pytest -q tests/test_persistent_topk_ascend.py
```

benchmark（不要改脚本；用 `--record json` 留档，便于同 commit 对比）：

```shell
ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=src pytest -q \
    benchmark/test_qsa_select_paged_decode.py --mode=kernel \
    --record json --output /tmp/opencode/bench.json
```

---

## 7. 历史文档说明

`docs/` 下还有若干早期文档（`qsa_decode_score_kernel_analysis.md`、
`qsa_select_paged_decode_optimization_log.md`、`qsa_select_paged_decode_pipeline_optimization.md`、
`qsa_decode_vs_cann_indexer_analysis.md`、`qsa_select_paged_decode_tensorview_opportunities.md`、
`qsa_decode_vs_cann_lightning_indexer_source.md` 等）。它们记录了**过程**（每轮实验的原始数据、
当时的判断、后来的订正），本手册把它们**结论化**了。两者冲突时以本手册为准；
需要追溯"当时为什么这么想"再回去看旧文档。
