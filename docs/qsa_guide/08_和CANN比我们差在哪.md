# 08. 和厂商 AscendC 实现对照：差距到底在哪

这一章回答一个问题：**CANN 的 `npu_lightning_indexer` 为什么快？** 我们找到了它的
AscendC 源码，逐项对过。结论可能和直觉不同：**算法族一样、cube tile 形状一样**，
差距在"选择与打分并行"和"手写流水"。

---

## 8.1 源码在哪、怎么拿

本机镜像里只有编译产物和 aclnn 头文件，源码在公开仓库：

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/hicann/ops-transformer
cd ops-transformer && git sparse-checkout set attention/lightning_indexer
```

| 文件 | 职责 |
| --- | --- |
| `op_kernel/lightning_indexer.cpp` | 入口；`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)` |
| `op_kernel/arch22/lightning_indexer_kernel_arch22.h` | 主循环、base size 计算、workspace |
| `op_kernel/arch22/..._service_cube_arch22.h` | cube：AscendC Matmul（L1 3-buffer K / 2-buffer Q、L0 2-buffer、L0C→GM `Fixp`） |
| `op_kernel/arch22/..._service_vector_arch22.h` | vector：relu+加权归约、`MergeSort`、`Extract` |
| `op_host/lightning_indexer_tiling.cpp` | tiling（只下发尺寸，base size 在 kernel 里算） |

`MIX_AIC_1_2` = 每个 block 1 个 cube 核 + 2 个 vector 核，正好解释我们 profiler 里的
**Block 20 / Mix 40**。

---

## 8.2 关键常量（arch22，k ≤ 2048）

```c
// kernel_arch22.h
s2BaseSize  = 512;                                    // 外层按 512 列一组
s1BaseSize  = isSparseCountOver2K ? 8192/sparseCount*2 : 8;   // k<=2048 → 8 行
mBaseSize   = s1BaseSize * gSize;                     // 8 × 4 = 32

// cube service
KEY_BUF_NUM = 3;  QUERY_BUF_NUM = 2;  L0_BUF_NUM = 2;   // 3/2/2 缓冲
M_BASIC_BLOCK = 256;  S2_BASIC_BLOCK = 256;  D_BASIC_BLOCK = 128;
M_BASIC_BLOCK_L0 = 128;  S2_BASIC_BLOCK_L0 = 128;  D_BASIC_BLOCK_L0 = 128;

// vector service
BASE_TOPK = 2048;
virTopK = isSparseCountOver2K ? sparseCount : BASE_TOPK;
```

---

## 8.3 为什么它的 `sparse_count` 扫不出变化（推导）

我们实测 CANN 的 `sparse_count` 从 8 到 2048，总时长 1119.2→1122.5 µs（+0.3%）。
源码给出了直接原因：

```
k ≤ 2048  ⇒  virTopK = BASE_TOPK = 2048   （恒定）
排序宽度 = 2048，只有最后的 Extract 按 sparse_count 截取
```

也就是说 **k=8 和 k=2048 做的是同样宽的排序**，只有最后一小步不同。
再加上它把排序放在 AIV 上、和 AIC 的 score 并行（`MIX_AIC_1_2` + 显式跨核 flag +
GM 暂存 `vec1ResIn32Gm`），所以排序既"定宽"又"躲在并行里"。
我们之前只测到"总时长不变"，源码补上了"为什么"。

这个发现也解释了 `05.4` 里我们为什么按"每段 512 个候选"设计：
我们比它窄，k 不大时没必要学它的 2048 定宽。

---

> **形状对照（就地复习）**：CANN 的 indexer 用定宽 tile，我们的 decode tile 是
> `[4, 192]`（M=真实 head、N=页宽）。两边都把 192 列当"一页"，差别在 M：我们不再补到 16。
> 页宽在 NVIDIA 部署里是 196、Ascend 上是 192（CANN 要求 16 的倍数），所以同一条 trace
> 的 `columns` 不同：17248 vs 16896。

## 8.4 decode 的 cube tile 其实和我们一样

很多人会以为厂商靠"大 M 打包"赢（它确实有 `M_BASIC_BLOCK_L0=128`）。
但对 decode 逐个 request 看：

- 每个 request 只有 1 行 query（`s1=1`）；
- `mBaseSize = s1BaseSize × gSize`，尾块 `actMBaseSize = 1 × 4 = 4`；
- dot 的 N 是 `S2_BASIC_BLOCK = 256`。

**所以它在 decode 上的 dot 也是 M=4、N=256**——和我们的 M=4、N=192 同一量级。
它并没有把多个 request 的 K 拼在一起（页表不同，拼不了）。

那它的 int8 `aic_mac_ratio` 为什么是 41.8%，而我们是 11%？因为 vllm-ascend 的
quant 版包装把 q **补到 64 个 head**（`_PADDED_HEADS_INT8 = 64`），
M 变大 16 倍，乘加自然多。这不是 tiling 优势，是"输入被补零"。

---

## 8.5 管线对照

| 指标（rows=512） | CANN bf16 | 我们 bf16 | CANN int8 | 我们 int8 |
| --- | ---: | ---: | ---: | ---: |
| AIC mac | 15.5% | 19% | 41.8% | 11% |
| AIC scalar | 92.8% | 90% | 72.2% | 63% |
| AIV vec | 36.7% | 7~15% | 44.4% | 28% |
| 选择 | 并行、定宽 2048 | grouped：组内排序，藏进 dot | 同左 | 逐页 + segmerge |

两边 **score 都是 scalar 主导、量级接近**；我们真正输的是：
选择要么是一个独立阶段（int8），要么虽然融进了打分，但 merge 还占 8~12%（bf16）。

rows=256、columns=16896 的逐 kernel 实测把这句话量化了（`do_bench_npu` +
`kernel_details.csv`，15 次平均）：

| 路径 | 打分 | 选择 | 合计 |
| --- | ---: | ---: | ---: |
| bf16 grouped（选择已融合） | 565.4 µs | 64.5 µs | 629.9 µs |
| bf16 page + segsort | 507.6 µs | 240.3 µs | 747.9 µs |
| int8 page + segsort | 424.9 µs | 241.5 µs | 666.4 µs |

int8 的**打分段比 bf16 快 16%**（K 字节减半，rows=256 时 411 MB / 424.9 µs ≈ 0.97 TB/s，
已经贴住 HBM），却因为"选择必须单独发一轮"把优势全还回去。融合对 bf16 值 −15.8%；
int8 想同样融合被编译器挡住——四种写法全部编不出来，见 `07 §7.11`。

---

## 8.6 可搬 / 不可搬

| 项 | 判断 | 原因 |
| --- | --- | --- |
| L1 上 3-buffer 拼装 K（`KeyNd2NzForPA`） | ❌ | 接口有（`tle.dsa.alloc(L1)` + `tle.dsa.copy`），但与 `tl.dot` 同 kernel 会崩（`09.1`） |
| 手写 3/2-buffer + 显式 flag | ❌ | 需要 `sync_block_*`（要 PATCH_V4），且收益被固定成本吃掉（`07.3`） |
| 定宽排序 + 晚 `Extract` | ⚠️ | 我们更窄；k>2048 时才值得参考 |
| 选择按 AIV 拆行 | ❌ | `sub_vec_id` 恒为 0（`07.5`） |
| 选择与 score 并行 | ❌ | 编译器不允许 TLE+dot（`09.1`）；我们用"组内排序"部分实现了 |
| fixpipe 随路反量化 | ❌ | IR 没有 scale 操作数（`07.6`） |

---

## 8.7 结论

- **算法族相同**（硬件 sort/merge 族 + fixpipe），**decode 的 dot 形状相同**（M=4、N≈256）；
- 差距来自"选择与打分的并行方式"和"手写流水深度"；
- 剩下能到 0.95 的结构性手段（单 kernel 内 AIC/AIV 分工）在 Triton 里表达不了，
  需要 AscendC 或等编译器支持。

这也解释了为什么我们做到 1.0 附近之后，继续在 Triton 里抠的收益越来越小。
