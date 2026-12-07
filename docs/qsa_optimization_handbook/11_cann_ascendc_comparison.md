# 11. 与厂商 AscendC 实现对照

> 源码：`github.com/hicann/ops-transformer`，`attention/lightning_indexer/`
> （int8 版 `attention/quant_lightning_indexer/`）。
> 本机镜像只有 aclnn 头文件和编译产物，源码不在镜像里。

## 0. 一句话

两边**算法族相同**（硬件 sort/merge 族 + fixpipe），**decode 的 cube tile 形状也相同**
（M=4、N=256）；差距来自"选择与打分并行 + 选择定宽 + 手写 3/2-buffer 流水"，
而这几条在 Triton 里都没有对应表达。

## 1. 怎么拿到源码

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

`MIX_AIC_1_2` = 每 block 1 AIC + 2 AIV，正好解释我们 profiler 里的 **Block 20 / Mix 40**。

## 2. 关键常量（arch22，k ≤ 2048）

```c
// kernel_arch22.h
s2BaseSize = S2_BASE_SIZE;                                   // 512
s1BaseSize = isSparseCountOver2K ? 8192/sparseCount*2 : 8;   // k<=2048 -> 8
mBaseSize  = s1BaseSize * gSize;                             // 8 * 4 = 32
// cube service
KEY_BUF_NUM=3; QUERY_BUF_NUM=2; L0_BUF_NUM=2;
M_BASIC_BLOCK=256; S2_BASIC_BLOCK=256; D_BASIC_BLOCK=128;
M_BASIC_BLOCK_L0=128; S2_BASIC_BLOCK_L0=128; D_BASIC_BLOCK_L0=128;
// vector service
BASE_TOPK = 2048;
virTopK = isSparseCountOver2K ? sparseCount : BASE_TOPK;
```

## 3. 三个关键结论

### 3.1 「k 扫平」是定宽 + 并行，两者都有

`virTopK` 在 k≤2048 时恒为 2048：排序宽度不变，只有最后的 `Extract` 按 k 截取。
所以 k=8 与 k=2048 做的是**同样宽**的排序。它同时又跑在 AIV 上、与 AIC 的 score
并行（`MIX_AIC_1_2` + 显式跨核 flag + GM 暂存 `vec1ResIn32Gm`）。
我们的 k 扫描之所以平，也是这两个原因的叠加（我们只测到了"总时长不变"，
源码给出了"为什么"）。

### 3.2 decode 的 cube tile 和我们一样

`s1BaseSize=8` 只在"一个 request 有 ≥8 行 query"时才有意义；decode 每个 request
`s1=1`，尾块 `actMBaseSize = 1 × gSize = 4`，dot 的 N 是 `S2_BASIC_BLOCK=256`。
**它也没有跨页做更大的 dot**（跨页只发生在 L1 的逐页 nd→nz 拼装 `KeyNd2NzForPA`）。
所以"厂商靠 M=128 打包赢我们"这个说法对 decode 不成立；
int8 的 mac 差 3.3 倍是 vllm-ascend 把 quant 版 q 补到 **64 head** 造成的。

> 2026-12-07：我们发现 plain `tl.dot` 支持 N=192，于是把 decode 的 tile 改成
> **N=192（正好一页）**，比 CANN 的 256 窄 25% 且没有 padding，bf16 再快 9~17%
> （`01` §7）。这条对照表里的 N=256 是改动前的状态。

### 3.3 差距在哪

| 指标（rows=512） | CANN bf16 | 我们 bf16 | CANN int8 | 我们 int8 |
| --- | ---: | ---: | ---: | ---: |
| AIC mac | 15.5% | 19% | 41.8% | 11% |
| AIC scalar | 92.8% | 90% | 72.2% | 63% |
| AIV vec | 36.7% | 7% | 44.4% | 28% |
| 选择 | 并行、定宽 2048 | bf16 已并行（分组，`14`） | 并行、定宽 2048 | 串行、每段 512 |

也就是说：**两边的 score 都是 scalar 主导、量级接近**。差距原本是"选择是一个独立
阶段"；现在 bf16 用分组路径把同样的 AIC/AIV 分工做出来了（`14`，大档 −18~−23%），
只剩 int8 仍是串行。另一个差距是手写的 3/2-buffer 流水，Triton 表达不了（`10.3`）。

## 4. 可搬 / 不可搬

| 项 | 判断 |
| --- | --- |
| L1 上 3-buffer 拼装 K（`KeyNd2NzForPA`） | ❌ 接口其实有（`tle.dsa.alloc(L1)` + `tle.dsa.copy` UB→L1），但与 `tl.dot` 同 kernel 会崩（`Unknown PIPE`）；nd2nz 只有编译器开关和 `gather_gm_to_l1`（慢 16×） |
| 3/2-buffer 手写流水 + 显式 flag | ❌ 需要 `sync_block_*`（要 PATCH_V4）且收益被固定成本吃掉（见 `10.3`） |
| 固定宽度排序 + 晚 `Extract` | ⚠️ 我们是每段 512，已比它窄；k>2048 时才值得参考 |
| 选择按 AIV 拆行（每 AIV 4 行） | ❌ `sub_vec_id` 恒为 0（见 `10.5`） |
| 选择与 score 并行 | ✅ bf16 已落地：GM workspace + 普通张量绕开 TLE+dot 的 UB 冲突（`14`）；int8 仍 ❌（4 字节乘积 +7%） |
| fixpipe 随路反量化 | ❌ IR 没有 scale 操作数（见 `10.6`） |

## 5. 可泛化的思想

> **对照实现的价值在于"确认自己的位置"，而不是"抄它的参数"。**

- 先对齐"结构性事实"（tile 形状、算法族、谁和谁并行），再谈参数；
- 差异要归因到"能力"（编译器/硬件原语）还是"选择"（我们没做）——
  这次大部分是能力，所以继续在 Triton 里微调收益有限；
- 厂商实现里最值得学的其实是**分工方式**（cube/vector 两个 service），
  而这恰好是 Triton 目前表达不了的。
