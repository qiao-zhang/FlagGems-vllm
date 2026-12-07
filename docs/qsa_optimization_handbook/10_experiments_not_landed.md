# 10. 没落地的实验：为什么不做（以及它们教会我们什么）

这一篇把"看起来该更快、但实测没赢/被编译器挡住"的方向集中起来，每条都给出
**想法 → 为什么诱人 → 实测 → 结论 → 可泛化的教训**。很多"为什么"比"做了什么"更有价值。

---

## 10.1 把选择融进 score kernel（同一 kernel 内 AIC/AIV 重叠）

**想法**：CANN 的 fused op 把 top-k 藏在打分里（见 `11`）；我们也可以在一个 kernel
里"打完分行就选"。

**为什么诱人**：探针证明同一 kernel 内 cube/vector 能重叠——只做 dot 238 µs、
只做向量 541 µs、两者一起 **613 µs**（而不是 779），即 **dot 的 70% 被向量流水盖住**。
按总量算，我们的选择约 570 µs 向量工作 vs 打分约 1100 µs cube 工作（比例 0.5），
足够藏。

**实测**：

1. 把 `sort_1d_pack` 塞进真实 score kernel → **编译器崩**：
   `ConvertLinalgIRToBinary: LLVM ERROR: Unknown PIPE!`（见 `12`）；
2. 二分到最小触发点：只要 kernel 里同时有 `tl.dot` 和**任何** TLE 方言操作
   （连 `tle.dsa.alloc` 单独出现都算）就崩，0.3 秒；
3. 退而求其次：只融合"选择"阶段（sort+merge，无 dot）——见 10.2。

**结论**：不是算法问题、不是 UB 问题（k=512 的 sort tmp 只要 48 KB），是编译器对
"TLE + dot"的流水线判定。

**可泛化的教训**：融合的收益前提是"两个阶段用不同管道"（cube vs vector）；
但 Triton 层的 TLE 与 dot 目前互斥，这条只能在 AscendC 里做。

---

## 10.2 只融合选择阶段（sort + topk 一个 kernel）

**想法**：把 `seg_sort → merge_level → merge_final` 三个 launch 合成
"一行一个 CTA：先排各段、再归并"。不碰 dot，绕开 10.1 的 bug。

**实测**（原型在 `tools/qsa_fused_select_proto.py`，cols=16384、4 段、结果逐行精确）：

| rows | 融合版 | 现状 | 比 |
| ---: | ---: | ---: | ---: |
| 128 | 124.0 µs | 114.2 µs | **0.92×（回退）** |
| 512 | 399.7 µs | 433.3 µs | **1.08×** |

**为什么没到 10%**：

1. 收益只有三块：少 3 次 launch、proposal 少一次 GM 往返（~10 MB）、
   不同 CTA 的 vec/scalar 互补；前两块合计只有 20~40 µs；
2. rows=128 反而回退：现状的排序开 **200 个 CTA**（`ff8c7eb` 的 −15% 来自这里），
   融合版"一行一个 CTA"只有 128 个，波次更碎、尾块更差；
3. cols=16896（5 段）还要多一次 2 路归并，而归并算子只对**原有调用形态**稳定
   （动态 way/长度/目标槽 → `vector core exception` 或提前停在 450~510 条）。

**可泛化的教训**：融合省的是"launch + 交接"，但如果因此**丢掉细粒度调度**，
收益会被吃掉。判断标准应该是"每 CTA 的任务长度是否仍然足够短"。

**2026-12-05 补测（decode 的真实宽度 16896 = 4×4096 + 512）**：把原型扩成
5 段（4 段 4096 + 1 段 512），归并按生产 `_ascend_topk_seg_merge_kernel` 的
两级形状（4 路 → SA，再 SA + 第 5 路）原样搬进同一个 kernel：

| 形态 | 结果 |
| --- | --- |
| cols=16384（4 段，单次 4 路归并，原型） | ✅ 逐行精确，rows=512 **1.06×**、rows=128 **0.89×** |
| cols=16896 / 20480（5 段，kernel 内两次归并） | ❌ `vector core exception`（两种宽度都复现） |
| 5 段，只把归并搬进 kernel（props 由生产 sort 预填） | 不崩，但结果不精确（丢 proposal） |

结论：**5 段的融合在当前编译器上不可用**——同一个 kernel 里两次
`merge_exhaust_sort4`（way 数 4 和 2）就是 `10.7` 里记录的"动态 way/长度"形态。
decode 的宽度固定是 5 段，所以这条融合只能停在 4 段的原型上，无法落地。

---

## 10.3 手写 TLE 流水（score kernel）

**想法**：像厂商那样在一个 block 里手动 `sync_block_set/wait` 双缓冲，
让下一页的 DMA 与当前页的 dot 重叠。

**实测**：

1. 任何 `sync_block_set/wait` 在 CANN 9.2.1 上都要 `PATCH_V4=1`
   （bytecode 版本问题，见 `12`）才编得过；
2. 编过之后：把 relu/sum/store 包进 vector scope，**15.7→11.3 µs**（在 64 页微基准上），
   但落到真实 decode kernel 上是**中性/略降**（14 shape 均值 0.567→0.555）；
3. 与厂商的差距不在"有没有手写同步"：它的 selector/cube 分两个 service、
   K 在 L1 里 3-buffer，这些在 Triton 里没有对应表达。

> 2026-12-05 更新：`sync_block_*` 在本机其实**可以**用（不需要 patch），
> 条件是 kernel 里真有 cube/vector 工作；之前的失败来自 `tle.dsa.alloc(UB)` 与 `tl.dot`
> 共存（见 `12.1`）。按 PR #1114 重试的完整结果（L1 copy −2%、双 buffer 无收益、
> 分组融合撞 UB 墙）在 `10.12`。

**可泛化的教训**：**流水化的收益 ∝ 被隐藏的那部分占比**。我们的每页向量尾巴太短
（AIV vec 只占 15%），手工流水的固定成本（flag/scope）盖过了收益。

---

### 10.3.1 手写流水的代码示例

想做的形态（两页 K 乒乓 + 一条 cube→vector 事件）：

```python
@triton.jit
def score_pipelined(Q, K, Table, Visible, Out, ...):
    kb0 = tle.dsa.alloc([BLOCK_N, 128], K.dtype.element_ty, tle.dsa.ascend.L1)
    kb1 = tle.dsa.alloc([BLOCK_N, 128], K.dtype.element_ty, tle.dsa.ascend.L1)
    prod = tle.dsa.alloc([PAD_HEADS, BLOCK_N], tl.float32, tle.dsa.ascend.UB)
    for row in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        q = tl.load(Q + row * SQ0 + heads[:, None] * SQ1 + dims[None, :], ...)
        for tile in tl.range(...):
            buf = kb0 if tile % 2 == 0 else kb1          # 乒乓
            with tle.scope(core_mode="cube"):
                tle.dsa.copy(kp, buf, [BLOCK_N, 128])     # 下一页的 K
                tl.dot(q, tl.trans(tle.dsa.to_tensor(buf)))  # 当前页的 dot
                tle.dsa.to_buffer(prod, bind_buffer=prod)
            sync_block_set("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_S)
            sync_block_wait("cube", "vector", 1, PIPE.PIPE_FIX, PIPE.PIPE_S)
            with tle.scope(core_mode="vector"):
                p = tle.dsa.to_tensor(prod, writable=False)
                tl.store(Out + ..., tl.sum(tl.maximum(p, 0.0), axis=0))
            sync_block_set("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_S)
```

落地时依次撞到三件事（都有实测）：

1. **`sync_block_*` 编不过**：CANN 9.2.1 的 `bishengir-opt` 解析不了 FlagTree 为它生成的
   bytecode（见 `12`）；只有 `PATCH_V4=1` 才能编过（见 `12`）。
2. **编过也不赚**：把 relu/sum/store 包进 vector scope，64 页微基准 15.7→11.3us，
   但真实 decode kernel 14 shape 均值 **0.567→0.555**（中性/略降）。
3. **真正的差距不在这里**：CANN 的 AIV vec 占 36.7%，我们只有 7%——我们每页的向量
   尾巴太短，把它"藏"到 cube 后面省不出时间；CANN 是把**整个选择阶段**放到 AIV 上
   与 AIC 的 score 并行，而不是只藏一个 epilogue。

---

## 10.4 TensorView（gather view）

**想法**：一次 gather 多个物理页喂给 dot，减少页表标量访问和 page 循环。
官方用例（`paged_kv_block_gather`）证明 gather 本身可用。

**实测（三种形态）**：

| 形态 | 结果 |
| --- | --- |
| 3D view `tile=[2,192,128]`，dot N=384（2 页对齐） | ❌ N 非 2 的幂，`ConvertLinalgIRToBinary` 失败 |
| 3D view `tile=[2,64,128]`，N=128 | ✅ 编译，`maxdiff=7.6e-06` |
| 2D 扁平 view `tile=[512,128]`，N=512 | ❌ `expected 'cbuf', but provided 'ub'`（gather 落 UB，dot 要 CBUF） |

再加一条量级判断：32 KB 的 gather+dot 是 **6.5 µs**，同样数据的连续 load+dot 是
**1.9 µs**——每次 gather 约 **4.6 µs** 固定开销；而现状逐页 affine load 折合
**~35 ns/页**。即使编译器修好 cbuf，也要"一次 gather 覆盖几十页"才摊薄，
而 bf16 一页 48 KB、UB 只放得下 2~3 页。

**可泛化的教训**：gather 类原语的收益 = "省下的标量/描述符" − "每次 gather 的固定开销"；
在"每页很小、次数很多"的场景（decode）里通常不划算。

---

### 10.4.1 TensorView 的代码示例

三种形态都试过（`tle` 的 gather/描述符视图）：

```python
# 形态 A：两页一次 dot，N = 384（非 2 的幂）
keys = gather_pages(K, pages=[p, p + 1]).reshape([2, 192, 128]).reshape([384, 128])
prod = tl.dot(q, tl.trans(keys))        # N=384 -> ConvertLinalgIRToBinary 失败

# 形态 B：两页各取 64 列，N = 128（能编，maxdiff 7.6e-6）
# 形态 C：扁平 gather [512, 128]，N = 512
prod = tl.dot(q, tl.trans(keys))        # 'expected cbuf, but provided ub'
```

量级判断：32 KB 的 gather+dot 是 **6.5us**，同数据连续 load+dot 是 **1.9us**，
即每次 gather 约 **4.6us** 固定开销；而现状逐页 affine load 折合 **~35ns/页**。
bf16 一页 48KB，UB 只放得下 2~3 页——一次 gather 覆盖不了足够多的页来摊薄，
所以在 decode 这种"页多、页小"的形态里不成立。

---

## 10.5 `sub_vec_id`（把行拆给两个 AIV）

**想法**：CANN 的 vector service 每个 AIV 处理 `s1BaseSize_/2 = 4` 行；
我们也可以在一个 block 内把行分给 2 个 AIV，降低每行固定开销。

**实测**：

| 探针 | 结果 |
| --- | --- |
| `sub_vec_num()` | `2`（每 block 确实占 2 个 AIV） |
| `sub_vec_id()`（哨兵数组） | **恒为 0**（第二个槽始终是 -1） |
| `off = sid*N + lane` | 34.5 µs 但 **maxdiff 1e+02**（两边算同一半） |
| `if sid == 0` 单 AIV 做 2N | 57.4 µs，正确 |

**结论**：本版 triton-ascend 的 `sub_vec_id` 是未接线的占位钩子；两个 AIV 的并行
由编译器的 auto sub-block bind 负责。CANN 的"每 AIV 4 行"无法照搬。
（附带 A/B：`enable_auto_bind_sub_block=False` / `auto_tile_and_bind_subblock=False`
在带宽受限的探针上没有差别。）

---

## 10.6 fixpipe 随路反量化（int8 的 288 µs）

**想法**：int8 的两个反量化乘（`*qs`、`*ks`）能不能让 fixpipe 顺带做掉？

**三层结论**：

1. **硬件支持**：`pto/common/fixpipe.hpp` 里 `DEQF16`（int32→half，标量）/
   `VDEQF16`（int32→half，**逐通道**）；910B（a2a3）枚举值 5/4；
   厂商 matmul 用 `SetQuantScalar` / `SetQuantVector` 驱动。
2. **编译器不支持**：HIVM 的 `fixpipe_pre_quant_mode` 只有
   `NO_QUANT/F322F16/S322I8/F322BF16`，`create_fixpipe` 没有 scale 操作数；
   `hivm-inline-fixpipe` 只融合 cast/relu/store。
   实测生产写法的 IR：`pre_quant` 命中 0、`vmul` 372 个、`deq` 0 个；
   对照 bf16 relu 能命中 166 次 `pre_relu`（说明 pass 在工作）。
3. **Triton 没有 API**：`extension.fixpipe()` 把 `pre_quant/pre_relu` 写死成
   `NO_QUANT/NO_RELU` 且只支持 910_95；`semantic.fixpipe` 没有 scale 参数。

**可泛化的教训**：硬件能力 → 编译器 IR → 语言 API 是三层独立门槛；
"硬件支持"不等于"能用"。

### 2026-12-05 再调研：硬件/编译器/AscendC 三层逐条落实

**1）硬件与 ISA（910B 确认真有）**

- `pto/common/fixpipe.hpp` 的 `QuantMode_t` 注释列全了：
  `DEQF16`（int32→half，标量量化）、`VDEQF16`（int32→half，**tensor/逐通道**量化）、
  `QF322B8_PRE`/`REQ8`/`VREQ8` 等；
- `pto/npu/a2a3/`（a2a3 = 910B）里有 `SetQuantScalar.hpp` / `SetQuantVector.hpp`，
  后者直接 `set_fpc((addr >> 7) << 8)`，把一块 **Scaling tile** 的地址写进
  FPC 的 Quant_PRE 字段；
- `a2a3/common.hpp` 的 `GetVectorPreQuantMode()` 在 `int32→half` 时返回
  `VDEQF16`；AscendC matmul 里 `SetQuantVector`/`SetQuantScalar` 就是驱动它
  （`quant_processor_fixpipe.h`、`copy_cube_out_fixpipe.h`）。

**2）编译器（Triton 实际走的那条）仍然不行**

- `strings bishengir-opt`（**CANN 9.1.0 和 9.2.1 都一样**）里
  `fixpipe_pre_quant_mode` 的合法值只有
  `NO_QUANT / F322F16 / F322BF16 / S322I8` —— 没有 `DEQF16/VDEQF16`；
  往里写别的值会报 `Invalid attribute 'pre_quant'`；
- `hivm-inline-fixpipe` 只能把 `vcast`/`vrelu` 折进 fixpipe（IR 里能看到
  `pre_relu` 命中，`pre_quant` 只有 cast 模式）；
- Triton 的 `al.fixpipe()` 只支持 910_95、且把 `pre_quant` 写死成 `NO_QUANT`；
  `al.ascend_address_space` 虽然有 L0C，但语言层没有"把 `tl.dot` 的 L0C 结果交给
  自定义 op"的入口。

**3）唯一可行的绕法：AscendC 混合编程（ccec JIT）**

TLE 支持 `@dialect(name="cann", file="xxx.cpp")` 把**自备 AscendC 源码**混进
Triton kernel（ccec 编译成 aicore bitcode，缓存在 `~/.triton/cache`），
`custom_ops/` 里 `gather_gm_to_l1` 就是"cube/MTE2 + `__cbuf__` 目标"的先例。
要走 fixpipe 反量化，就得写一个 AscendC 自定义算子，**自己拥有 cube matmul**：
`GM→L1(paged K) → mmad(q, K) → set_fpc(ks tile) → fixpipe(VDEQF16) → UB/GM`。
也就是把 `tl.dot` 换成自定义算子，代价是放弃编译器的 CV 自动调度和 fixpipe 融合，
需要手写 L1/L0 流水——和厂商 LightningIndexer 的做法一致，属于 1~2 天的 AscendC
原型，不是改几行 Triton。

**4）值不值得做**

- 对现有 int8 路径：能去掉 `10.6` 里那 288 µs 的 per-page 反量化 epilogue；
- 对 int8 分组路径：乘积可以从 4 字节压到 2 字节（fp16），并且省掉 `k_scale` 的
  gather——这正是 int8 grouped 现在 +7% 的两大来源，做完有机会转成 −5~−10%；
- 风险：自定义 matmul 的流水要自己调，未必能达到编译器现在的 cube 利用率。

### 2026-12-05 原型第一步：ccec 自定义算子能发出 VDEQF16

`docs/qsa_tutorials/assets/asc_fixpipe_deq_probe.cpp` 是一个**编译级**探针：
一个 `extern "C" __aicore__ _mlir_ciface_*` 函数，参数是 `__cc__ int32`（L0C）、
`__gm__ half`、`__cbuf__ float`（逐通道 scale），函数体

```cpp
set_fpc(((uint64_t)fp >> 7) << 8);
pipe_barrier(PIPE_FIX);
copy_matrix_cc_to_gm_intrin<int32_t, half>(args);   // args.pre_quant = VDEQF16, pre_relu = 1
```

用
`ccec --cce-aicore-arch=dav-c220-cube -I <AscendNPU-IR>/bishengir/lib/Template/include ... -emit-llvm -c`
**编译通过**（只有一个 `__aicore__` 重定义的 warning）。说明：

- `VDEQF16 + pre_relu` 在 ccec 这条路上是可表达的（bishengir 那条路不行，见上）；
- 逐通道 scale 的写法就是 `set_fpc((addr>>7)<<8)` + `PIPE_FIX` barrier，
  与 `pto/npu/a2a3/SetQuantVector.hpp` 完全一致；
- Template 库里还带现成的 MLIR 包装
  `_mlir_ciface_mma_tile_*` / `_mlir_ciface_fixpipe_*`（FixpipeUtils.h /
  LocalMmadUtils.h），生产版自定义算子可以直接调它们，不必手写
  L1→L0A/L0B 的 fractal 搬运。

**还没做的**：把 `mma_tile` 和 fixpipe 串起来、在 Triton kernel 里用
`@dialect(name="cann", file=...)` 调通，并对一页 K（192×128）做数值与吞吐对比。
风险点在于 L1/L0 的布局参数（NZ fractal、`src_stride`/`dst_D`）和逐通道 scale
的 uint64 编码。

### 2026-12-05 决定性的 A/B：这个 epilogue 本来就是免费的

在动手写 AscendC 之前，先量了"fixpipe 反量化到底能省多少"——直接改 int8 score
kernel 的每页 epilogue（`docs/qsa_tutorials/assets/` 里的探针同构），三种写法：

| epilogue | rows=512 | rows=128 | rows=64 |
| --- | ---: | ---: | ---: |
| 现状：`relu(dot).to(fp32) * qs` → sum → `* ks` | 2636.9 µs | 669.4 µs | 346.6 µs |
| fixpipe 式：硬件做 relu+ks，vector 只 `sum(x*qs)` | 2634.3 µs | 668.9 µs | 346.1 µs |
| 去掉 qs 乘 | 2638.6 µs | 669.6 µs | 347.0 µs |
| relu + 先 sum 再 cast | 2636.4 µs | 669.5 µs | 346.2 µs |

**四者差异 < 0.2%**（同进程交替）。也就是说 int8 的每页 epilogue 已经被 cube/DMA
完全盖住，`10.6` 里那个"288 µs"是**孤立微基准**的数字，不在 score kernel 的关键路径上。

所以：**fixpipe 反量化对现有 int8 score kernel 的直接收益 ≈ 0**，不值得为它写
AscendC 自定义算子。它唯一还剩的用武之地是 int8 **分组路径**——把乘积从 4 字节压到
fp16 的 2 字节、并省掉按列 `k_scale` 的 gather（那正是 int8 grouped 现在 +7% 的两个
来源，见 `10.12`）；但分组路径本身还没转正，这个收益的量级也不值得单独开一个
AscendC 项目。结论：**先不做**，把 `mma_tile+fixpipe` 的原型留作"如果以后要做
int8 分组的 2 字节中间表示"的备用方案。

---

## 10.7 用 O(n) 选择替换排序（radix / histogram）

**想法**：top-512 of 16896 只需选择，不需要全排序。

**实测**：现成的 `radix_hist` 路线在同形状要 **71.5 ms**（比 segmerge 慢 **125×**），
根因是 `tl.histogram` 在这个后端不可用；另外"按 rank 落位"是逐 lane 散写，
单独测过 **8276 µs**（16896 个值压缩一次）。

**可泛化的教训**：一个更"聪明"的算法，如果它依赖的原语在目标后端实现得很差，
会比笨算法慢两个数量级。先测原语，再选算法。

---

## 10.8 其它否决项（一句话 + 数据）

| 实验 | 结果 | 结论 |
| --- | --- | --- |
| BLOCK_N=128（半页一 tile） | score 约 −1.7× | 页要两次 dot、50% padding |
| 双页 `tl.join` 拼 tile | `ub overflow` + `vinterleave` 类型不匹配 | 拼 tile 在 Triton 里不可行 |
| `gather_gm_to_l1` + dot | 36 ms vs 1.9 ms（16×） | 走 L1 的 gather 太慢 |
| 关闭自动多缓冲 | 0.0~0.2%（早期 −3.7% 是测量漂移） | 中性 |
| `num_warps` 1/2/4/8（M=4 后重扫） | bf16 317~318 µs、int8 1004~1006 µs | 噪声级，不动 |
| int8 的 `k_scale` 读路径 | AIV mte2 由 K tile 字节主导（32 KB/页 vs ks 384 B/页；ks 总量 ≈ 该管道 2.6%） | 没有可优化空间 |
| `live` mask 5→3 项、block_ptr（decode） | 噪声级 | 常量 mask 已被折进描述符 |
| 连续页段（flat (row,chunk) 重映射） | **−14~29%** | 行间 visible 差异导致失衡 |
| 页 lane=8 | +20% | 每 CTA 页数太少 |
| unroll=8 + 默认 num_stages（bf16） | +25% | 必须与 num_stages=1 一起 |
| 全行 4-segment 之外的 8 段排序 | 结果 capture 0.9978（错） | 路由规避 |
| k=2048 整段排序 | UB 144 KB 编不过 | 走半段路线（grid 40） |

---

## 10.9 当前对 CANN 的加速比（14 shape 均值）

> 这一格随每次改动刷新；数值来自 `benchmark/qsa_cann_ascend_baseline.py` 的
> 14 个 shape、kernel 模式、算术平均。

| | 会话开始时 | 2026-12-05 | 2026-12-07 | 累计 |
| --- | ---: | ---: | ---: | ---: |
| decode bf16 | 0.638 | 0.724 | **0.841** | **+31.8%** |
| decode int8 | 0.716 | 0.891 | **0.967** | **+35.1%** |

> 绝对均值有 ±5~12% 的跑间漂移；2026-12-07 的列只是一次样本，逐形状和 A/B
> 归因见 `13` §11 与 `14`。这一格现在只用来回答"总共走了多远"。

早期几笔的乘法归因（当时核对过）：`0.638 × 1.038（dot M）× 1.031（流水重扫）
= 0.683`、`0.716 × 1.105 × 1.032 = 0.816`。之后的涨幅主要来自：bf16 分组
（`14`，大档 −18~−23%）、两者的 pad-free 路由（小档 −10%）、页 lane 的
cap/中档规则（rows=1 −13~−16%）。

## 10.10 host 双流（score 与 topk 重叠）

**想法**：rows 切两半，`score(半1)` 与 `topk(半0)` 分两条 NPU 流，用 event 串联，
不改 kernel、不改接口。

**实测**（rows=512、columns=16896、bf16，探针 `/tmp/opencode/qsa_decode_dual_stream.py`）：

| 测量 | 第 1 次 | 第 2 次 |
| --- | ---: | ---: |
| 两个 topk，同一流 | 872 µs | 855 µs |
| 两个 topk，两条流 | **4137 µs（0.21×）** | **2860 µs（0.30×）** |
| 切半顺序执行 | 1898 µs | 1920 µs |
| 切半流水（score‖topk） | 2177 µs（0.87×） | 2102 µs（0.91×） |

对照组排除"是 Triton kernel 的问题"：2048² bf16 matmul（aclnn）1 个 0.111 ms、
2 个顺序 0.191 ms、**2 个双流 1.016 ms（5.3×）**。

```python
s0, s1 = torch.npu.Stream(), torch.npu.Stream()
ev = torch.npu.Event()
with torch.npu.stream(s0):
    logits0 = score_only(chunk0)      # select 被 capture 掉，只留打分
ev.record(s0)
with torch.npu.stream(s1):
    s1.wait_event(ev)
    topk_only(logits0)                # 与下面的 score(chunk1) 并行
with torch.npu.stream(s0):
    score_only(chunk1)
cur.wait_stream(s0); cur.wait_stream(s1)
```

**结论**：这个环境（910B4 / CANN 9.2.1）上**跨流 kernel 不重叠，还慢 3~5×**
（流切换 + 同步开销）。CANN 的并行是单个 `MIX_AIC_1_2` kernel 内 AIC 与 AIV
的并行，不是多流并发；`10.1` 才是唯一对的方向。完整账本见 `13` §6。

---

## 10.11 两页一次 dot（N=512，省一半页循环标量）

**想法**：score 是 scalar 主导（`11`：90%），每页一次循环控制/页表标量。把相邻
两个逻辑页的 K tile 拼成一个 `[512, 128]` 的 dot（N=512），页循环次数减半，
标量开销应随之减半——理论上 score 能 −20~30%。

**实测**（微基准 `/tmp/opencode/probe_two_page_dot.py`，只有 join + reshape + dot）：

```python
k0 = tl.load(k_ptr + n[:, None] * D + d[None, :])            # [256, 128]
k1 = tl.load(k_ptr + (BN + n)[:, None] * D + d[None, :])     # [256, 128]
kk = tl.reshape(tl.permute(tl.join(k0, k1), (2, 0, 1)), (2 * BN, D))
prod = tl.dot(q, tl.trans(kk), out_dtype=tl.int32)
```

bf16 和 int8 都编不过，bishengir 报：

```
[ConvertLinalgIRToBinary] encounters error:
[hivm-bind-sub-block] revert ...: bubble-up or verification failed
[NOTE] Ub overflow detected; ...
```

拼接后的 tile 是 `[512,128]`（bf16 128 KB / int8 64 KB），再加上 dot 的 staging，
超出 192 KB UB；`join/permute/reshape` 还会多一份中间拷贝。把 tile 缩到
`[2,128,128]`（每页 128 列）虽然放得下，但每页仍要 1.5 个 tile，页循环次数并没有
减少——等于回到现状。

**可泛化的教训**：在 UB 只有 192 KB 的硬件上，"用更宽的 tile 摊薄标量"会被
**tile 的字节数**卡死；能摊薄的宽度上限就是"一个 page tile"（page 192 → BLOCK_N 256）。

## 10.12 按 PR #1114 重试 TLE：同步能用了，但 buffer 放不下

2026-12-05 按 PR #1114（`[Ascend] Add Triton-TLE paged Flash Attention`）和仓库里的
`lightning_indexer.py` 重试 TLE 流水，结论分三层。

### 10.12.1 哪些写法现在能用

| 写法（都来自 PR #1114 / `lightning_indexer`） | 结果 |
| --- | --- |
| `tle.dsa.alloc(L1)` + `dsa.copy(block_ptr)` + `tl.dot(to_tensor(buf))` | ✅ 精确，比 `tl.load`+dot 快 **~2%**（512 行、88 页：2637→2606 µs） |
| 两个 L1 buffer 轮流装两页、一次发两个 copy 再 dot | ✅ 但 **无收益**（2646 µs，比单 buffer 还慢） |
| `tl.dot` + 普通张量 `sort_1d_pack` | ✅ 精确（不需要 patch） |
| `tl.dot` + `sync_block_set/wait` | ✅ 精确（不需要 patch） |
| `sort_1d_pack` + `sync_block` + `tl.dot` | ✅ 但需要 `PATCH_V4=1`（见 `12.2`） |
| 后端编译选项 `multibuffer` / `enable_vf_fusion` / `enable_mixed_cv` / `tile_mix_*` / `set_workspace_multibuffer=2` | 全部 ±1% 噪声（见下表） |

编译选项扫描（int8，full op，µs）：

| 配置 | 512 | 256 | 128 |
| --- | ---: | ---: | ---: |
| baseline | 1349.8 | 692.3 | 373.7 |
| `enable_mixed_cv` | 1346.9 | 697.8 | 373.3 |
| `enable_vf_fusion` | 1349.3 | 698.7 | 376.0 |
| `set_workspace_multibuffer=2` | 1404.6 | 725.9 | 386.1 |
| `disable_auto_inject_block_sync=True` | **1104.6** | **595.0** | **321.7** |

最后一行看起来是 **−16%**，但它是**错的**：关掉编译器自动插入的 block sync 后
`tests/test_qsa_select_paged_decode.py` **93/135 失败**（cube 结果还没落到 vector
就被覆盖）。自动 sync 是承重的，不能省。

### 10.12.2 分组融合（score+select 一个 kernel）：2048 宽的组能跑，且 −22%

按 PR 的结构：cube 每页算完 dot 把 **relu 后的乘积**写到 GM 的按行 workspace
`[rows, 4, columns]`，vector 在组边界把这一组的 4 个 head 求和、pad 到 pow2 后
`sort_1d_pack` 出 512 proposals，最后由 merge kernel 收尾。
组按 **列** 切（10 页 = 1920 列 ≤ 2048），不要求页对齐；9 组（最后一组 8 页）。

原型（`docs/qsa_tutorials/assets/qsa_grouped_select_probe.py`，bf16、full visible）：

| 步骤 | 时间 |
| --- | ---: |
| score only（逐页存 192 个 score） | 2659 µs |
| **grouped（score + 组内 reduce + sort）** | **2361 µs** |
| merge（两次 ≤4 路，见下） | 110 µs |
| **fused + merge** | **2514 µs** |
| 现状：score + segsort | 3229 µs |
| | **−22%** |

- **capture ratio 0.999990**（512/512 个索引、无重复）——bf16 存 relu 乘积带来的
  近阈值翻转在测试的 `1e-4` 容差内；int8 用 int32 乘积会更精确。
- 注意：这个原型里的 "score only" 基线是**没有 unroll 的慢版本**（88 页 2659 µs），
  所以 −22% 里有一部分是基线偏慢造成的；生产 kernel（unroll + 2 条页 lane）同形状
  只要约 1480 µs。真实收益见下面的生产化结果。

**merge 的坑**：9 路超过共享 merge kernel 的安全上限（它只对 ≤7 路正确，8 路是
已知的不精确情形），而"一个 kernel 三级归并"直接 `vector core exception`。原型把
它拆成两个 kernel：`merge_pairs`（0–3、4–7 各 4 路 → 两个 SA）+
`merge_final`（SA1、SA2、第 9 组，3 路 → 最终），两个都只用 ≤4 路调用，正确且只多
~50 µs。

**生产化结果（2026-12-05，接进 `qsa_select_paged_decode` dispatch）**：

| rows | 现状（score+segsort） | grouped（auto sync） | 差 |
| ---: | ---: | ---: | ---: |
| 512 | 1588 µs | 1509 µs | **−5.0%** |
| 320 | 1000 µs | 990 µs | −1.0% |
| 256 | 811 µs | 791 µs | −2.5% |
| 128 | 453 µs | 454 µs | +0.2% |
| 64 | 262 µs | 262 µs | 0% |

- 自动 sync 下**组内排序没有藏住**：sort 约 400 µs 仍串在关键路径上，收益只剩
  "省掉独立 topk 的启动/读写"那一小截，大 batch ~5%。门槛因此定在 **256 行**
  （低于它 grouped 反而 +5%）。

> 2026-12-07 更新：手写同步 + **2 条组 lane**（`GSPLIT=2`，见 `14` §5.5）之后，
> 门槛从 56 行降到 **8 行**；rows=32/53/64 分别 −15/−18/−13%，bf16 均值
> 0.841→0.894。上面"32/8/1 +1%/+27%/+42%"是 GSPLIT=1、阈值 56 时的旧结论。
- 关掉 `disable_auto_inject_block_sync` 可以拿到 **−15%**（512 行 1321 µs），
  但**结果是错的**（capture 0.36）：cube 写 workspace 和 vector 读取发生竞争。
- 手写 `sync_block_set/wait`（双缓冲 + 4 个事件；`PATCH_V4=1`）试过：
  rows=64 时**结果精确**（512/512 与旧路径完全一致），但宽 batch 直接
  `aicore execution timed out`（组被 `visible` 跳过时信号量计数对不上，或缺
  `sync_block_all` 收尾）。要吃到这 −15% 还需要把 handshake 调对
  （或改用 AscendC），不是再接几行代码的事。
- 端到端（auto sync）：bf16 kernel 均值 **0.724 → 0.733**（rows 320/512 −5~−9%），
  int8 不变（分组路径只接 bf16）。

**手写同步版本（当前默认，`FLAGGEMS_ASCEND_QSA_GROUPED_SYNC=0` 可关）**：
每个 `(row, group)` 用**独立的 workspace slot**，cube 永远不会覆盖 vector 正在读的
slot，于是跨核只需要一个事件——"第 g 组乘积已就绪"（cube `sync_block_set`、
vector `sync_block_wait`），**没有 vector→cube 的回写等待**。之前"双缓冲 + 4 个事件"
的死锁正是出在那个回写事件上（组被 `visible` 跳过时计数对不上）。
`sort_1d_pack + sync_block + tl.dot` 需要 bytecode v4，模块只在**这一个 kernel 的编译
窗口**内替换 `linalg_to_bc_by_triton_mlir_opt`，失败则自动回退到 auto-sync 路径。

| rows（池） | 现状 | 手写同步 grouped | 差 |
| ---: | ---: | ---: | ---: |
| 512 (2712) | 1607 µs | **1317 µs** | **−18.0%** |
| 512 (512) | 1523 µs | **1179 µs** | **−22.6%** |
| 320 (2712) | 1010 µs | 879 µs | −13.0% |
| 256 (512) | 800 µs | 623 µs | −22.1% |
| 256 (2712) | 806 µs | 749 µs | −7.1% |
| 128 (512) | 416 µs | 346 µs | −16.7% |
| 128 (2712) | 449 µs | 431 µs | −4.1% |
| 56 (2712) | 220 µs | 208 µs | −5.6% |
| 32 / 8 / 1 | — | — | +1% / +27% / +42%（门槛 56 行） |

端到端 bf16 kernel 均值 **0.716 → 0.777**。代价：workspace 是 `groups` 个 slot/行
（rows=512 约 75 MB），后续可以用 2~3 个 slot + 复用事件把内存降下来。

**int8 实测（已实现、正确，但不划算，没有启用）**：

| 形态 | 结果 |
| --- | --- |
| int8 grouped（auto sync） | capture 1.000000、512/512 与旧路径一致，但 rows=512 **+57%**（2093 vs 1331 µs） |
| int8 grouped（手写同步） | 同样精确，rows=512 **+7.1%**、256 +6.7%、128 +12%、64 +17% |

原因：int8 的 K 只有 1 字节，旧路径本身很快（score 925 + topk 450）；分组路径要把
**每个乘积按 4 字节 int32** 落 GM（bf16 路径只有 2 字节、且不需要按列乘 `k_scale`），
再加上"把每组 10 页的 `k_scale` gather 成一条 `[SEG]` 向量"的额外向量工作，正好把
重叠省下的时间吃回去。要让 int8 也赚，需要把乘积压成 2 字节或让 fixpipe 直接出
已量化的中间值，这两条在当前 Triton/fixpipe 接口下都做不到。

顺带修掉了一个编译器坑：在 `disable_auto_inject_block_sync` + `sync_block` 的 kernel 里，
`tl.maximum(int32_dot, 0)`（或 `int32_dot.to(fp32)`）紧挨着 store 会被错误地降成
**float 位模式的裸搬**。把 relu 挪到 vector 侧（store 原始 int32、load 后再
`maximum(x, 0)`）就正确了。

### 10.12.3 为什么不用 4096 宽的组（8 路以内）

如果坚持"组数 ≤ 8"（共享 merge kernel 的安全区），每组要 ≥ 2112 列，排序宽度
必须是 4096，编译期直接撞 UB：

```
ub overflow, requires 1867776 bits while 1572864 bits available   # 228 KiB / 192 KiB
```

账：K tile `[256,128]` bf16 = 64 KiB（双 buffer 128 KiB）+ sort `tmp` 12~16 k floats
= 48~64 KiB + 组内 score `[4,4096]` = 32 KiB + 输出 4 KiB。
`impl=1`（tmp 12288）、bf16 累加、`num_stages=1`、`multibuffer=False` 都试过，仍要
228 KiB。**192 KiB 装不下"K tile 流水"和"宽排序工作区"这两样**，所以最终选了
2048 宽的组 + 9 路（两段式）归并。

### 10.12.3.1 测试覆盖：解除 `(32, 1, 4, 2048)` 的注释

`tests/test_qsa_select_paged_decode.py` 的 `SHAPE_LIST` 末尾那行
`# (32, 1, 4, 2048),`（page=16 → **32768 列**）之前被注释，是因为旧版
persistent_topk 在这条路上直接 vector core fault：

- k=512：32768 列 = 8 段，超过共享 segsort 的精确上限（8 段已知不精确），
  于是走 persistent；旧实现的 8 路 fan-in 在 `merge_exhaust_sort4` 的动态 way
  形态上崩；
- k=2048：5~8 段走半段路线，旧实现同样崩（实测 rows=32 时只有 1/8 行对）。

换成 `6e5d3ec5` 的修正版（本树 `567fde2`）后，两条 topk 路径
（`tle` / `persistent`）都正确，解除注释后整套测试 **140 passed / 13 skipped**。
这个形状因此成为 8 段 + k=2048 的回归覆盖。

### 10.12.4 结论与生产化清单

- TLE 的**同步**和**自定义算子**在本机都能用；之前"完全不可用"的结论只对
  `dsa.alloc(UB)` 那一种写法成立（`12.1`）；
- 单 buffer 的 L1 copy 只值 **~2%**，双 buffer 没有额外收益；后端编译选项全是噪声；
- **分组融合已接进生产**（bf16，rows ≥ 56 手写同步 / ≥256 auto-sync）：
  自动 sync 下把 score+select 从 1588 → 1509 µs（−5%）；手写同步 + `PATCH_V4`
  后 rows=512 到 1317 µs（−18%），小池 −22.6%。完整实现、回退和数据见 `14`；
- **int8 的分组版已实现但未启用**：结果精确，但 +7%（4 字节 int32 乘积 +
  `k_scale` gather）。要转正需要 2 字节中间表示（fixpipe/AscendC，`10.6`）；
- 风险与现状：workspace 约 72 MiB/卡（rows=512，9 组×4 头×2048）；
  `sort_1d_pack` + 组内 reduce 的 UB 余量很紧（2048 宽时约 160 KiB），
  改 tile / 组宽时要重新量。
### 10.12.5 融合 merge 的尝试与 aicore VEC fault（未落地，2026-12-07）

**为什么试**：rows≥256 时 merge 还占 7~9%（512 行约 95 µs）。这些行数用
`GSPLIT=1`（组 lane 已经中性），一行 9 组全在一个 CTA 里，组循环结束后可以直接
两级归并 + unpack，把 decode 从 2 个 launch 降到 1 个。

**实现**：`_merge_row_props` 用普通 `tl.load` 张量做 4 路输入
（`tl.reshape(tl.load(...), [4*2*TOPK])`），避免 `dot + dsa.alloc(UB)` 的
`Unknown PIPE`；然后复用 `_merge4_exhaust`，最后 `unpack_sort`。隔离 A/B：

| rows | 池 | 单独 merge kernel | 融合 | 差 |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 2712 | 674.7 µs | 653.8 | −3.1% |
| 320 | 2712 | 833.5 | 770.4 | −7.6% |
| 512 | 2712 | 1328.3 | 1250.2 | −5.9% |
| 256 | 512 | 572.0 | 527.2 | −7.8% |
| 512 | 512 | 1149.0 | 1040.6 | −9.4% |

选择逐行相同，看起来已经可以落地。

**问题**：同一进程跑完整的 14-shape sweep（bf16）时，256/320 行间歇报

```
aicore exception: The VEC instruction parameter is invalid
  (fixp_error0: 0x6000026, blk: 19, core: 10)
```

关掉融合（`_GROUPED_FUSE_MERGE=False`）后同一 sweep **14/14 通过**；把组 lane
固定成 2（排除 3 条 lane 的影响）仍复现，所以问题在融合本身。

**试过的修法**：

| 做法 | 结果 |
| --- | --- |
| 每行 `tile_pipe_barrier(PIPE_MTE3)`（传 enum） | `int()` 失败，编译回退 auto-sync |
| 每行 `tile_pipe_barrier(PIPE_MTE3.value)` | 编译通过，仍 VEC fault（256/512） |
| 每行 `tile_pipe_barrier(PIPE_ALL.value)` | 编译通过，仍 VEC fault（256/2712） |
| 用 `tl.split` + bitcast 替换 `unpack_sort` | 仍 VEC fault（512/512） |
| 每行 `sync_block_all("all", 0)` | grid-wide 屏障，宽 batch timeout |
| 每行 `debug_barrier(SYNC_IN_VF.VV_ALL)` | 不复现修复（仍 VEC fault） |
| 两阶段：先打分全部行，一次 barrier，再统一 merge | barrier 的可用形态仍未找到 |
| 同核 `sync_block_set("vector","vector",...)` | API 只支持 cube↔vector，编译报错 |

**判断**：两个最可疑的方向都被排除了——不是 `unpack_sort`（换成 `tl.split` 位运算
仍 fault），也不是简单的 MTE3 store → MTE2 load 顺序（PIPE_MTE3/PIPE_ALL barrier
都编译通过且仍 fault）。剩下的可能：

1. `sort_1d_pack` 与 `merge_exhaust_sort4` 在同一个 kernel 里共享/冲突了内部 UB
   scratch，编译器没有把它们当两个独立的 buffer 生命周期；
2. 或者 merge 自定义算子不能跟在 grouped sort 的向量流水后面（需要全新的 kernel）。

要验证只能进 AscendC/custom op，或者接受"merge 独立 kernel"（当前默认）。
按 packed 编码手工 unpack 是可行的（`tl.split` 已验证与 `unpack_sort` 逐位一致），
但它不是 fault 的根因。

结论：**不把 flaky 路径带进默认**。融合代码已移除，隔离 A/B 的数据留在这里，
以后换编译器/能控制 sort+merge 的 scratch 时可以再试。
