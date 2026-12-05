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

**可泛化的教训**：**流水化的收益 ∝ 被隐藏的那部分占比**。我们的每页向量尾巴太短
（AIV vec 只占 15%），手工流水的固定成本（flag/scope）盖过了收益。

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
**~35 ns/页**。even 如果编译器修好 cbuf，也要"一次 gather 覆盖几十页"才摊薄，
而 bf16 一页 48 KB、UB 只放得下 2~3 页。

**可泛化的教训**：gather 类原语的收益 = "省下的标量/描述符" − "每次 gather 的固定开销"；
在"每页很小、次数很多"的场景（decode）里通常不划算。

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

| | 会话开始时 | 现在 | 相对提升 |
| --- | ---: | ---: | ---: |
| decode bf16 | 0.638 | **0.724** | **+13.5%** |
| decode int8 | 0.716 | **0.891** | **+24.4%** |

分解（乘法关系已核对）：`0.638 × 1.038（dot M）× 1.031（流水重扫）= 0.683`、
`0.716 × 1.105 × 1.032 = 0.816`（实测 0.810，在 ±1% 漂移内）。

各档参考（bf16 / int8，rows=512 的两个池）：0.643/0.570 与 0.604/0.586 量级，
即**大 batch 我们仍是 CANN 的 0.57~0.64 倍**——差距的大头是"选择是独立阶段"
（见 `11`），不是 score。

> 2026-12-05 追加：int8 的内页无 mask 载入（`bf6c5ac`）和 rows>64 的共享 segsort
> 直调（`14d4579`）之后，Decode kernel 均值到 **bf16 0.724 / int8 0.891**。
> 上面那句"分解"是上一段的归因，不再适用于当前数值。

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
