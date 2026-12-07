# 13. Decode 到 0.95 SpeedUp 的差距：怎么拆、还差什么

> 目标：decode 的 kernel 均值 SpeedUp（vs CANN，14 shape）≥ **0.95**。
> 现状（2026-12-07，最终依赖：PR 原版 persistent + BLOCK_N=192）：bf16 **1.017**、
> int8 **0.994**，28 个 (shape, dtype) 合在一起的算术平均 **1.006**
> （几何平均 0.978；中位 0.927；按延迟加权 0.910，因为大 shape 占时间）。
> bf16 的 128+ 行约 0.98~1.11，弱项是 rows=32~64（0.84~0.93）。
> 同一 commit 未改动的形状也能漂 ±5~12%，见 §11。
> （前一版带我们的 persistent grid patch 时是 1.031/1.003/1.017；decode 热路径
> 不用 persistent，两者差异在漂移内。）
> 相关：`10.3`/`10.3.1`（手写流水）、`10.4`/`10.4.1`（TensorView）、
> `10.10`（host 双流）、`11`（CANN 对照）、`14`（分组 score+select）。

## 0. 一句话

旧路径的时间账本是 **score 约 2/3、topk 约 1/3**。分组路径把 bf16 rows≥8 的
topk 藏进 score 的组边界（`14`），2/3 条组 lane 覆盖小 batch；**BLOCK_N=192**
又把每页 33% 的 padding 去掉（`01` §7），所以 bf16 从 0.72 走到
**0.85~1.24**（512/512 1.078、128/512 1.242）。**int8 没有分组**（乘积 4 字节 +
`k_scale` gather 让它 +7%），大档仍停在 0.72~0.79。厂商的 AscendC 实现从一开始
就是 `MIX_AIC_1_2`：AIC 跑 score、AIV 跑选择，跨核 flag——和我们的分组路径同构
（`11`），但它的 dot N 仍是 256，我们用 192。

Triton 层"把选择藏起来"的三条路都试过并量化了（分组路径是第四条，唯一成功的）：

| 做法 | 结果 | 章节 |
| --- | --- | --- |
| TensorView（gather 多页一次 dot） | 每次 gather 固定 4.6 µs，摊不薄；两种形状直接编不过 | §4 / `10.4` |
| 手写 TLE 流水（`sync_block_*` + vector scope） | 微基准 15.7→11.3 µs，真实 kernel 0.567→0.555（中性/略降） | §5 / `10.3` |
| host 双流（score 与 topk 分两条流） | **反向**：两个 topk 双流 855→2860 µs（0.30×） | §6 / `10.10` |
| **分组 score+select（同 kernel AIC/AIV 分工）** | **bf16 大档 −18~−23%，均值 0.716→0.777** | **`14`** |

结论：Triton 里唯一能重叠的是"同一个 kernel 内 cube/vector 分工"；分组路径已经
落地在 bf16，BLOCK_N=192 又把 score 的 MTE1 字节减少 25%。bf16 只剩 rows=32~64
的 0.85~0.91；int8 剩下的 2~4 个点需要把分组路径的中间表示压到 2 字节
（fixpipe/AscendC，`10.6`）。

## 1. 阶段账本（device，columns=16896，k=512，`do_bench_npu`）

当前生产路径（分组默认开启）：

| dtype | rows | full | score / grouped kernel | 选择 | 说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| bf16 | 512 | 1093~1125 µs | grouped 982 µs | merge 95~132 µs | BLOCK_N=192；1 页=1 tile |
| bf16 | 128 | 310~321 µs | grouped 269 µs | merge 52 µs | 2 条组 lane |
| bf16 | 64 | 176~186 µs | grouped+merge | — | 3 条组 lane（48~79 行） |
| bf16 | 32 | 103~112 µs | grouped 106 µs | merge 7 µs | 2 条组 lane（旧路径 score 83 + topk 47） |
| bf16 | 8 | 41~42 µs | grouped+merge | — | 2 条组 lane |
| int8 | 512 | 1266~1325 µs | score 925 µs | topk 451 µs | 旧路径；unroll 16 |
| int8 | 256 | 675~690 µs | score 471 µs | topk 236 µs | 旧路径；unroll 16 |
| int8 | 128 | 351~382 µs | score 244 µs | topk 127 µs | 旧路径；unroll 16 |

旧路径（bf16，rows=512，BLOCK_N=192）作为对照：score 950 µs + topk 469 µs
= 1419 µs；分组把它降到 1093~1125 µs（**−21~−23%**），其中 grouped kernel 982 µs
（score+组内 sort 已在一个 kernel），merge 约 95~132 µs（含 launch gap）。
rows=32 是另一个极端：grouped kernel（106 µs）比旧 score（83 µs）慢 28%，
但省掉 47 µs 的 topk，整算子仍快 14%。

> BLOCK_N 从 256 改成 192 后，以上 bf16 数字整体比早先的
> 1305~1395/369~379/... 低 9~17%（见 `01` §7）；int8 因为 K 只有 1 字节，
> 收益小（0.3~3.6%）。

（`docs/qsa_tutorials/assets/qsa_decode_profile.py --timing --device-timing`；
wall 时间含 host，rows≤64 时 host ~0.35 ms 反而是大头，见 `09`。）

topk 现在是**两个 launch**：shared seg-sort（sort + merge，无 pad，`9147246`）。
同进程今天复测 rows=512：sort 375.7 µs + merge 68.1 µs = 453.1 µs。再往下的空间
只有"融合/重叠"，不是"再调参数"：`10.7` 的 radix 路线慢 125×，`07` 的硬件排序
已接近下限。分组路径把这 453 µs 藏进了组边界（`14`）。

> 下面的逐形状表来自带 persistent grid patch 的那次运行（bf16 1.031 / int8 1.003），
> 用于看形状级差距；最终 PR 原版（grid=40）另一次运行是 bf16 1.017 / int8 0.994 /
> 合计 1.006，热路径不调用 persistent，形状级差异在 ±1~3% 漂移内。

## 2. 0.95 需要多少（逐形状，而不是只看均值）

用 benchmark 的同批 CANN 基线反推（`speedup = CANN / ours`；数字来自
`/tmp/opencode/bench_midlanes.json`，bf16 均值 0.841、int8 0.967）：

| dtype | rows | 池 | 现状 | CANN 基线 | speedup | 0.95 要求 | 需省 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bf16 | 512 | 2712 | 1093 µs | 1109 µs | **1.015** | ≤1167 µs | 已超过 |
| bf16 | 512 | 512 | 912 µs | 1013 µs | **1.111** | ≤1066 µs | 已超过 |
| bf16 | 256 | 2712 | 573 µs | 588 µs | **1.026** | ≤618 µs | 已超过 |
| bf16 | 256 | 512 | 478 µs | 531 µs | **1.111** | ≤559 µs | 已超过 |
| bf16 | 128 | 2712 | 310 µs | 313 µs | **1.010** | ≤329 µs | 已超过 |
| bf16 | 32 | 2712 | 103 µs | 87 µs | 0.840 | ≤91 µs | 12 µs（12%） |
| int8 | 512 | 2712 | 1266 µs | 948 µs | 0.749 | ≤998 µs | **268 µs（21%）** |
| int8 | 512 | 512 | 1266 µs | 962 µs | 0.760 | ≤1013 µs | 253 µs（20%） |
| int8 | 256 | 2712 | 675 µs | 530 µs | 0.786 | ≤558 µs | 117 µs（17%） |
| int8 | 128 | 2712 | 351 µs | 293 µs | 0.835 | ≤308 µs | 42 µs（12%） |

两个结论：

- **bf16 均值 1.031，128+ 行全部 ≥1.01**：512/512 与 256/512 都是 1.111、
  256/2712 1.026、512/2712 1.015、128/2712 1.010；真正弱的是 rows=32（0.84）、
  53（0.90）、56（0.92）。
- **int8 均值 1.003，但大档仍 0.75~0.84**：unroll 16 把大档拉近了 5~10%，
  512 行还差 253~268 µs（几乎等于 topk 451 µs 的 60%），仍需“选择重叠”或
  2 字节中间表示。

### 2.1 int8 曾经尝试过的一轮（2026-12-05）

- **score 重扫**：int8 在 rows≥256 改回 1 条页 lane（`_SCORE_PAGE_LANES_INT8`），
  交替 A/B 大档 −0.6~−4.2%；
- **选择融合**：decode 的 16896 是 5 段，kernel 内两次归并在当前编译器上
  `vector core exception`（`10.2`），只有 4 段原型可用（512 行 1.06×、128 行 0.89×）；
- **两页一次 dot**（想砍一半页循环标量）：UB 溢出，编不过（`10.11`）。

那一轮把均值从 0.891 推到 0.915~0.929（中位 0.918），同进程 A/B 归因 lane 本身
值 +0.5~1 个点（其余是运行间抖动）。后来的 pad-free、小/中档页 lane 又把它推到
0.94~0.97。int8 大档的分组路径仍被"4 字节乘积 + k_scale gather"挡住（`14` §6）。

## 3. 为什么 score 单独提速不可行

> 下面是**旧逐页 score kernel** 的对照（分组路径的 profile 见 §10.2：AIV vec 已到
> 50%、瓶颈变成 MTE1 的 K 字节）。这张表说明的是"为什么单看逐页 score 无法再提速"。

`11` 的 msprof 对照（rows=512，bf16）：

| | 我们 | CANN |
| --- | ---: | ---: |
| AIC mac | 19% | 15.5% |
| scalar | 90% | 92.8% |
| AIV vec | 7% | 36.7% |

两边 score 都是 **scalar 主导、量级接近**（CANN 快出来的部分正是"选择不在 score
的关键路径上"）。原因：每个物理页 192 列、每页都要算一次页表地址 + mask + 循环
控制，这些标量操作和页数成正比；`d026419` 的双页 lane、`03` 的 unroll/grid 已经
把这部分压过一轮，剩下 1~3%。TensorView 想省的正是这些标量（§4），但固定开销
更大。

## 4. TensorView：能编的没收益，有收益的编不过

想法：一次 gather 多个物理页喂给 dot，减少页表标量访问和 page 循环。
官方用例（`paged_kv_block_gather`）证明 gather 本身可用。

三种形态的代码（原型在 `docs/qsa_tutorials/assets/` 与 `tools/dbg_qsa_decode_tensorview_probe.py`）：

```python
# 形态 A：两页一次 dot，N = 384（非 2 的幂）
keys = gather_pages(K, pages=[p, p + 1]).reshape([2, 192, 128]).reshape([384, 128])
prod = tl.dot(q, tl.trans(keys))        # N=384 -> ConvertLinalgIRToBinary 失败

# 形态 B：两页各取 64 列，N = 128（能编，maxdiff 7.6e-6）
# 形态 C：扁平 gather [512, 128]，N = 512
prod = tl.dot(q, tl.trans(keys))        # 'expected cbuf, but provided ub'
```

| 形态 | 结果 |
| --- | --- |
| 3D view `tile=[2,192,128]`，dot N=384 | ❌ N 非 2 的幂，`ConvertLinalgIRToBinary` 失败 |
| 3D view `tile=[2,64,128]`，N=128 | ✅ 编译，`maxdiff=7.6e-06` |
| 2D 扁平 view `tile=[512,128]`，N=512 | ❌ `expected 'cbuf', but provided ub'`（gather 落 UB，dot 要 CBUF） |

量级判断：32 KB 的 gather+dot 是 **6.5 µs**，同数据连续 load+dot 是 **1.9 µs**，
即每次 gather 约 **4.6 µs 固定开销**；现状逐页 affine load 折合 **~35 ns/页**。
bf16 一页 48 KB、UB 只放得下 2~3 页，一次 gather 覆盖不了足够多的页来摊薄。
**结论**：即使编译器修好 cbuf，decode 这种"页多、页小"的形态也不划算。

## 5. 手写流水：编得过，但只藏得住 7% 的尾巴

想做的形态（两页 K 乒乓 + 一条 cube→vector 事件，完整版见 `10.3.1`）：

```python
kb0 = tle.dsa.alloc([BLOCK_N, 128], K.dtype.element_ty, tle.dsa.ascend.L1)
kb1 = tle.dsa.alloc([BLOCK_N, 128], K.dtype.element_ty, tle.dsa.ascend.L1)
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
```

实测：

1. 任何 `sync_block_set/wait` 在 CANN 9.2.1 上都要 `PATCH_V4=1` 才能编过
   （`12`）；否则 `bishengir-opt` 解析失败。
2. 编过之后：把 relu/sum/store 包进 vector scope，64 页微基准 **15.7→11.3 µs**；
   但落到真实 decode kernel 上是 **中性/略降**（14 shape 均值 0.567→0.555）。
3. 原因：score 每页的向量尾巴占比只有 ~7%（msprof），把它藏到 cube 后面省不出时间；
   CANN 是把**整个选择阶段**放在 AIV 上并行，而不是藏一个 epilogue。
   另外 `sync_block_*` 的同步粒度是"整块"，我们一个 program 处理一行、粒度更细，
   收益被同步开销吃掉。

## 6. host 双流：实测反向（910B4 / CANN 9.2.1 上没有 kernel 并发收益）

最后一个没试过、且不改 kernel 的想法：rows 切两半，在 stream A 跑
`score(半 1)`，同时 stream B 跑 `topk(半 0)`。完整探针
`/tmp/opencode/qsa_decode_dual_stream.py`（逻辑如下）：

```python
s0, s1 = torch.npu.Stream(), torch.npu.Stream()
ev = torch.npu.Event()
with torch.npu.stream(s0):
    logits0 = score_only(chunk0)      # 只跑打分，select 被 capture 掉
ev.record(s0)
with torch.npu.stream(s1):
    s1.wait_event(ev)
    topk_only(logits0)                # 与下面的 score(chunk1) 并行
with torch.npu.stream(s0):
    score_only(chunk1)
...
cur.wait_stream(s0); cur.wait_stream(s1)
```

rows=512、columns=16896、bf16，两次独立运行（`timeit` 用 NPU event 计时）：

| 测量 | 第 1 次 | 第 2 次 |
| --- | ---: | ---: |
| 两个 topk，同一流 | 872 µs | 855 µs |
| 两个 topk，两条流 | **4137 µs（0.21×）** | **2860 µs（0.30×）** |
| 切半顺序执行 | 1898 µs | 1920 µs |
| 切半流水（score‖topk） | 2177 µs（0.87×） | 2102 µs（0.91×） |
| 流水结果是否正确 | ✅ 与单次调用逐位相同 | ✅ |

对照组（排除"是 Triton 的问题"）：2048² bf16 matmul 走 aclnn——

| | 时间 |
| --- | ---: |
| 1 个 matmul | 0.111 ms |
| 2 个 matmul 顺序 | 0.191 ms |
| 2 个 matmul 双流 | **1.016 ms（5.3× 顺序）** |

即：在这个环境里**跨流 kernel 不仅不重叠，还会因为流切换/同步显著变慢**。
CANN 的"并行"是**单个 MIX kernel 内 AIC 与 AIV 的并行**，不是多流并发。
（vLLM 的 graph capture 对多流也敏感，这条即使有收益也不适合直接进算子。）

**结论**：host 双流不可行；要重叠只能在同一个 kernel 里让 AIC 与 AIV 分工，
也就是 `10.1` 那条被编译器 bug 挡住的路。

## 7. 还剩下的真实杠杆

| 杠杆 | 预计收益 | 风险 | 备注 |
| --- | ---: | --- | --- |
| 选择融合（sort+merge 一个 kernel，`a981b5d` 原型） | topk 512 行 1.06× → 整体 +2~3% | 高 | 只在 4 段可用；decode 的 5 段在 kernel 内两次归并直接 `vector core exception`（`10.2`） |
| **选择融合进 score kernel（PR #1114 分组结构，2048 宽组）** | **生产 bf16 −18~−23%**（大档），均值 **0.716 → 0.777** | 中 | ✅ 已接进 dispatch（`14`）：手写 `sync_block` + 每组独立 workspace slot，只在本次编译窗口打 bytecode v4 补丁，失败自动回退 |
| 4096 宽组（≤8 路） | — | — | ❌ UB 228 KiB > 192 KiB（`14` §4） |
| TLE L1 copy（GM→L1 直供 dot） | score −2% | 低 | 可编可用，但只值 2%（`10.12`） |
| score 微调（page lanes / unroll / grid） | 1~3% | 低 | 大档已扫完；2026-12-07 又拿到 rows=1 的 lane cap（−13~−16%）和 bf16 中档 3 条 lane（−4.5~−5.1%，`02`） |
| 两页一次 dot（N=512，摊薄页循环标量） | 理论 −20~30% score | — | UB 溢出编不过（`10.11`） |
| host（launcher 缓存 / NPU graph） | 小 batch 5~10% | 低 | rows≤64 有效，大 batch 无感 |
| **单 kernel 内 AIC/AIV 分工（选择与 score 重叠）** | **+25~30%** | 极高 | 唯一能到 0.95 的路；Triton 表达不了，需 AscendC/custom op |

## 8. 结论与建议

1. **bf16 均值 1.027，128+ 行 0.94~1.24**：分组路径把 topk 藏进 score 的组边界，
   BLOCK_N=192 又把每页 33% 的 padding 去掉（`01` §7），所以大档已经基本达标
   （512/2712 0.990、512/512 1.078、128/512 1.242）。真正弱的是 rows=32~64
   （0.85~0.91）和小 batch 的固定开销。
2. **merge 仍占 bf16 大档的 8~12%**：BLOCK_N=192 让 grouped kernel 更快
   （512 行 982 µs），merge 的 ~95~132 µs 占比反而变大。融合 merge 试过两次，
   整轮 sweep 会间歇 aicore VEC fault，已移除（`10.12.5`）；要再动只能进 AscendC
   或找到 sort+merge 共享 scratch 的正确表达。
3. **int8 均值 0.976 是"小档红利"**：大档仍 0.72~0.77。分组路径对 int8 +7%
   （乘积 4 字节 + `k_scale` gather），要转正需要 2 字节中间表示（fixpipe/AscendC，
   `10.6`）；BLOCK_N=192 对 int8 只值 0.3~3.6%（K 只有 1 字节）。
4. **小档（rows≤8）已经由 launch/host 主导**：pad-free、组 lane、BLOCK_N=192
   各拿 3~17%。继续抠的性价比高，但上限只有几个点，且会被跑间漂移淹没——
   必须用同进程 A/B（README §6）。
5. 下一步（按性价比）：
   ① **int8 分组路径的 2 字节中间表示**（AscendC + fixpipe VDEQF16）——唯一能
      把 int8 大档从 0.72 拉到 0.9 的结构性路径；
   ② bf16 小批（32~64 行）的调度/merge；或 AscendC 把 merge 并进 score；
   ③ 小档的 host：NPU graph / launcher 缓存（需要 vLLM 侧配合）。

## 9. scalar 到底花在哪（int8，rows=512，`msprof op`）

之前 `11` 里写"scalar 90%"，容易被读成"标量指令太多"。这次把
`PipeUtilization` 拆开看，结论相反：

| 指标 | 值（每 block，857 µs） |
| --- | ---: |
| AIC scalar 占用 | 645 µs（75%） |
| └ scalar **指令执行**（single+dual） | **39 µs（4.6%）** |
| └ scalar **等 cube**（`cube_stall`） | **431 µs（50%）** |
| MTE1（L1→L0） | 366 µs（41%） |
| MTE2（GM→L1） | 422 µs（48%） |
| fixpipe | 289 µs（33%） |
| cube（mac） | 112 µs（13%） |
| L2 读命中率 | **93%** |

也就是说：**标量算术只占 ~5%，75% 里的绝大部分是"等 cube"**——每页
`MTE2 载入 → MTE1 搬 L0 → dot → fixpipe → vector` 这条链的延迟。砍标量指令的
天花板就是那 5%；真正的空间在"每页固定开销"和"页与页之间不重叠"。

### 9.1 可以删的重复计算（已落地）

`live` 原来是 5 个谓词：

```python
live = ((cols < columns) & (cols < visible) & (offs_p < PAGE_SIZE)
        & (physical_page >= 0) & (physical_page < num_pages))
```

- `cols < columns` 被 `cols < visible` 蕴含 → 每行先算 `vis = min(visible, columns)`；
- 两个范围检查等价于 `clamped_page == physical_page`（clamp 在范围内是恒等）。

```python
vis = tl.minimum(visible, columns)          # 每行一次
...
clamped_page = tl.minimum(tl.maximum(physical_page, 0), num_pages - 1)
live = (cols < vis) & (offs_p < PAGE_SIZE) & (clamped_page == physical_page)
```

5 谓词 → 3 谓词，`num_tiles` 也用 `vis`。同进程交替 A/B（min-of-2）：

| dtype | rows=512 | 256 | 128 |
| --- | ---: | ---: | ---: |
| int8 | −0.53% | −0.76% | −1.29% |
| bf16 | −0.17% | −0.39% | −0.63% |

收益小但免费，且顺手修掉了 `visible > columns` 时多算页的问题。

### 9.2 试过但不该删 / 删不动的

| 冗余 | 结论 |
| --- | --- |
| 每页读 256 行（页只有 192） | masked 版（192 行）慢 **11%**；把页宽换成 128（零浪费）反而慢 **26%**——每页固定开销远大于字节，少页数比少字节重要 |
| 每页的 `if clamped_page <= num_pages - PAGE_SPAN` 分支 | 强制 branch-free 实测慢 **5%**，它不是流水的瓶颈 |
| clamp / int64 cast / 页表标量 load | 合计 4~6 条/页；按 39 µs/857 µs 的比例，全删也只有 ~1% |
| 两页一次 dot（N=512） | UB 溢出编不过（`10.11`） |
| 中间结果 `[4,256]` 走 GM（L0C→GM→UB） | 是 mix 核分工的固有开销（每 block 6.9 MB 写 + 7.6 MB 读），Triton 层关不掉 |

### 9.3 结论

decode 的 scalar **不是可压缩的大头**：它只是在等每页的访存/dot 链。
要再快只有两条路——**更少的页**（更大 tile，被 192 KB UB 挡住）或
**下一页的加载与当前页的 dot 重叠**（`10.3` 的 TLE 流水，被编译器挡住）。

## 10. 当前生产路径的 profile（grouped bf16 / 旧 int8）

### 10.1 阶段账本（bf16，`do_bench_npu`，columns=16896）

下面是 2026-12-05 的 grouped 首版账本（§1 是 2026-12-07 的更新版；两版的差异在
merge 融合与去 pad，量级不变）：

| rows | full | grouped kernel（score+sort） | merge | 旧路径 score | 旧路径 topk |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1331~1395 µs | 1197~1247 µs | 95~110 µs | 1137 µs | 478 µs |
| 128 | 408~417 µs | 348~361 µs | 34~56 µs | 314 µs | 140 µs |
| 64 | 268 µs | 224 µs | 44 µs | 171 µs | 85 µs |
| 8 | 55 µs | —（走旧路径） | — | 34 µs | 20 µs |

- grouped 相对旧路径：512 行 **−14%**、128 行 −10%；64 行基本持平（阈值 56 附近）；
- 组内排序只在 page loop 上多花 ~5~8%（grouped kernel 1247 vs 旧 score 1137），
  其余收益来自"topk 不再单独占 478 µs"；
- **merge 现在占 7~10%**（512 行 ~100 µs，128 行 ~35 µs）。

### 10.2 grouped kernel 的 msprof（rows=512，bf16）

| 指标 | 值 |
| --- | ---: |
| AIC cube（mac） | 19% |
| AIC MTE1（L1→L0） | 60% |
| AIC MTE2（GM→L1） | 71% |
| AIC fixpipe | 40% |
| AIV vec | **50%** |
| `aic_cube_wait_ratio` | **0.92** |
| `aic_mte1_wait_ratio` | **0.92** |
| L2 读命中 | 88.6% |
| GM→L1 带宽占用 | 34% |
| K 实际搬运量 | 110 MB/block × 20 ≈ 2.2 GB / 1.1 ms ≈ **2.0 TB/s** |

> 这张 profile 是 **BLOCK_N=256** 时测的；2026-12-07 改成 192 后 K tile 从
> 64 KiB 降到 48 KiB，MTE1 字节少 25%，cube_wait 和这部分 roofline 都要重测
> （最新 full-op A/B 见 §11，512 行 1326→1125 µs）。

结论：**cube 92% 的时间在等 L1→L0 的 K tile 搬运（MTE1），整核已经贴在这条
2 TB/s 的 roofline 上**。这也解释了为什么换页宽/组宽都动不了它：
MTE1 的字节数 = 256 列 × 128 维 × 2 B × 页数，而 256 列里只有 192 列是有效数据
（BLOCK_N 必须是 2 的幂），那 33% 的 padding 是 Triton 表达不了的浪费
（masked 载入实测反而 +10%，见下）。AIV 只忙 50%，排序还有余量。

### 10.3 旋钮扫描（grouped kernel，full op，rows=512 / 128）

| 配置 | 512 | 128 |
| --- | ---: | ---: |
| base（unroll 4 / num_stages 1） | 1330.7 | 392.8 |
| num_stages 2 / 3 | 1336.6 / 1331.3 | 397.7 / 392.8 |
| multibuffer=True | 1335.1 | 397.2 |
| unroll 8 / 2 | 1330.8 / 1330.2 | 392.7 / 393.0 |
| 强制 masked 载入 | **1472.4（+10.6%）** | **428.3（+9.0%）** |

即：编译期旋钮全部在噪声内（因为瓶颈是带宽不是流水），而"省字节"的 masked
形式反而更慢（DMA 的 mask 处理开销大于省下的 25% 字节）。

后端编译选项也扫了一遍（grouped kernel，同样 ±0.5%）：

| 选项 | 512 | 128 |
| --- | ---: | ---: |
| base | 1316.1 | 387.4 |
| `enable_ubuf_saving=True` | 1320.1 | 388.4 |
| `enable_auto_bind_sub_block=False` | 1318.9 | 387.7 |
| 两者组合 | 1320.6 | 390.2 |
| `enable_legacy_insert_load_store_for_mix_cv=True` | 1316.7 | 386.9 |
| `limit_auto_multi_buffer_only_for_local_buffer=True` | 1320.2 | 392.6 |
| `enable_cce_vf_auto_sync=True` | 1316.1 | 387.3 |

也就是说 `lightning_indexer` 用的那套 `_COMPILER_OPTIONS` 对我们没有帮助——
瓶颈确实是 MTE1 的字节，不是调度/同步策略。

### 10.4 merge 的 grid（两段式归并，512/128 行）

> §10.4 之后按时间顺序记录了几笔生产优化（merge 融合、int8 profile、去 pad、
> 小/中档 lane）；编号保留历史引用，不再严格按"merge 子节"展开。

| grid | 512 行 pairs+final | 128 行 pairs+final |
| --- | ---: | ---: |
| = rows（原） | 110.5 µs | 35.9 µs |
| 100 | 99.9 | **35.3** |
| **200** | **94.4（−15%）** | 38.9 |
| 400 | 102.7 | 57.5 |

已落地：`rows >= 256` 用 200，小 batch 保持一 CTA/行（`merge_grid`）。
512 行整算子 −1~−5%，bf16 14-shape 均值 0.785 → **0.793**。

### 10.4.1 merge 两级合一（已落地）

两段式归并的第三个 kernel launch 被去掉：`_qsa_grouped_merge_kernel` 在同一个
grid-stride 循环里先做 0-3 / 4-7 的 4 路，再做 SA1+SA2+第 9 组的 3 路并 unpack，
不再经过 `got` 这块 GM 暂存。同进程 A/B（bit-identical 选择）：

| rows | 两 kernel | 融合 | 差 |
| ---: | ---: | ---: | ---: |
| 512 | 1335.5 µs | 1330.2 | −0.4% |
| 320 | 843.3 | 836.0 | −0.9% |
| 256 | 726.6 | 717.8 | −1.2% |
| 128 | 401.3 | 392.8 | −2.1% |
| 64 | 261.6 | 251.1 | **−4.0%** |

小 batch 收益更大（launch 占比高）。14-shape 均值 0.793 → **0.803**。
`_GROUPED_FUSED_MERGE=False` 可回退到两 kernel 形态（保留作 A/B/保险）。

### 10.4.2 int8 score 的 profile（rows=512，旧路径）

| 指标 | 值 |
| --- | ---: |
| kernel 时间 | ~800 µs（bench 925 µs） |
| cube（mac） | 11.4% |
| MTE1 | 37% |
| MTE2 | 44% |
| fixpipe | 30% |
| scalar | 66%（cube_stall 398 µs） |
| GM→L1 | 51 MB/block × 20 ≈ 1.0 GB ≈ **1.3 TB/s** |

和 bf16 不同：int8 的 K 只有 1 字节，**MTE1/MTE2 都还有空余（37%/44%）**，
不是带宽 roofline，而是"页内 dot→fixpipe→vector 尾巴"的依赖延迟（scalar 66%、
其中等 cube 50%）。所以 int8 的分数卡在 0.92 附近，旋钮（unroll/stages/lanes）
早已扫过；要再快只能让选择与打分并行（分组 + 手写同步，但 4 字节乘积 +
k_scale gather 让它 +7%）。

### 10.4.3 pad-free segsort（已落地）

旧路径的 top-k 是 **pad + sort + merge**（3 个 kernel）；pad 只是把最后两行复制到
一块 scratch，避免 sort 的段窗口越过行尾。现在 logits 多分配 **一个 segment 的
slack**（`_get_logits(..., slack=seg_len)`），sort kernel 传 `pad_rows=0`，最后两行
直接读 logits 尾部——pad kernel 和它的 ~2 µs 拷贝一起消失：

| rows | 旧（pad+sort+merge） | 新（sort+merge） | 差 |
| ---: | ---: | ---: | ---: |
| 512 | 450.5 µs | 448.3 | −0.5% |
| 128 | 129.6 | 127.0 | −2.0% |
| 8 | 19.9 | 17.7 | **−10.9%** |

（同进程 topk-only，int8/bf16 一致；选择逐行 bit-identical。）

小 batch 收益最大，因为省的是固定 launch 开销。整算子：**int8 14-shape 均值
0.918 → 0.938**（每一档都 −0.7~−3.9%），bf16 的 1/8/32/32 行 −3~−4.5%
（≥56 行走 grouped，不受影响）。

> 落地时踩过一次坑：清理死代码时把 `_SORT_PAD_DUMMY = {}` 一起删了，
> `_get_sort_pad_dummy` 抛 NameError 被 `_select_topk` 的 except 吞掉、静默回退到
> persistent——测试仍然全绿（persistent 也正确），但性能数字其实是 persistent 的。
> 现在已补回，并在 A/B 里加了"选择逐行相同"的校验。

### 10.4.4 小 batch 的页 lane 上限（rows < cores，已落地）

原先 `rows < cores` 时 `grid1 = cores // rows`：rows=1 会开 **20 个 CTA，每个只分到
~4 页**，per-program 固定开销（q 载入、页表基址、循环建立）占了大头。改成
`grid1 = min(8, cores // rows)`：

| rows | 旧（cores//rows） | 新（cap 8） | 差（同进程） |
| ---: | ---: | ---: | ---: |
| 1 (bf16) | 28.1 µs | 24.3 | **−13.4%** |
| 1 (int8) | 28.0 | 23.5 | **−16.0%** |
| 2 (bf16/int8) | 31.9 / 34.1 | 30.3 / 31.7 | −4.8% / −7.1% |
| 4 / 8 | — | — | −0.4%~+0.4%（噪声） |

benchmark 里 rows=1 的 int8 从 29.1 → 24.2 µs（speedup 1.548 → 1.789），int8 均值
0.938 → **0.951**；bf16 均值在 0.807~0.812 之间波动（rows≥4 的形状与本次改动无关，
跑间漂移就有 ±5~10%），以同进程 A/B 为准。

### 10.4.5 中档（cores ≤ rows < 56）多一条页 lane（已落地）

中档 batch 在 `rows >= cores` 时用 `grid1 = lanes`，原来 bf16 固定 2 条。实测
**3 条**更均衡（每 CTA 更短、尾块更小），int8 相反（3 条 +3~4%）：

| rows | bf16 L2 | bf16 L3 | 差 | int8 L2 | int8 L3 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 94.4 | 94.5 | 0% | — | — |
| 24 | 117.0 | 115.6 | −1.2% | — | — |
| 32 | 143.0 | 136.6 | **−4.5%** | 124.7 | 128.2 |
| 40 | 182.5 | 173.0 | **−5.2%** | — | — |
| 48 | 205.4 | 202.0 | −1.7% | — | — |
| 53 | 220.9 | 209.7 | **−5.1%** | 189.8 | 197.2 |

规则：`not is_int8 and cores <= rows < _GROUPED_MIN_ROWS` 时 `lanes = 3`。
benchmark 里覆盖 rows=32/53 两个形状（A/B −4.5%/−5.1%）。

> 2026-12-07 之后，bf16 rows≥8 都走分组路径，这条 mid-lane 规则只在**分组不可用**
> （几何不支持、手动同步失败回退 auto-sync）时才会生效；保留它是为了回退路径的
> 性能。int8 仍按自己的规则（rows≥256 一条 lane）。

### 10.5 现在还剩什么

1. **merge ~7~10%**：grid 调到 −15%、两级已合成一个 kernel（再省 0.4~4%），
   剩下的 proposal 流量（读 8×4KB/行 + 3×4KB/行）约 20 MB，接近下限；
2. **launch gap**：grouped + fused merge = **2 个 kernel**（两段式 merge 已合成一个，
   `10.4.1`），再合只能把全行归并并进 grouped kernel，当前跨 CTA 的形态做不到；
3. **K 的 33% padding**：受 BLOCK_N 必须是 2 的幂限制，Triton 层无解；
4. **int8**：仍走旧路径（score 925 + topk 450 µs），分组版实测 +7%（4 字节乘积 +
   `k_scale` gather），需要 2 字节中间表示才能转正。

## 11. 路由 map 与最终数字（2026-12-07，`ba56ca0`）

### 11.1 哪个形状走哪条路

三条件互相排斥，按顺序判定（`qsa_select_paged_decode.py` 的 `_grouped_geometry` →
`_select_topk`）：

| # | 路径 | 触发条件 | launch | 关键常量 |
| ---: | --- | --- | ---: | --- |
| 1 | **grouped score+select** | `not is_int8`、cache contiguous、一页一 tile、`block_topk==512`、`rows >= 8`（手写同步 + 2 组 lane）/ `>=256`（auto-sync 回退）、组数 8~9 | 2（score+select，fused merge） | `_GROUPED_SEG=2048`、`GP=10`（1920 列/组）、`_GROUPED_GSPLIT=2`、`_GROUPED_SYNC_MIN_ROWS=8` |
| 2 | **shared seg-sort（无 pad）** | `k==512`、`columns<=32768`、`segs<=7`、props≤96 MB | 3（score + sort + merge） | `SEGSORT_SEG=2048`、`_QSA_SEGSORT_BYTES=96 MB` |
| 3 | **persistent_topk** | 上面两条都不满足，或 seg-sort 运行抛异常（该列宽被记入 `_TLE_TOPK_BAD_VOCAB`） | 4（score + trivial + 两级 merge） | k∈{512,1024,2048}、半段路线 grid=40 |

细节：

- **grouped 的组数限制是 8~9**：`group_cols = 10×192 = 1920`，`groups =
  ceil(columns/1920)`，只有 8 或 9 才启用。生产形状 16896 = 9 组（最后一组 8 页）；
  换成 512 页的池（columns 不变）仍是 9 组，只是 `visible` 更小。
- **`rows>=8` 是手写同步的交叉点**：自动 sync 下 sort 还在关键路径上，要到 256 行
  才划算；手写同步把组内排序藏到下一组 dot 后面，再加 2 条组 lane，8 行就转正
  （`14` §5.5）。rows=1~7 仍走旧路径。
- **rows≤48 的组 lane 数按波次选**：`_grouped_gsplit` 在
  `rows*3/(cores*ceil(...))` 更好时用 3 条（rows=12/32），否则 2 条（53/64
  仍固定 2，3 条会让每组只剩 3 个组、流水太短）。
- **int8 永远走 2**：`_grouped_geometry` 对 `is_int8` 直接返回 None。分组版实测
  +7%（4 字节 int32 乘积 + 每列 `k_scale` gather），见 `14` §6。
- **8 段 / k=2048 走 3**：`segs<=7` 是共享 merge 的精确上限（`12.3`），8 段
  （columns≈32768）由 guard 排除；k=2048 不是 512，同样落到 3/4 的回退。
- 用 `FLAGGEMS_ASCEND_QSA_TOPK=persistent` 可强制走 3；用
  `FLAGGEMS_ASCEND_QSA_GROUPED_SYNC=0` 可关掉手写同步（回退 auto-sync grouped）。

### 11.2 逐形状数字（同一次运行，kernel 模式）

`/tmp/opencode/bench_bf16_bn192.json` + `bench_int8_bn192b.json`；
bf16 均值 **1.031**、int8 **1.003**。`ours` 是 kernel 时长，`spd = CANN / ours`：

| rows | 池 | bf16 ours | bf16 spd | int8 ours | int8 spd |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2712 | 24.9 µs | **1.493** | 21.6 µs | **2.029** |
| 8 | 2712 | 39.3 | **1.111** | 45.1 | **1.777** |
| 32 | 2712 | 103.3 | 0.840 | 119.0 | 1.018 |
| 53 | 2712 | 157.1 | 0.899 | 167.6 | 0.952 |
| 56 | 2712 | 161.8 | 0.918 | 184.3 | 0.882 |
| 64 | 2712 | 175.7 | 0.926 | 200.9 | 0.887 |
| 128 | 2712 | 309.6 | **1.010** | 350.7 | 0.835 |
| 256 | 2712 | 572.5 | **1.026** | 674.9 | 0.786 |
| 320 | 2712 | 710.4 | **1.021** | 797.5 | 0.774 |
| 512 | 2712 | 1092.7 | **1.015** | 1265.7 | 0.749 |
| 32 | 512 | 103.0 | 0.898 | 123.2 | 0.966 |
| 128 | 512 | 269.3 | **1.055** | 355.5 | 0.821 |
| 256 | 512 | 478.3 | **1.111** | 651.9 | 0.803 |
| 512 | 512 | 912.0 | **1.111** | 1266.0 | 0.760 |

> **这是"一个样本"，不是"真值"**：同一 commit 的前一次运行是 bf16 0.866 /
> int8 0.959，个别形状差 5%+（int8 没有改代码，均值也变了 0.5 个点，就是漂移）。
> 比较两个版本请用同进程交替 A/B（README §6）；本轮的分 lane A/B 见 `14` §5.5。
>
> 2026-12-07 BLOCK_N=192 + 重扫（int8 unroll 16、48~79 行用 3 条组 lane）之后：
> **bf16 1.031、int8 1.003，28 个 (shape, dtype) 合计 1.017**
> （几何 0.986，中位 0.939，延迟加权 0.909）。融合 merge 那次 0.901 只在隔离
> A/B 成立，整轮 sweep 会间歇 VEC fault，已移除（`10.12.5`）。
>
> 最终依赖改为 **PR 原版 persistent（grid=40，不做我们的 patch）** 后的一次运行：
> **bf16 1.017、int8 0.994，合计 1.006**（几何 0.978，中位 0.927，加权 0.910）。
> 热路径不调用 persistent，差异在漂移内；上表（1.031 那次）仍可用于看形状级差距。

弱项集中在这几档（也是下一轮的目标）：

| 档位 | 现状 | 主要原因 |
| --- | ---: | --- |
| bf16 rows=32/53/56 | 0.84~0.92 | 已进 grouped，但组内 page loop 只有 10 页，流水暖机占比高 |
| bf16 rows=64 | 0.926 | 已接近；merge 还占 ~15% |
| int8 rows≥128 | 0.75~0.84 | topk 仍串在 score 后（451 µs），分组对 int8 +7% |
| bf16 rows=128+ | 1.01~1.11 | 已超过 CANN |

### 11.3 复现

```shell
# 逐形状（本节的数字）
ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=src pytest -q \
    benchmark/test_qsa_select_paged_decode.py --mode=kernel \
    --record json --output /tmp/opencode/bench.json

# 单形状的 score/topk 拆分
ASCEND_RT_VISIBLE_DEVICES=0 python docs/qsa_tutorials/assets/qsa_decode_profile.py \
    --rows 512 --timing --device-timing

# 功能回归（decode 142 passed / 13 skipped）
ASCEND_RT_VISIBLE_DEVICES=0 pytest -q tests/test_qsa_select_paged_decode.py
```
