# 13. Decode 到 0.95 SpeedUp 的差距：怎么拆、还差什么

> 目标：decode 的 kernel 均值 SpeedUp（vs CANN，14 shape）≥ **0.95**。
> 现状（2026-12-05，`14d4579` 之后）：bf16 **0.724**、int8 **0.891**。
> 差距：bf16 需 **+31%**、int8 需 **+6.6%**。
> 相关：`10.3`/`10.3.1`（手写流水）、`10.4`/`10.4.1`（TensorView）、
> `10.10`（host 双流）、`11`（CANN 对照）。

## 0. 一句话

decode 的时间账本是 **score 约 2/3、topk 约 1/3**。要 0.95，在 rows=512 这一档
需要拿回 ~0.38 ms，而这几乎正好等于**把整个 topk 藏到 score 后面**。厂商的
AscendC 实现就是这么做的（`MIX_AIC_1_2`：AIC 跑 score、AIV 跑选择，跨核 flag）。
我们在 Triton 里把三条可能的"藏法"都试过并量化了：

| 做法 | 结果 | 章节 |
| --- | --- | --- |
| TensorView（gather 多页一次 dot） | 每次 gather 固定 4.6 µs，摊不薄；两种形状直接编不过 | §4 / `10.4` |
| 手写 TLE 流水（`sync_block_*` + vector scope） | 微基准 15.7→11.3 µs，真实 kernel 0.567→0.555（中性/略降） | §5 / `10.3` |
| host 双流（score 与 topk 分两条流） | **反向**：两个 topk 双流 855→2860 µs（0.30×） | §6 / `10.10` |

结论：**Triton 层的三个方向都不成立**，bf16 的 0.95 需要 custom op（AscendC）
或框架级的多核流水；int8 走"选择融合 + score 微调"实测到 **0.915~0.929**（中位
0.918），但融合在 5 段宽度上编不过，最后 2~4 个点仍然卡在同一条路上。

## 1. 阶段账本（device，columns=16896，`do_bench_npu`）

| dtype | rows | full | score | topk | score 占比 | topk 占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bf16 | 512 | 1.586 ms | 1.117 ms | 0.450 ms | 70% | 28% |
| bf16 | 256 | 0.839 ms | 0.587 ms | 0.237 ms | 70% | 28% |
| bf16 | 128 | 0.440 ms | 0.302 ms | 0.129 ms | 69% | 29% |
| int8 | 512 | 1.381 ms | 0.925 ms | 0.453 ms | 67% | 33% |
| int8 | 256 | 0.714 ms | 0.471 ms | 0.236 ms | 66% | 33% |
| int8 | 128 | 0.376 ms | 0.244 ms | 0.127 ms | 65% | 34% |

（`docs/qsa_tutorials/assets/qsa_decode_profile.py --timing --device-timing`；
wall 时间含 host，rows≤64 时 host ~0.35 ms 反而是大头，见 `09`。）

topk 已经用共享 segsort（rows>64 私有直调，3 launch，`14d4579`）：
从 persistent 的 4 launch、0.57 ms 降到 0.45 ms。再往下的空间只有"融合/重叠"，
不是"再调参数"：`10.7` 的 radix 路线慢 125×，`07` 的硬件排序已接近下限。

## 2. 0.95 需要多少

用 benchmark 里的同批 CANN 基线反推（`speedup = CANN / ours`）：

| dtype | rows | 现状延迟 | 现状 speedup | CANN 基线 | 0.95 要求 | 需省 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bf16 | 512 | 1588 µs | 0.719 | 1142 µs | ≤1202 µs | **386 µs** |
| int8 | 512 | 1390 µs | 0.691 | 964 µs | ≤1014 µs | **376 µs** |

386 µs ≈ topk 的 86%、376 µs ≈ topk 的 83%。也就是说：

- **bf16**：只有"选择与打分完全重叠"能到 0.95（隐藏全部 topk 后 512 行 ≈1.14 ms，
  speedup ≈1.00）；单独优化 score 或 topk 各需要 35%/84%，都不现实
  （CANN 的 score 也只比我们快 5%，排序已经是硬件下限）。
- **int8**：均值只差 6.6%；若小档（rows≤32，host 主导）不动，大档每档要
  +10~11%（512 行需省 ~127 µs）。2026-12-05 按这条路径试了一轮：

  - **score 重扫**：int8 在 rows≥256 改回 1 条页 lane（`_SCORE_PAGE_LANES_INT8`），
    交替 A/B 大档 −0.6~−4.2%；
  - **选择融合**：decode 的 16896 是 5 段，kernel 内两次归并在当前编译器上
    `vector core exception`（`10.2`），只有 4 段原型可用（512 行 1.06×、128 行 0.89×）；
  - **两页一次 dot**（想砍一半页循环标量）：UB 溢出，编不过（`10.11`）。

  实测：kernel 均值 **0.891 → 0.915~0.929（4 次运行，中位 0.918）**；同进程 A/B
  归因，lane 改动本身值 **+0.5~1 个点**（其余是运行间抖动）。离 0.95 仍差 2~4 个点，
  而这几个点正好是"选择重叠"（§3）——**int8 的现实上限约 0.92~0.93，0.95 同样做不到**。

## 3. 为什么 score 单独提速不可行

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
| **选择融合进 score kernel（PR #1114 分组结构，2048 宽组）** | **生产 bf16 −18~−23%**（大档），均值 **0.716 → 0.777** | 中 | ✅ 已接进 dispatch（`10.12`）：手写 `sync_block` + 每组独立 workspace slot，只在本次编译窗口打 bytecode v4 补丁，失败自动回退 |
| 4096 宽组（≤8 路） | — | — | ❌ UB 228 KiB > 192 KiB（`10.12.3`） |
| TLE L1 copy（GM→L1 直供 dot） | score −2% | 低 | 可编可用，但只值 2%（`10.12`） |
| score 微调（page lanes / unroll / grid） | 1~3% | 低 | 已扫完；2026-12-05 只拿到 int8 rows≥256 的 1 条 lane（−0.6~−4.2%） |
| 两页一次 dot（N=512，摊薄页循环标量） | 理论 −20~30% score | — | UB 溢出编不过（`10.11`） |
| host（launcher 缓存 / NPU graph） | 小 batch 5~10% | 低 | rows≤64 有效，大 batch 无感 |
| **单 kernel 内 AIC/AIV 分工（选择与 score 重叠）** | **+25~30%** | 极高 | 唯一能到 0.95 的路；Triton 表达不了，需 AscendC/custom op |

## 8. 结论与建议

1. **bf16 的 0.95 在 Triton 内不可达**：账本上它要求把 0.38 ms 的 topk 整段藏掉，
   而 TensorView、手写流水、host 双流三条路分别被"固定开销"、"7% 尾巴"、
   "平台无并发"否决（数据在上）。继续微调只能拿到 3~5%。
2. **分组融合已经把"选择重叠"打通了**（`10.12`）：2048 宽的组让 cube 只写 relu 后的
   乘积、vector 在组边界求和 + 排序，prototype 在 bf16 上把 score+select 从
   3229 µs 降到 2514 µs（−22%），capture 0.999990。剩下的工作是生产化，不是可行性。
3. **int8 的 0.95 差 6.6%**：已做的一轮（page lane + 融合/两页 dot 的探索）把均值
   从 0.891 推到 **0.915~0.929（4 次运行，中位 0.918）**，同进程 A/B 归因 lane 本身
   值 +0.5~1 点（其余是运行间抖动）。选择融合和两页 dot 都被编译器挡住，所以现实上限
   是 **0.92~0.93**，0.95 同样要等重叠。
4. 下一步（按性价比）：
   ① **把 `10.12` 的分组融合生产化**（workspace + 9 路两段式归并 + int8 路径），
      端到端 A/B 后替换默认路径——这是离 0.95 最近的一步；
   ② 选择融合的负载均衡（修 128 行回退，1~2 天，低风险）；
   ③ int8 score 再扫一轮 tile/unroll（0.5 天）。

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

## 10. 当前生产路径的 profile（2026-12-05，grouped bf16 / 旧 int8）

### 10.1 阶段账本（bf16，`do_bench_npu`，columns=16896）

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

### 10.5 现在还剩什么

1. **merge ~7~10%**：grid 调到 −15%、两级已合成一个 kernel（再省 0.4~4%），
   剩下的 proposal 流量（读 8×4KB/行 + 3×4KB/行）约 20 MB，接近下限；
2. **launch gap**：grouped + 2 个 merge = 3 个 kernel，512 行约 30~40 µs 的空隙，
   合并 merge 两段可省一个 gap；
3. **K 的 33% padding**：受 BLOCK_N 必须是 2 的幂限制，Triton 层无解；
4. **int8**：仍走旧路径（score 925 + topk 450 µs），分组版实测 +7%（4 字节乘积 +
   `k_scale` gather），需要 2 字节中间表示才能转正。
