# 14. 分组 score+select：把 topk 藏进打分（bf16 大档的主力）

> 对应代码：`src/flaggems_vllm/runtime/backend/_ascend/ops/qsa_select_paged_decode.py`
> 的 `_qsa_grouped_score_select_kernel` / `_run_grouped_score_select` /
> `_qsa_grouped_merge_kernel`；几何在 `_grouped_geometry`。
> 相关提交：`fba3bec`（auto-sync 版）、手写同步版（`10.12` 记录）、
> `e1cb7d7`（merge grid）、`6f985d4`（两级合并）。
> 相关文档：`13` §10（profile）、`10.12`（失败路径与迭代过程）、`11`（CANN 对照）。

## 0. 一句话

把"**每页**一次 cube→vector 握手 + 独立 topk"改成"**每组**一次"：cube 把一组
（10 页 = 1920 列）relu 后的乘积写进 GM workspace，vector 在组边界做头归约 +
硬件排序，直接产出 512 个 proposals，最后由一个 merge kernel 收尾。

效果（bf16，rows=512，columns=16896）：**1607 → 1317 µs（−18%）**；512 页小池
**1523 → 1179 µs（−22.6%）**；14 shape 均值 **0.716 → 0.777**。之后的 merge
融合、去 pad 与 lane 优化再把它推到 **1331~1395 µs / 均值 0.81~0.84**（见 §5.3、
`13` §1）。

**2026-12-07 的第二刀（§5.5）：每组一个 CTA 变成"每行两条组 lane"**
（`GSPLIT=2`），并把分组阈值从 56 行降到 8 行。同进程 A/B：rows=32 **−15.4%**、
53 −17.7%、64 −13.1%、128 −5~7%；benchmark bf16 均值 **0.841 → 0.894**。

**同日的第三刀（§5.6）：把 merge 融进 grouped kernel**（rows≥256）。此时
`GSPLIT=1`（一行全在一个 CTA），组循环结束后直接两级归并 + unpack，**不再启动
第二个 kernel**。同进程 A/B：256/2712 −3.1%、320 −7.6%、512/2712 −5.9%、
256/512 −7.8%、512/512 **−9.4%**，选择逐行相同；bf16 均值 **0.894 → 0.901**
（benchmark 有小档漂移，A/B 才是信号）。

## 1. 机会：每页握手 + 独立 topk

旧路径每页的流程是：

```
GM→L1 搬 K → L1→L0 → dot → fixpipe → (L0C→GM→UB) → vector 归约 → 存 logits
                                                  ↑ 每页一次 cube/vector 同步
```

topk 是**另一个阶段**：sort + merge 串在 score 后面，rows=512 时要 478 µs，
占全算子 ~30%。同 kernel 探针证明 cube/vector 能重叠：只做 dot 238 µs、只做向量
541 µs、两者一起 **613 µs**（而不是 779）——**dot 的 70% 能被向量工作盖住**。
问题只剩"怎么把排序放进同一个 kernel"。

`10.1` 记录过：`tl.dot` + TLE 的 **UB buffer** 会 `LLVM ERROR: Unknown PIPE!`
（`12.1` 的最小复现）。转机是 2026-12-05 的二分结论：**只有 UB buffer 不行**；
把中间结果放进 **GM workspace、用普通张量做 sort 的 src**，`tl.dot` + `sort_1d_pack`
+ `sync_block_*` 是可以共存的（需要 bytecode v4，见 §3）。

## 2. 结构：一组 10 页，cube 写、vector 排

```
一行（columns=16896）
├── 组 0：页 0..9   （1920 列）─ cube: 每页 dot→relu→写 [4,2048] 的 GM slot
│                              └ vector: 4 个头求和 → mask → sort → 512 proposals
├── 组 1：页 10..19 …（同上）
├── …
└── 组 8：页 80..87 （8 页）
        proposals[9][512]
              │
              └ merge kernel: 4 路(0-3) + 4 路(4-7) → 两个 SA
                              SA1 + SA2 + 组 8 → 3 路 → unpack → 512 个索引
```

组按**列**切，不要求页对齐：`GP = SEG // PAGE_SIZE = 2048 // 192 = 10` 页，
`group_cols = 1920 ≤ 2048`（排序宽度必须是 2 的幂）。一行 9 组，最后一组只有 8 页；
`slots = groups + 2`（两个 SA 暂存）。

**组 lane（`GSPLIT`）**：一行不再只由一个 CTA 处理，而是把它切成 2 条组 lane——
CTA 0 负责组 0/2/4/6/8，CTA 1 负责组 1/3/5/7。每个 `(row, group)` 的 workspace slot
本来就是独立的，所以两条 lane 互不覆盖；merge 仍然按 row 收齐 9 个 slot。
这样小 batch 的 CTA 数翻倍（rows=32：20×2=40 个），每个 CTA 的组数从 9 降到 4~5，
关键路径更短，实测 rows=32/53/64 各快 15~18%（§5.5）。组 lane 只用于手写同步版：
auto-sync 回退版所有组共用一个 slot，必须 `GSPLIT=1`。

**融合 merge**：rows≥256 时反而用 `GSPLIT=1`（2 条组 lane 在这些行数已经中性），
让一行 9 组全在一个 CTA 里。组循环结束后，同一个 CTA 直接对这 9 个 proposal
做两级归并和 `unpack_sort`，写完最终 512 个索引才结束——**整个 decode 只剩 1 个
kernel launch**。merge 的输入用普通 `tl.load` 张量（不是 TLE 的 UB buffer），
所以不会触发 `dot + dsa.alloc(UB)` 的 `Unknown PIPE`（`12.1`）。

cube 侧的核心（`_qsa_grouped_score_select_kernel`，节选）：

```python
prod = libdevice.relu(
    tl.dot(qt, tl.trans(keys), out_dtype=tl.float32)
)
off = i * PAGE_SIZE + offs
tl.store(
    w_ptr
    + (((row * WS_SLOTS + (g if MANUAL_SYNC else 0)) * PAD_HEADS
        + heads[:, None]) * SEG + off[None, :]),
    prod,
    mask=(offs[None, :] < PAGE_SIZE) & (off[None, :] < SEG),
)
if MANUAL_SYNC:
    # 只发一个事件：第 g 组的乘积已就绪
    al.sync_block_set("cube", "vector", 1 + g, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
    al.sync_block_wait("cube", "vector", 1 + g, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
```

vector 侧（同一 kernel，组边界）：

```python
x = tl.load(w_ptr + (... slot (row, g) ...)).to(tl.float32)
score = tl.sum(x, axis=0)                       # 4 个头求和
score = tl.where(
    (p < GROUP_COLS) & (g * GROUP_COLS + p < vis), score, float("-inf")
)
proposals = tle.dsa.ascend.raw(
    "sort_1d_pack", score * inv_score_divisor,
    tmp, True, TOPK, g * GROUP_COLS, SORT_IMPL, out=obuf,
)
tl.store(props_ptr + (row * SLOTS + g) * 2 * TOPK + oo, proposals)
```

关键点：**每个 `(row, group)` 有独立的 workspace slot**，cube 永远不会覆盖 vector
正在读的 slot，所以跨核只需要"第 g 组已就绪"这一个事件，不需要 vector→cube 的
回写等待。早期"双缓冲 + 4 个事件"版本就是死在回写事件上（组被 `visible` 跳过时
计数对不上，宽 batch 超时）。

组 lane 的实现有一个约束：**`sync_block` 的 event id（`1 + g`）必须是编译期常量**。
所以组循环仍然写成 `for g in tl.static_range(0, GROUPS)`，只用
`if g % GSPLIT == tl.program_id(1)` 决定本 CTA 跑哪些组；不要改成
`tl.range(pid1, GROUPS, GSPLIT)`——那样 `g` 是运行时值，event id 会变成动态的，
第一次实现就是这么错的（selection 捕获只有 0.674，见 §9）。

## 3. 手写同步、v4 补丁与回退

自动 sync 版本能跑，但**组内排序仍留在关键路径**：rows=512 只从 1588 降到
1509 µs（−5%）。真正把它藏起来需要：

1. `disable_auto_inject_block_sync=True`（否则编译器插入的整块同步会把重叠切断）；
2. 手写 `sync_block_set/wait`（上一节的单事件）；
3. `sort_1d_pack + sync_block + tl.dot` 需要 **bytecode v4**（CANN 9.2.1 的
   `bishengir-opt` 读不了 v6，`12.2`）。

补丁只在**这一个 kernel 的编译窗口**内替换编译钩子，编不过就回退到 auto-sync：

```python
saved = _ascend_compiler.linalg_to_bc_by_triton_mlir_opt
_ascend_compiler.linalg_to_bc_by_triton_mlir_opt = _linalg_to_bc_v4  # --emit-bytecode-version=4
try:
    launch()                      # MANUAL_SYNC=True, WS_SLOTS=groups
except Exception as exc:
    _ascend_compiler.linalg_to_bc_by_triton_mlir_opt = saved
    _GROUPED_MANUAL_OK = False    # 本进程后续都走 auto-sync
    warnings.warn("[flaggems_vllm] hand-synced grouped path failed "
                  f"to compile ({type(exc).__name__}); using auto-sync")
    ...  # 用 MANUAL_SYNC=False, WS_SLOTS=1 重新 launch
finally:
    _ascend_compiler.linalg_to_bc_by_triton_mlir_opt = saved
```

- `FLAGGEMS_ASCEND_QSA_GROUPED_SYNC=0` 整体关掉手写同步；
- 回退是**进程级**的（`_GROUPED_MANUAL_OK=False`），避免每个 shape 都重试编译；
- 其它 kernel / 后续编译仍走默认的 v6——补丁不泄漏。

## 4. 几何与资源：为什么组宽是 2048 而不是 4096

| 量 | 值 | 说明 |
| --- | ---: | --- |
| 排序宽度 `SEG` | 2048 | `sort_1d_pack` 的 pow2 宽度 |
| 每组页数 `GP` | 10 | `SEG // 192`，1920 列 |
| 组数 `groups` | 9 | `ceil(16896/1920)`，只接受 8~9 |
| 组 lane `GSPLIT` | 2（rows≥256 时 1） | 手写同步；融合 merge 需要一行全在一个 CTA |
| proposal 槽 `slots` | 11 | 9 组 + 2 个 SA |
| workspace（rows=512） | **~72 MiB** | `512×9×4×2048×2 B` |
| 融合 merge 的 UB | ~24 KiB | 4 路输入 `[4,1024]` + 输出 + unpack |

"组数 ≤8、每组 4096 宽"看起来更省 merge，但会直接撞 UB：

```
ub overflow, requires 1867776 bits while 1572864 bits available   # 228 KiB / 192 KiB
```

账：K tile `[256,128]` bf16 = 64 KiB（双 buffer 128 KiB）+ sort tmp 48~64 KiB +
组内 score `[4,4096]` = 32 KiB + 输出 4 KiB。`impl=1`、bf16 累加、`num_stages=1`、
`multibuffer=False` 都试过，仍要 228 KiB。**192 KiB 装不下"K tile 流水"和"宽排序
工作区"两样**，所以最终是 2048 宽组 + 9 路两段式归并。

merge 的写法（`_qsa_grouped_merge_kernel`，把两级合成一个 kernel）：

```python
l0 = tl.minimum(TOPK, tl.maximum(row_len, 0))
l1 = tl.minimum(TOPK, tl.maximum(row_len - SEG_LEN, 0))
...                                   # 每路按行的真实长度 clamp
got_a = _merge4_exhaust(in_t, base + GROUPS * 2 * TOPK, 4, l0, l1, l2, l3, TOPK)
got_b = _merge4_exhaust(in_t, base + (GROUPS + 1) * 2 * TOPK, 4, l4, l5, l6, l7, TOPK)
_merge4_exhaust(in_t, base, 2 + N_REST, got_a, got_b, l_rest, z, TOPK)
```

- 部分有效的段只贡献真实 proposals（sort 用 `-inf` 补齐），空段（`seg_sort` 提前
  退出、没写流）贡献 0——merge 不能去读它们的 GM；
- **8 组时 `l_rest` 必须是 0**：`got_b` 已经包含第 8 组（way 7），再把它当作
  第三路会重复计入。这个 latent bug 在阈值从 56 降到 8 后才被 8 组形状
  （page-192/80 页、page-16/1024 页）暴露出来，现在有专门的回归测试；
- merge grid：`rows>=256` 用 200；`48..127` 用 32（20 个核两波，1.5~4 行/CTA，
  53/56/64 实测 −2~−4%）；`128..255` 用 100；更小的一 CTA/行；
- `_GROUPED_FUSED_MERGE=False` 可退回两 kernel 形态（A/B / 保险）。

## 5. 数据

### 5.1 原型 → 生产：先别信"慢基线"的 −22%

原型（bf16、full visible、cols=16896）：

| 步骤 | 时间 |
| --- | ---: |
| score only（逐页存 192 个 score，**无 unroll 的慢版本**） | 2659 µs |
| grouped（score + 组内 reduce + sort） | **2361 µs** |
| merge（两次 ≤4 路） | 110 µs |
| 现状：score + segsort | 3229 µs |
| | **−22%** |

生产 score 只要 ~1480 µs，所以原型 −22% 里有一部分是基线偏慢。**真机 A/B 才是结论**。

### 5.2 auto-sync 生产化（2026-12-05）

| rows | 旧路径 | grouped（auto sync） | 差 |
| ---: | ---: | ---: | ---: |
| 512 | 1588 µs | 1509 µs | **−5.0%** |
| 320 | 1000 | 990 | −1.0% |
| 256 | 811 | 791 | −2.5% |
| 128 | 453 | 454 | +0.2% |
| 64 | 262 | 262 | 0% |

auto sync 下 sort（~400 µs）仍串在关键路径上，收益只有"省掉独立 topk 的启动/读写"。
门槛因此定在 256 行。

### 5.3 手写同步（当前默认）

| rows（池） | 旧路径 | grouped（手写同步） | 差 |
| ---: | ---: | ---: | ---: |
| 512 (2712) | 1607 µs | **1317 µs** | **−18.0%** |
| 512 (512) | 1523 | **1179** | **−22.6%** |
| 320 (2712) | 1010 | 879 | −13.0% |
| 256 (512) | 800 | 623 | −22.1% |
| 256 (2712) | 806 | 749 | −7.1% |
| 128 (512) | 416 | 346 | −16.7% |
| 128 (2712) | 449 | 431 | −4.1% |
| 56 (2712) | 220 | 208 | −5.6% |
| 32 / 8 / 1 | — | — | **+1% / +27% / +42%**（门槛 56） |

14-shape bf16 均值 **0.716 → 0.777**。之后两级 merge 合一（`6f985d4`）再拿
−0.4%（512）~−4.0%（64），均值 0.793 → 0.803；2026-12-07 的分组全算子账本是
**1331~1395 µs（rows=512）= grouped 1197~1247 + merge 95~110**。

### 5.4 为什么它能藏住：msprof（rows=512，bf16）

| 指标 | 值 |
| --- | ---: |
| AIC cube（mac） | 19% |
| AIC MTE1（L1→L0） | 60% |
| AIC MTE2（GM→L1） | 71% |
| AIV vec | **50%** |
| `aic_cube_wait_ratio` | **0.92** |
| `aic_mte1_wait_ratio` | 0.92 |
| L2 读命中 | 88.6% |
| K 实际搬运 | 110 MB/block × 20 ≈ 2.2 GB / 1.1 ms ≈ **2.0 TB/s** |

AIV 只忙 50%，说明排序还有余量；而 cube 92% 的时间在等 K 的 L1→L0 搬运，
**整核已经贴在 2 TB/s 的 roofline 上**，这也是为什么换页宽/组宽/编译选项都动不了它。

### 5.5 组 lane：把一行拆给 2 个 CTA（2026-12-07）

`GSPLIT=2` + 阈值 56→8 的同进程交替 A/B（bf16，14 个 benchmark shape，3 轮取最小）：

| rows | 池 | 旧（阈值 56 / GSPLIT=1） | 新（阈值 8 / GSPLIT=2） | 差 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2712 | 26.7 µs | 26.8 | +0.2%（走旧路径） |
| 8 | 2712 | 51.8 | 48.3 | **−6.7%** |
| 32 | 2712 | 139.3 | 117.9 | **−15.4%** |
| 53 | 2712 | 221.0 | 181.9 | **−17.7%** |
| 56 | 2712 | 197.1 | 193.5 | −1.8% |
| 64 | 2712 | 236.6 | 205.6 | **−13.1%** |
| 128 | 2712 | 369.9 | 350.5 | −5.2% |
| 256 | 2712 | 694.8 | 696.3 | +0.2% |
| 320 | 2712 | 891.6 | 854.1 | −4.2% |
| 512 | 2712 | 1311.8 | 1305.4 | −0.5% |
| 32 | 512 | 137.2 | 123.4 | **−10.0%** |
| 128 | 512 | 336.5 | 313.2 | −6.9% |
| 256 | 512 | 599.8 | 583.9 | −2.6% |
| 512 | 512 | 1109.9 | 1097.3 | −1.1% |

benchmark（同一次运行）：bf16 均值 **0.841 → 0.894**；int8 不走分组，均值仍在
0.96 附近（跑间漂移）。弱档 rows=32/53/64 从 0.65/0.66/0.69 提到
0.73/0.79/0.79；rows=56 到 0.83。

为什么是 2：9 组 / 2 = 4~5 组/CTA，既够 cube/vector 在组间重叠，又把 CTA 数翻倍
填满 20 个核。3 条 lane 在 rows=32/36 更快（−7%），但在 53/64 变慢（3 组/CTA
太短），所以默认固定 2（见 §8 的 wave 讨论）。

> 8 组形状（`groups=8`）的 merge 在这次改动前是错的：`l_rest` 把第 8 组当成
> 第三路重复计入。阈值降到 8 后测试立刻抓到（capture 0.674），修复见 §4。

### 5.6 merge 融进 grouped kernel（2026-12-07）

rows≥256 时 `GSPLIT=1`、`FUSE_MERGE=True`：组循环结束后，`_merge_row_props`
在同一个 CTA 里完成

```
4 路（组 0-3）→ SA1
4 路（组 4-7）→ SA2
SA1 + SA2 + 组 8 → 最终 512 → unpack_sort → 写 block_indices
```

merge 的 4 路输入用 `tl.reshape(tl.load(...), [4*2*TOPK])`（普通张量），
而不是 `tle.dsa.alloc(UB)` + `dsa.copy`——后者与 `tl.dot` 同 kernel 会触发
`Unknown PIPE`（`12.1`）。同进程 A/B（3 轮取最小，选择逐行相同）：

| rows | 池 | 单独 merge kernel | 融合进 grouped | 差 |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 2712 | 674.7 µs | 653.8 | −3.1% |
| 320 | 2712 | 833.5 | 770.4 | **−7.6%** |
| 512 | 2712 | 1328.3 | 1250.2 | **−5.9%** |
| 256 | 512 | 572.0 | 527.2 | **−7.8%** |
| 512 | 512 | 1149.0 | 1040.6 | **−9.4%** |

为什么阈值停在 256：更小的行数用 `GSPLIT=1` 会丢掉组 lane 的收益。实测
128 行融合只再快 2.2%、192 行 −6.8%，但 64 行反而 +4.9%、24 行 +23%——
小 batch 的 merge 省不回 gsplit=2 的损失，所以只在 256 以上启用。

benchmark（同一次运行）：bf16 均值 **0.894 → 0.901**；256/512 0.946、
512/512 **0.998**、320 0.909、512/2712 0.895。小档因跑间漂移有 ±4~6% 的波动，
以 A/B 为准。

## 6. int8 为什么不启用

int8 的分组版本实现了、结果也精确（capture 1.000000、512/512 与旧路径一致），
但性能是负的：

| 形态 | rows=512 |
| --- | ---: |
| int8 grouped（auto sync） | **+57%**（2093 vs 1331 µs） |
| int8 grouped（手写同步） | **+7.1%**（256 +6.7%、128 +12%、64 +17%） |

原因：int8 的 K 只有 1 字节，旧路径本身很快（score 925 + topk 451）；分组路径要把
**每个乘积按 4 字节 int32** 落 GM（bf16 只有 2 字节），还要把每组 10 页的
`k_scale` gather 成一条 `[SEG]` 向量。重叠省下的时间正好被这两项吃回去。
要让 int8 也赚，需要 2 字节的中间表示（fixpipe VDEQF16 或 AscendC 自定义 matmul，
`10.6`）。

顺带一个编译器坑：在 `disable_auto_inject_block_sync + sync_block` 的 kernel 里，
`tl.maximum(int32_dot, 0)` / `int32_dot.to(fp32)` 紧挨 store 会被降成 **float 位
模式的裸搬**。把 relu 挪到 vector 侧（store 原始 int32、load 后 `maximum`）才正确。

## 7. 代码对照：旧路径 vs 分组路径

旧路径（每个 shape 都走）：

```python
# 1 个 score kernel：逐页 dot → fixpipe → vector 归约 → 存 logits
_qsa_mqa_paged_score_page_kernel[grid](...)
# 2 个 topk kernel：sort + merge（pad 已去掉）
_select_topk(logits, visible, out, ...)
```

分组路径（bf16、rows≥8、几何合适）：

```python
fuse_merge = manual and rows >= 256          # 一行全在一个 CTA
gsplit = 1 if fuse_merge else 2              # 否则两条组 lane
# rows>=256：dot → 组内 sort → 两级 merge → unpack，全在这一个 kernel 里
_qsa_grouped_score_select_kernel[(min(rows, cores), gsplit)](
    ..., MANUAL_SYNC=True, GSPLIT=gsplit, FUSE_MERGE=fuse_merge, ...
)
if fuse_merge:
    return                                   # 不再启动 merge kernel
# rows 8..255：1 个 merge kernel 收尾 9 路 → 两段 → 512 索引
_qsa_grouped_merge_kernel[(merge_grid,)](...)
```

判定在 host（`_grouped_geometry`）：`not is_int8`、cache contiguous、一页一 tile、
`block_topk==512`、`rows >= 56`（手写同步）、组数 8~9。任何一条不满足就回到旧路径
——分组不是"替换"，而是"多一条可选路"。

## 8. 可泛化的思想

> **融合要按"管道"而不是按"阶段"切；跨核握手按"批"付，不按"元素"付。**

- cube 和 vector 是两个可以并行的管道；只要把**中间结果放到两者都能访问的 GM**，
  就能让 vector 的排序藏在 cube 的下一页 dot 后面；
- 握手的粒度决定收益：每页一次 → 每组一次，事件数从 88 降到 9；
- **workspace 一 slot/(row,group) 换掉回写同步**：只要写者不覆盖读者，跨核就只需要
  单向事件，死锁/计数错位的问题一起消失（代价是内存，rows=512 约 72 MiB）；
- 资源上限决定设计：UB 192 KiB 装不下 4096 宽组 + K 流水，所以选 2048 宽 + 9 路
  两段式；"更少的组"不是免费的；
- **拆并行度先拆"组"再拆"页"**：一行 9 组天然可以切成 2~3 条组 lane，CTA 数翻倍、
  每 CTA 的流水更长；页 lane 会把一个组拆到两个 CTA，反而破坏"组内排序一次"的前提；
- **波次量化**：CTA 数不是越多越好，要看 `tasks / (cores × ceil(tasks/cores))`。
  rows=32 用 2 条 lane 是 64/80=80%，用 3 条是 96/100=96%——这是 3 条在 32 行
  快 7% 的原因；但 53 行时 3 条只有 3 组/CTA，流水太短，反而不如 2 条；
- **能在一个 CTA 里做完的后处理就搬进主 kernel**：merge 只依赖本行的 9 个
  proposal，row 全在一个 CTA 时没必要再起一个 launch；省掉的不只是 launch，
  还有 merge 与其它 CTA 打分的重叠机会；
- **多留一条回退路**：编译器补丁失败、几何不支持、int8 都回旧路径，功能不受影响。

## 9. 边界与坑

- **只支持 8~9 组**：`group_cols=1920`，columns 必须在 `(13440, 17280]`；生产形状
  16896 正好 9 组（8 组覆盖 `(13440, 15360]`）。改页大小/列宽要重新验几何。
- **精度不是逐位**：bf16 存 relu 乘积会在近阈值处翻转，capture 0.999990；
  测试容差 1e-4 内通过。要求逐位一致时用 `FLAGGEMS_ASCEND_QSA_GROUPED_SYNC=0`
  + 旧路径对照。
- **workspace 72 MiB/卡**（rows=512），按 `(device, rows, pad_heads, seg, groups)`
  缓存；rows 变化会新建，长跑要留意内存。
- **阈值 8 / 256**：手写同步 + 2 条组 lane 从 **8 行**就转正（8 行 benchmark
  0.89→0.98）；rows=1~7 仍走旧路径。auto-sync 回退要 256 行（排序仍在关键路径），
  而且回退版必须 `GSPLIT=1`（workspace 共用一个 slot）。
- **8 组时 `l_rest=0`**：fused merge 的 `got_b` 已含第 8 组，不能再当第三路；
  8 组形状（page-192/80 页、page-16/1024 页）现在有回归测试。
- **组 lane 的 event id 必须是常量**：组循环保持 `tl.static_range`，只用
  `if g % GSPLIT == program_id(1)` 选组。改成 `tl.range(pid1, GROUPS, GSPLIT)`
  会把 `1+g` 变成运行时值，selection 捕获掉到 0.674。
- **融合 merge 只在 rows≥256 且手写同步时启用**：更小的行数 gsplit=1 会丢掉
  组 lane 的收益；auto-sync 回退版共用一个 workspace slot，也不能融合。
- **融合 merge 的 `N_REST` 要从 host 传 constexpr**：kernel 里不能直接引用模块级
  `_GROUPED_MIN_GROUPS`（Triton 只允许 constexpr 全局），否则编译报
  `Cannot access global variable ... from within @jit'ed function`。这个错误现在会
  带上异常消息写进 warning，方便定位。
- **v4 补丁是进程级开关**：编译失败一次就永久走 auto-sync（`_GROUPED_MANUAL_OK`），
  不会每个 shape 重试。
- **不能与 `dsa.alloc(UB)` 混用**：分组路径的中间结果是 GM + 普通张量；一旦改成
  TLE 的 UB buffer，就回到 `12.1` 的 `Unknown PIPE`。

## 10. 复现

```shell
# 功能（decode 142 passed / 13 skipped）
ASCEND_RT_VISIBLE_DEVICES=0 pytest -q tests/test_qsa_select_paged_decode.py

# 关掉手写同步 → auto-sync（A/B）
FLAGGEMS_ASCEND_QSA_GROUPED_SYNC=0 ASCEND_RT_VISIBLE_DEVICES=0 \
    pytest -q tests/test_qsa_select_paged_decode.py

# 强制走旧 topk 路径（persistent），确认回退健康
FLAGGEMS_ASCEND_QSA_TOPK=persistent ASCEND_RT_VISIBLE_DEVICES=0 \
    pytest -q tests/test_qsa_select_paged_decode.py

# profile（grouped kernel 的 cube/MTE 占比、cube_wait）
msprof op --application="python docs/qsa_tutorials/assets/qsa_decode_profile.py \
    --rows 512 --timing --device-timing"
```

回退开关一览：

| 环境变量 / 常量 | 作用 |
| --- | --- |
| `FLAGGEMS_ASCEND_QSA_GROUPED_SYNC=0` | 关手写同步，回 auto-sync grouped |
| `FLAGGEMS_ASCEND_QSA_TOPK=persistent` | topk 强制走 `persistent_topk` |
| `_GROUPED_FUSED_MERGE=False` | merge 回两 kernel 形态（A/B） |
| `_GROUPED_GSPLIT=1` | 关组 lane（A/B / 调试） |
| `_GROUPED_FUSE_MERGE=False` | 关融合 merge（A/B） |
| `_GROUPED_FUSE_MIN_ROWS=256` | 融合 merge 的行数门槛 |
| `_GROUPED_SYNC_MIN_ROWS=56` | 回到旧的 56 行门槛（A/B） |
| `_GROUPED_ENABLED=False` | 整体关分组（回逐页 score+segsort） |
