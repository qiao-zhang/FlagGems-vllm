# 12. 工具链缺陷与本仓库的规避（每条都有最小复现）

> 环境：Ascend 910B4-1、CANN 9.2.1、triton-ascend/FlagTree 3.5.1。
> 这些不是我们的 bug，但决定了"什么能做、什么不能做"，所以单独成篇。

## 12.1 `tl.dot` + 任何 TLE 操作 → `LLVM ERROR: Unknown PIPE!`

**最小复现**：`docs/qsa_tutorials/assets/tle_dot_sort_coexist_repro.py`（5 个变体）。

| kernel 内容 | 结果 | 耗时 |
| --- | --- | ---: |
| `tl.dot` + 普通向量运算 | ✅ | 20.7 s |
| TLE UB alloc + `to_buffer`（无 dot） | ✅ | 4.1 s |
| 普通张量当 `sort_1d_pack` 的 src（无 dot） | ✅ 逐位正确 | 20.1 s |
| **`tl.dot` + `tle.dsa.alloc`（不调任何自定义算子）** | ❌ | **0.3 s** |
| `tl.dot` + `tle.dsa.alloc(L1)` | ❌ | 0.3 s |
| `tl.dot` + 普通张量当 src 的 `sort_1d_pack` | ❌ | 0.5 s |
| `tl.dot` + `to_buffer(UB)`（不显式 alloc） | ❌ | ~0 s |

**2026-12-05 修正**：触发点比上面窄——**`tl.dot` + TLE 的 *UB* buffer 操作**
（`tle.dsa.alloc(UB)` / `to_buffer` 到 UB）才报 `Unknown PIPE`。以下组合实测**都能编且结果正确**
（同机、同 triton）：

| 组合 | 结果 |
| --- | --- |
| `tl.dot` + `tle.dsa.alloc(L1)` + `dsa.copy` + `to_tensor` | ✅ 逐元素一致（比 `tl.load`+dot 快 ~2%） |
| `tl.dot` + `tle.dsa.ascend.raw("sort_1d_pack", 普通张量, …)` | ✅ 精确（sort 的 src 是普通张量） |
| `tl.dot` + `sync_block_set/wait`（cube→vector） | ✅ maxdiff 3.8e-6 |
| `tl.dot` + 普通张量 sort + `sync_block` | 需 `PATCH_V4=1`（见 12.2） |
| `tl.dot` + `dsa.alloc(UB)` + `to_buffer` + sort | ❌ `LLVM ERROR: Unknown PIPE!`（加 patch 也一样） |

**影响**：把选择融进 score kernel 仍然可行，只要**不把中间结果放进 TLE 的 UB buffer**
（用 GM workspace + 普通张量即可）；代价是 buffer 预算（见 `10.12`）。

## 12.2 bytecode v6：`sort_1d_pack` + `sync_block` + `dot` 需要 `PATCH_V4=1`

CANN 9.2.1 的 `bishengir-opt` 读不了新版 MLIR bytecode：
`attempting to parse a byte at the end of the bytecode`。仓库里的
`docs/qsa_tutorials/assets/run_with_bytecode_patch.py` 把 `triton-mlir-opt` 的输出
改写成 **bytecode version 4**，绕过去（`PATCH_V4=1`）。

2026-12-05 补测哪些 kernel 真的需要它：

| kernel | 不加 patch | 加 patch |
| --- | --- | --- |
| `tl.dot` + `sync_block` | ✅ | ✅ |
| `tl.dot` + 普通张量 `sort_1d_pack` | ✅ | ✅ |
| **`sort_1d_pack` + `sync_block` + `tl.dot`** | ❌ bytecode v6 解析失败 | ✅ 结果正确 |
| `tests/test_lightning_indexer.py --quick`（R1/R3/R6/R8） | R3 编译失败 | **5 passed / 1 failed(R8) / 8 skipped** |

即：只有"自定义算子 + 显式同步"同时出现时才会触发 v6 bytecode；PR #1114 的
decode 路径属于这一类，所以它在本机必须走 `PATCH_V4=1`。

QSA decode 的分组路径（`10.12`）就是这么做的：`_run_grouped_score_select` 在
**这一个 kernel 的编译窗口内**把 `linalg_to_bc_by_triton_mlir_opt` 换成
`--emit-bytecode-version=4` 的版本，编译完立刻恢复；编不过就 `warnings.warn`
一次并回退到 auto-sync 版本。这样其它 kernel（以及后续编译）仍走默认的 v6。
`sync_block_*` 本身**不需要** patch（前提是 kernel 里真的有 cube 工作在等——空 kernel
里单独放一对 sync 会编不过/运行崩，这不是 API 的问题）。

## 12.3 8 段 segsort 结果不精确

columns≈32768（8 段）时，TLE segsort 的 capture 只有 **0.9978**（5/6/7 段都正确）。
**规避**：路由上把 8 段排除（`_qsa_segsort_exact`），改走 persistent 路线。
参考 `docs/qsa_segsort_eight_segment_merge_bug.md`。

## 12.4 k=2048 的整段排序：UB 放不下

`S4096_K1_128_K2048` 需要 `9 × ceil(4096,32) = 36864` floats（144 KB）UB，
加上 src/seg_out 缓冲编不过（`ub overflow`）。
**规避**：k>1024 走"半段"路线（每半 2048 元素、72 KB），并固定 grid=40。

## 12.5 半段路线 grid≥80 → `vector core exception`

半段路线每 CTA 的 UB 占用 ~120 KB，co-resident CTA 放不下；grid 开到 80 直接
`vector core exception`（设备报错，可能让卡进入异常状态）。
**规避**：`_PSEGMERGE_GRID_HALF = 40`。

## 12.6 `tl.histogram` 不可用

`radix_hist` 路线在同形状 71.5 ms（比排序慢 125×），根因是 `tl.histogram` 的实现。
**规避**：选择路线完全不用 histogram。

## 12.7 逐 lane 散写（scatter）不可用

16896 个值按 rank 压缩一次要 **8276 µs**（每 lane 一次标量写）。
**影响**：所有"计数 + 压缩"类的选择算法都不可行；输出稠密索引只能靠排序网络。

## 12.8 TensorView 的两条约束

- gather 落 UB、dot 要 CBUF：`expected 'cbuf', but provided 'ub'`（2D 扁平 view）；
- dot 的 tile 尺寸必须是 2 的幂：`tile=[2,192,128]`（N=384）编不过。

**规避**：decode 侧不用 TensorView（见 `10.4`）。

## 12.9 fixpipe 的量化模式没有暴露

IR 只有 `NO_QUANT/F322F16/S322I8/F322BF16`，没有 `DEQF16/VDEQF16`，也没有 scale 操作数
（见 `10.6`）。**影响**：int8 的两个反量化乘（288 µs）在 Triton 层拿不掉。

## 12.10 间歇性设备/环境问题

- `TsdOpen` 启动超时、偶发 `vector core exception`、一次 flaky 的
  `narrow_width[contexts0]`：重跑通常恢复；记录 seed/顺序便于复现。
- 本机 `mspti` 缺失时 `do_bench_npu` 会退回 `torch_npu.profiler`，每次测量多 ~10 s，
  且同一进程反复起 profiler 可能报 `no such table: TASK`——**分进程跑**。
