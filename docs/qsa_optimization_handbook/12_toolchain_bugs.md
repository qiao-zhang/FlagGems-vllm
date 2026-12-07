# 12. 工具链缺陷与本仓库的规避（每条都有最小复现）

> 环境：Ascend 910B4-1、CANN 9.2.1、triton-ascend（FlagTree）。
> 这些不是我们的 bug，但决定了"什么能做、什么不能做"，所以单独成篇。

## 12.1 `tl.dot` + TLE 的 UB buffer → `LLVM ERROR: Unknown PIPE!`

**最小复现**：`docs/qsa_tutorials/assets/tle_dot_sort_coexist_repro.py`（5 个变体）。
真正的最小触发只要 **6 行**——`tl.dot` 后面声明一个 TLE UB buffer，连自定义算子都不用调：

```python
@triton.jit
def dot_then_alloc(a_ptr, k_ptr, x_ptr, o_ptr):
    pid = tl.program_id(0)
    q = tl.load(a_ptr + tl.arange(0, 16)[:, None] * 128 + tl.arange(0, 128)[None, :])
    kt = tl.load(k_ptr + tl.arange(0, 256)[:, None] * 128 + tl.arange(0, 128)[None, :])
    p = tl.dot(q, tl.trans(kt), out_dtype=tl.float32)
    tl.store(o_ptr + pid * 256 + tl.arange(0, 256), tl.sum(tl.maximum(p, 0.0), axis=0))
    w = tl.load(x_ptr + pid * 4096 + tl.arange(0, 4096))
    src = tle.dsa.alloc([4096], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.to_buffer(w, space=tle.dsa.ascend.UB, bind_buffer=src)  # ← 到这里就 abort
```

```shell
PATCH_V4=1 ASCEND_RT_VISIBLE_DEVICES=0 TRITON_CACHE_DIR=/tmp/tc_repro \
    PYTHONPATH=src python docs/qsa_tutorials/assets/tle_dot_sort_coexist_repro.py \
    --variant dot_alloc_only --verbose
# [ConvertLinalgIRToBinary] encounters error: LLVM ERROR: Unknown PIPE!
# bishengir-compile ... died with <Signals.SIGABRT: 6>   (~0.3 s)
```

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
（`tle.dsa.alloc(UB)` / `to_buffer` 到 UB）才报 `Unknown PIPE`；把中间结果改成
**GM workspace + 普通张量**就绕开了（`14` 的分组路径正是这么做的）。以下组合实测
**都能编且结果正确**（同机、同 triton）：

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

生产代码里的等价实现（`qsa_select_paged_decode.py`），只在目标 kernel 的编译窗口内
替换钩子：

```python
def _linalg_to_bc_v4(linalg, metadata, opt):
    with tempfile.TemporaryDirectory() as tmpdir:
        ttadapter_path = os.path.join(tmpdir, "kernel.ttadapter.mlir")
        bc_path = os.path.join(tmpdir, "kernel.mlirbc")
        Path(ttadapter_path).write_text(linalg)
        subprocess.run(
            [
                _ascend_compiler._get_triton_mlir_opt_path(),
                ttadapter_path,
                "--emit-bytecode",
                "--emit-bytecode-version=4",   # ← 关键
                "-o", bc_path,
            ],
            check=True, capture_output=True, text=True,
        )
        return Path(bc_path).read_bytes()

saved = _ascend_compiler.linalg_to_bc_by_triton_mlir_opt
_ascend_compiler.linalg_to_bc_by_triton_mlir_opt = _linalg_to_bc_v4
try:
    launch()                       # sort_1d_pack + sync_block + tl.dot
finally:
    _ascend_compiler.linalg_to_bc_by_triton_mlir_opt = saved   # 不泄漏给其它 kernel
```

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
**规避**：路由上把 8 段排除，改走 persistent 路线：

```python
_TLE_TOPK_MAX_SEGS = 7

def _tle_topk_safe(columns: int) -> bool:
    if columns > 32768:
        return False
    seg_len = 2048 if columns <= 8 * 2048 else 4096
    return triton.cdiv(columns, seg_len) <= _TLE_TOPK_MAX_SEGS

_tle_topk_safe(32768)   # False → 落 persistent_topk（8 段不精确）
_tle_topk_safe(16896)   # True  → segs = 5（4×4096 + 512），精确
```

参考 `docs/qsa_segsort_eight_segment_merge_bug.md`。

## 12.4 k=2048 的整段排序：UB 放不下

`S4096_K1_128_K2048` 需要 `9 × 4096 = 36864` floats（144 KB）UB，
加上 src/seg_out 缓冲编不过：

```
ub overflow, requires ... while ... available    # S4096_K1_128_K2048
```

**规避**：k>1024 走"半段"路线（每半 2048 元素、72 KB），并固定 grid=40：

```python
# persistent_topk.py
_PSEGMERGE_GRID_HALF = 40   # k>1024 的半段路线；大于它 UB 放不下 co-resident CTA
```

## 12.5 半段路线 grid≥80 → `vector core exception`

半段路线每 CTA 的 UB 占用 ~120 KB，co-resident CTA 放不下；grid 开到 80 直接
`vector core exception`（设备报错，可能让卡进入异常状态）：

```python
_psegmerge_seg_sort[(80,)](...)   # k>1024 半段路线 → vector core exception
_psegmerge_seg_sort[(40,)](...)   # 安全
```

**规避**：`_PSEGMERGE_GRID_HALF = 40`（与 k≤1024 的 `_PSEGMERGE_GRID = 200` 分开）。

## 12.6 `tl.histogram` 不可用

`radix_hist` 路线在同形状 71.5 ms（比排序慢 125×），根因是 `tl.histogram` 的实现。
**规避**：选择路线完全不用 histogram。

```python
# 形态：多块部分直方图 + 3 步 11/11/10 位收敛 + rank 落位
hist = tl.histogram(bucket_ids, 4096)     # 这个后端上的实现 ≈ 灾难
# 同形状实测 71.5 ms；对照 segmerge 0.568 ms
```

## 12.7 逐 lane 散写（scatter）不可用

16896 个值按 rank 压缩一次要 **8276 µs**（每 lane 一次标量写）：

```python
# 每个 lane 算出 rank 后自己写一个位置 → 16896 次标量写
tl.store(out_ptr + rank, value, mask=is_selected)   # ≈ 8276 us
```

**影响**：所有"计数 + 压缩"类的选择算法都不可行；输出稠密索引只能靠排序网络。
（硬件 `unpack_sort` 一次就能把 packed proposals 展开成 512 个连续索引，这也是
`07` 选择 sort/merge 原语的原因。）

## 12.8 TensorView 的两条约束

- gather 落 UB、dot 要 CBUF：`expected 'cbuf', but provided 'ub'`（2D 扁平 view）；
- dot 的 tile 尺寸必须是 2 的幂：`tile=[2,192,128]`（N=384）编不过。

```python
# A：两页一次 dot，N=384（非 2 的幂）→ ConvertLinalgIRToBinary 失败
keys = gather_pages(K, pages=[p, p + 1]).reshape([2, 192, 128]).reshape([384, 128])
prod = tl.dot(q, tl.trans(keys))

# C：扁平 gather [512,128] → 'expected cbuf, but provided ub'
keys = gather_pages(K, pages=pages).reshape([512, 128])
prod = tl.dot(q, tl.trans(keys))
```

**规避**：decode 侧不用 TensorView（见 `10.4`）。

## 12.9 fixpipe 的量化模式没有暴露

IR 只有 `NO_QUANT/F322F16/S322I8/F322BF16`，没有 `DEQF16/VDEQF16`，也没有 scale 操作数
（见 `10.6`）。**影响**：int8 的两个反量化乘（288 µs）在 Triton 层拿不掉。

```shell
strings $(which bishengir-opt) | grep -A3 fixpipe_pre_quant_mode
# NO_QUANT / F322F16 / F322BF16 / S322I8   ← 没有 DEQF16 / VDEQF16

# 生产写法的 IR：pre_quant 命中 0、vmul 372 个、deq 0 个
```

## 12.10 间歇性设备/环境问题

- `TsdOpen` 启动超时、偶发 `vector core exception`、一次 flaky 的
  `narrow_width[contexts0]`：重跑通常恢复；记录 seed/顺序便于复现。
- 本机 `mspti` 缺失时 `do_bench_npu` 会退回 `torch_npu.profiler`，每次测量多 ~10 s，
  且同一进程反复起 profiler 可能报 `no such table: TASK`——**分进程跑**。
