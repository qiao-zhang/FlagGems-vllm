# Decode 优化 7：把 `TRITON_ALL_BLOCKS_PARALLEL` 从编译窗口里摘掉

> 对应提交：`pr/qsa-decode` 的 `34b5277`（工作分支同内容提交 `e62e907`）。
> 这是"合入 PR #1027 的新 base"之后唯一必须加的改动，**和算法无关**。

**一句话结论**：新 base 的 import 顺序让 `flag_gems` 导出的
`TRITON_ALL_BLOCKS_PARALLEL=1` 一路留到我们的 kernel 编译时，页循环丢掉多级流水，
整 op 慢 13%。把开关在**我们自己的编译/发射窗口**里临时摘掉再恢复即可：
128×2712 bf16 从 384 µs 回到 **343 µs**，合成树 14 形状的 int8 均值
0.904 → **0.960**、bf16 0.964 → **0.979**。

---

## 1. 现象：只换 base，kernel 没变，慢 13%

同一份 `qsa_select_paged_decode.py`、同一组输入（同 seed，`q/k/pt/vis` 的
sha256 一致）、同样的 kernel IR（除文件路径 loc 外逐行相同）与 launch option：

| 树 | rows=128×2712 bf16 | 整 op |
| --- | ---: | ---: |
| 老 base `248d413` | 328.9 µs | 1.000（基准） |
| 新 base `26194968` | 384.4 µs | **0.80** |

先用排除法确认不是我们的代码：

- 换回老树的 Triton 缓存目录、改用全新 `TRITON_CACHE_DIR`：无变化；
- `multibuffer=False`、`disable_auto_inject_block_sync=True`、`FLAGTUNE` 环境变量：无变化；
- 纯 Triton 的 `add` / `dot` 微 kernel 在两棵树上一样快 → 不是后端整体退化。

## 2. 二分：第一个变慢的提交和我们无关

`248d413..26194968` 共 177 个提交，按 128×2712 bf16 的 gems 时间（快档 ≈329 µs，
慢档 ≈380 µs）二分了 8 次，每次下载 codeload tarball + 覆盖我们的实现 + 全新缓存：

| 提交 | 结果 |
| --- | --- |
| `248d413`（基线） | 329 ✅ |
| `1cc2a5e6` / `12210ab6` | 345 / 348 ✅ |
| `2d0aa602` | 329 ✅ |
| **`a7809702`**（C4 KV 压缩，#1501） | **384 ❌** |
| `0b4a7f5d` / `f04aa088` / `a253b549` / `26194968` | 376 / 378 / 378 / 384 ❌ |

`a7809702` 的父提交是快的，且 118/119 交替测 4 轮稳定（384–389 vs 328–330）。
但这个提交**从未被调用**——它只是被注册/import；把它的两个模块换成 stub，
同一棵树立刻回到 343 µs。

## 3. 根因：进程级环境变量 + import 顺序

`flag_gems` 在 import 时导出 `TRITON_ALL_BLOCKS_PARALLEL=1`。Ascend 后端在该模式下
把所有 block 一起并行调度，**放弃多级流水**——而 `03` 章的页循环正是靠流水重叠
"DMA 下一页 + 算当前页"。

老 base 之所以没事是运气：

```python
# deep_gemm_fp8_o_proj.py（别人写的，为了它自己的正确性）
def _disable_all_blocks_parallel():
    os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)

_disable_all_blocks_parallel()          # ← 模块级调用，只在第一次 import 时执行一次
```

老 base 的 import 顺序是"`flag_gems` 置 1 → 再 import `deep_gemm` → pop"，顺手把全局
状态清干净了；新 base 调整了算子 import 顺序，`deep_gemm` 的 pop 发生在置 1 **之前**，
于是变量留到我们编译时。复现（`import flaggems_vllm` 之后打印）：

| 树 / 设置 | 变量值 | 128×2712 bf16 |
| --- | --- | ---: |
| 老 base | `None` | 329 µs |
| 新 base | `"1"` | 384 µs |
| 新 base，`TRITON_ALL_BLOCKS_PARALLEL=0` | `"0"` | 341 µs |
| 老 base，`TRITON_ALL_BLOCKS_PARALLEL=1` | `"1"` | 385 µs |

四种组合互相对上——**不是噪声，也不是算子逻辑**。

## 4. 改法：只在自己的窗口里摘

```python
@contextlib.contextmanager
def _pipelined_compile():
    previous = os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
    try:
        yield
    finally:
        if previous is not None:
            os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = previous

...
with torch_device_fn.device(q.device), _pipelined_compile():
    ...   # 所有 kernel 的编译/发射都在这里
```

和 `deep_gemm_fp8_o_proj`、`silu_and_mul_with_clamp` 各自管理自己窗口的做法一致：

- 老 base 上变量本来就空，`pop` 是空操作 → 行为完全不变；
- 新 base 上我们的 kernel 在"无该变量"下编译，其它算子拿到的是 `"1"`（恢复原值）；
- 退出时严格恢复，不改变进程级状态。

另外每个 launch 还带了 `enable_auto_blockify=False`（后端支持时）。它**不能替代**窗口：
TTIR pass `add_auto_blockify` 自己读环境变量，只传 option 会出现"kernel 被 blockify、
launcher 不 blockify"，第一次计时批量就 `vector core exception`（细节与对照实验见
`09.10.1`）。带它的唯一目的是进 `options.hash()`——让缓存键包含这个模式，另一种模式
编出来的二进制不会被复用。

注意**不能**改成"模块 import 时 pop 一次"：那只是把别人的运气换成我们的运气，
下次 import 顺序再变就又回去了。

## 5. 效果（合成树，同进程交替 A/B，3 轮中位数）

| 形状 | 修复前 | 修复后 |
| --- | ---: | ---: |
| 128×2712 bf16（单形状探针） | 384 µs | **343 µs**（−10.7%） |
| 14 形状 bf16 均值 | 0.964 | **0.979** |
| 14 形状 int8 均值 | 0.904 | **0.960** |

int8 赚得更多（0.904 → 0.960）：它的打分本身就是带宽/流水敏感型，流水一丢，
选中阶段又完全暴露，所以两项一起回吐。

## 5.1 连带发现：grouped 的 unroll 也是这个坑的"补偿"

修好流水之后重扫 grouped 的页循环 unroll，发现旧的 `_GROUPED_UNROLL=4` 是在
"流水被关掉"的前提下调出来的——它在补偿丢掉的 overlap；流水回来之后，深展开只会把
循环体撑大、反而更难排。同进程交替 A/B（整 op 对 CANN，3 轮中位数，910B4）：

| rows | unroll 2 | unroll 4 |
| ---: | ---: | ---: |
| 32 | 0.820 | 0.815 |
| 53 | 0.884 | 0.857 |
| 56 | 0.860 | 0.833 |
| 64 | 0.845 | 0.814 |
| 128 | **0.942** | 0.922 |
| 256 | **0.967** | 0.933 |
| 320 | **0.966** | 0.936 |
| 512 | **0.978** | 0.933 |
| 512 池 128/256/512 | **1.099 / 1.187 / 1.167** | 1.012 / 1.110 / 1.086 |

14 形状 bf16 均值 **0.988 → 1.024**（合入树上 0.982 → 1.006）。默认改成 2；
int8 走 page 路径不受影响（它的 unroll=16 在修好流水后重扫仍是最好，未改）。

**教训**：性能参数是**和当时的编译状态绑定的**。"把环境修对"之后，所有
"为了绕开环境问题"的参数都值得重扫一遍——否则你会同时付两次钱。

## 6. 边界与坑

- **只影响"编译/发射窗口"**：已经在跑的 kernel 不受影响，也不需要清缓存；
- 老 base 上无行为变化（变量本来未设置）；
- 缓存目录可以复用（同一个 `TRITON_CACHE_DIR` 下，修复前后的 kernel 不会互相污染——
  实测用 `=1` 编译过的缓存目录，修复后仍能拿到快档）；
- 如果别的算子在我们 yield 期间**并发**编译（多线程 server），它也会看不到这个变量。
  这是"窗口"方案的固有代价；当前 decode 的首次编译发生在模型加载阶段，可接受。
  真要彻底解决，应把开关变成 kernel 级 option，而不是进程级 env（已作为上游建议）。

完整的环境变量排查清单和运维坑见 `09.10`。
