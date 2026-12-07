# 03. 流水参数：unroll / num_stages / num_warps / lane 的重扫

> 对应代码：`_SCORE_UNROLL`、`_SCORE_UNROLL_INT8`、`_SCORE_NUM_STAGES`、
> `_SCORE_PAGE_LANES`、`_SCORE_NUM_WARPS`。
> 相关提交：`d026419`（unroll/num_stages）、`69ef21c`（lane=2）。

## 0. 一句话

这些参数**不是一次调好就完事**：每次 kernel 形态大变（比如 dot 的 M 从 16 收到 4），
最优点都会移动。本手册写作时重扫一遍，op 级 **1.03×**。

## 1. 优化前（M=16 时代的参数）

```python
_SCORE_UNROLL = 4            # 页循环手动展开 4 次
_SCORE_NUM_WARPS = 4
# num_stages 没显式给 → 用编译器默认（910B 上是 2）
# bf16 页 lane = 4；int8 页 lane = 1
```

当时的依据（都有实测）：unroll=4 相对 1 是 1.07~1.22×；unroll=8 在 512 行回退；
unroll=16 编不过；`programs=40` 在 rows=1 回退 0.84×。

## 2. 为什么 M 收窄后要重扫

`unroll`/`num_stages`/`lane` 都在权衡同一件事：**"每页的固定开销" vs "在飞行中的
DMA/描述符数量"**。

- M=16 时每页 epilogue 要处理 16 行（relu、int32→fp32、按头乘、头归约），
  这部分把每页的窗口撑得很长，DMA 有充足时间躲在后面 → 不需要很深的 unroll；
- M=4 后 epilogue 小了 4 倍，每页的"scalar 链"相对更突出 → 需要更多页在飞、
  同时减少流水级数（`num_stages=1` 减少缓冲管理本身的开销）。

这不是"猜"，是**参数与环境耦合**：同一条 kernel，M 变了，最优点就变了。

## 3. 优化后（当前值）

```python
_SCORE_UNROLL = 4              # bf16：4 仍然最好（8 会 +25%）
_SCORE_UNROLL_INT8 = 16        # int8 rows>=32：BLOCK_N=192 之后重扫
_SCORE_INT8_UNROLL16_ROWS = 32
_SCORE_UNROLL_INT8_SMALL = 8   # int8 rows<32：16 在 8/16 行会 +9~10%
_SCORE_NUM_STAGES = 1          # 显式给 1（默认 2 更慢）
_SCORE_PAGE_LANES = 2          # bf16；int8 rows>=256 用 1（见 02）
_SCORE_MID_LANES = 3           # bf16 且 cores<=rows<56（2026-12-07，见 02）
_SCORE_SMALL_GRID_CAP = 8      # rows<cores 时页 lane 的上限（见 02）
_SCORE_NUM_WARPS = 4           # 重扫 1/2/4/8：噪声级，不动
```

launch 处：

```python
if is_int8:
    _unroll = _SCORE_UNROLL_INT8 if rows >= _SCORE_INT8_UNROLL16_ROWS else _SCORE_UNROLL_INT8_SMALL
else:
    _unroll = _SCORE_UNROLL
kernel[grid](..., UNROLL=_unroll, num_stages=_SCORE_NUM_STAGES, num_warps=_SCORE_NUM_WARPS)
```

## 4. 数据（score kernel 单测，3 轮交替中位数；op 级 4 轮）

> 2026-12-07 BLOCK_N=192 之后 int8 重扫：rows=64/128/256/320/512 用 unroll 16
> 再快 **2~10%**（越大的行越明显），但 rows=8/16 会 +9~10%，所以按 rows<32
> 退回 8。bf16 的 unroll=4 不变（8 仍 +25%）。

| dtype | rows | 旧 | 新 | 差 |
| --- | ---: | --- | --- | ---: |
| bf16 | 128 / 512 | unroll4 / ns2 | unroll4 / **ns1** | −4.7% / −3.6% |
| int8 | 128 / 512 | unroll4 / ns2 | **unroll8** / ns1 | −5.6% / −5.7% |
| bf16 | 128 / 512 | lane=4 | **lane=2** | −4.7% / −1.8% |
| int8 | 128 / 512 | lane=1 | **lane=2** | −6.6% / −3.9% |
| int8 | 256 / 320 / 512 | lane=2 | **lane=1** | −0.6~−2.4% / −4.2% / −1.7~−3.5% |

组合后 op 级（4 轮交替，对比调参前）：

| dtype | rows=128 | rows=512/2712 | rows=512/512 | 均值 |
| --- | ---: | ---: | ---: | ---: |
| bf16 | 1.019 | 1.032 | 1.041 | **1.031** |
| int8 | 1.028 | 1.036 | 1.032 | **1.032** |

小 batch（1/8/32/53/64）无回退。`num_warps` 1/2/4/8：bf16 317~318 µs、int8 1004~1006 µs，
**噪声级**。

## 5. 参考实现 / 对照

- CANN AscendC 不用"编译器流水"：它手写 3-buffer（K 的 L1）+ 2-buffer（L0）+
  显式 `SetFlag/WaitFlag`（见 `11`）。我们只能用 `num_stages`/`unroll` 这两个旋钮
  近似表达"让几条 DMA 同时在飞"。
- 它的 `s2BaseSize=512` = 2 个 256 列的 L1 buffer，本质也是"2 份在飞"。

## 6. 可泛化的思想

> **参数调优是"随形态漂移"的，必须把调参依据和当时的 kernel 形态绑在一起记录。**

工程上三条：

1. 每个 magic number 旁边写清"在什么形态下测的"（我们踩过：M=16 时的 lane=4
   在 M=4 后是负收益）；
2. 形态大变（tile 宽度、M、dtype 路径）后，**优先重扫这些参数**，比改算法便宜得多；
3. unroll 与 num_stages 这类"同向耦合"的参数要**联合扫描**：bf16 的
   `unroll=8 + ns2` 是 +25%，而 `unroll=8 + ns1` 只是 −1.3%。

## 7. 适用边界与坑

- `unroll=16` 两种 dtype 都退化；`num_stages` 别用默认值当基线（默认是 2，不是最优）。
- 每次重扫至少 3 轮交替取中位数：这台机器跨轮有 ±2~3% 漂移，单次测量会骗人。
- int8 的 unroll 是 dtype 专属的：如果以后 int8 路径加入别的改动（比如 k_scale 融合），
  要重新确认 8 还是 4。
