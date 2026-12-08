# Decode 优化 2：把 dot 的 M 收到真实 head 数，再重调流水

> 对应提交：`pr/qsa-decode` 的 `5edcaa2`（上一步 `0f4c9b4`）。
> 一次结构性改动 + 三次重扫：M、页循环 unroll/stages、页 lane 数。

**一句话结论**：decode 的 score dot 只有 4 个头，但代码一直按 `M=16` 补齐。补出来的 12 行
不参与结果，却让**每页的 epilogue 和 fixpipe 流量翻了 4 倍**。M 收到 4 以后，之前按
"M=16 的宽 epilogue"调出来的流水参数（unroll、num_stages、lane 数）全部失效，必须重扫。

---

## 1. 先补概念：`tl.dot` 的 M 是什么，为什么要 pad

`tl.dot(A, B)` 里 `A` 的形状是 `[M, K]`，`B` 是 `[K, N]`。decode 里：

```
A = q     [PAD_HEADS, 128]     ← 每行是一条 query 的 4 个 head
B = K^T   [128, BLOCK_N]       ← 一页 K
C = dot   [PAD_HEADS, BLOCK_N] ← 还没 reduce 成 score
```

cube 的矩阵乘法单元内部按 16×16 的 **fractal** 工作，所以 M 不必须是 16 的倍数——
**只要盖住真实行数，硬件自己会补**。旧代码的假设是"`tl.dot` 的 M 最小就是 16"，
于是：

```python
_SCORE_PAD_HEADS = 16  # tl.dot minimum M
...
PAD_HEADS=_SCORE_PAD_HEADS,
```

4 个头 → 16 行，其中 12 行是 0。算力上无所谓（cube 反正按 fractal 补），但**出口不是**：

- `[16, BLOCK_N]` 的 L0C 结果要整个过 fixpipe；
- 之后的 relu、`int32→fp32`、q_scale 逐 head 乘、head 求和，全部按 16 行跑。

等于每页多干了 4 倍的向量活 + 4 倍的 fixpipe 字节，而结果里 3/4 是 0。

---

## 2. 改动：`max(4, next_pow2(heads))`，只对 910B 开

```python
def _score_pad_heads(device_index, heads: int) -> int:
    """Dot M for the score kernel: max(4, next_pow2(heads)) on 910B."""
    pad = max(4, triton.next_power_of_2(heads))
    if pad >= _SCORE_FALLBACK_M:      # 16
        return _SCORE_FALLBACK_M
    return pad if _is_910b(device_index) else _SCORE_FALLBACK_M
```

- `max(4, ...)` 的 4 是这套 kernel 支持的**最小 M**（`heads=1..4` 都按 4 行算）；
- `pad >= 16`（8/16/32/64 头）时直接返回 16，不改变原有行为；
- 只有 910B 验证过 M<16，其它 SKU 保守留在 16。

host 侧把 `PAD_HEADS=_SCORE_PAD_HEADS` 换成 `pad_heads = _score_pad_heads(index, q.shape[1])`。
kernel 里不需要改：padded head 的 q 行本来就是 0，dot 出来是 0，relu 之后还是 0。

### 实测（910B4，rows=512，columns=16896，logits 与 M=16 逐位相同，maxdiff 0.0）

| | 改前 | 改后 | |
| --- | --- | --- | --- |
| int8 score kernel | 1276.0 us | 1123.4 us | **−12.0%** |
| bf16 score kernel | 1198.5 us | 1157.3 us | **−3.4%** |

整 op、14 个基准形状交替 A/B：算术均值 **1.038x（bf16）/ 1.105x（int8）**，最小 1.010x，
没有一个形状回退。对 CANN 的均值 0.638→0.676（bf16）、0.716→0.756（int8）。

> 为什么 int8 赚得更多：int8 的 K tile 只有 bf16 的一半字节，搬运占比低，epilogue 占比高，
> 所以砍 epilogue 的收益更明显。这条规律在后面每个优化点里都会重复出现。

---

> **形状与内存（就地复习）**：dot 是 `[M, 128] × [128, N]`：这里 M=`PAD_HEADS`、
> N=`BLOCK_N`。补到 16 时 `prod` 是 `[16, 192]` fp32（12 KiB），relu/缩放/求和/fixpipe
> 都按 16 行做；收到 4 后是 `[4, 192]`（3 KiB），**每页省 9 KiB 的出口流量**。
> M 方向是独立的，所以收窄不会改变任何一行的结果（实测 logits maxdiff = 0）。

## 3. 重扫一：页循环的 unroll 与 num_stages

页循环长这样（`tile` 是页内 work item）：

```python
for tile in tl.range(
    lane_tile, row_tiles, tl.num_programs(1),
    num_stages=STAGES,
    loop_unroll_factor=UNROLL,
):
    ...读 K → dot → epilogue...
```

- `UNROLL`：一次展开几页，让编译器把"下一页的 DMA"塞进"这一页的 dot"；
- `num_stages`：软件流水深度，编译器默认 2。

M 从 16 收到 4 之后，每页的 epilogue 只剩 1/4，循环从"epilogue 很重"变成"更偏 AIC 标量"，
最优点整体移动：

| 配置（score kernel，中位数 3 次） | rows=128 | rows=512 |
| --- | --- | --- |
| bf16 `unroll=4, stages=1` vs 默认 | −4.7% | −3.6% |
| int8 `unroll=8, stages=1` vs 默认 | −5.6% | −5.7% |

注意坑：**unroll=8 配默认 stages=2 时 bf16 反而 +25%**，两个旋钮必须一起动；unroll=16 回退。
最终：`UNROLL=4`（bf16）/ `8`（int8），`num_stages=1` 全体。

整 op 的 14 形状均值 1.028x（bf16）/ 1.013x（int8），大形状 1.025–1.032x。

---

## 4. 重扫二：页 lane 数

上一步给宽 batch 的 bf16 开了 4 条 lane、int8 留 1 条。M 收窄后每页变轻，
`grid[1]` 的最优值也变了：

| score kernel，中位数 3 次 | rows=128 | rows=512 |
| --- | --- | --- |
| bf16 lanes=2 vs 4 | −4.7% | −1.8% |
| int8 lanes=2 vs 1 | −6.6% | −3.9% |
| lanes=8（两种 dtype） | +20% | +20% |

于是两种 dtype 统一到 `lanes=2`（40 个 CTA 铺 20 个核）。整 op 均值 1.010x（bf16）/ 1.033x（int8）。

```python
# 改前
grid1 = 4 if (rows >= cores and not is_int8) else max(1, cores // grid0)
# 改后
grid1 = _SCORE_PAGE_LANES if rows >= cores else max(1, cores // grid0)
```

`rows < cores` 时仍用 `cores // rows`：1 行 decode 也要把 20 个核铺满。

---

## 5. 这一篇的教训

1. **"pad 到 2 的幂"是直觉，不是约束**：只要硬件按 fractal 补，M 盖住真实行数就够；
   但要用逐位相同的 logits 验证（这里 maxdiff 0.0）。
2. **结构改动会让旧调参全部作废**：unroll、stages、lane 数都是围绕 M=16 的 epilogue 调的，
   M 变了必须重扫，否则会把"新代码 + 旧参数"的锅算到新代码头上。
3. **收益按 dtype 分开看**：int8 的搬运便宜、epilogue 贵，所以同样一刀，int8 收益更大。

---

## 6. 自己验证

```bash
# M 收窄不能改变输出：与 M=16 的参考逐位对比（测试里的 reference_scores/bit 对比）
pytest -q tests/test_qsa_select_paged_decode.py -k "accuracy"
```

源码位置（`pr/qsa-decode`）：

- `_score_pad_heads`、`_is_910b`、`_SCORE_FALLBACK_M`
- `_SCORE_UNROLL`、`_SCORE_UNROLL_INT8`、`_SCORE_NUM_STAGES`、`_SCORE_PAGE_LANES`
- `qsa_select_paged_decode` 的 launch 段（`pad_heads` / `grid1`）
