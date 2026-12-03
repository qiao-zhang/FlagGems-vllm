# 04. dot 的 M：从"补到 16"改成"补到真实 head 数"

> 对应代码：`qsa_select_paged_decode.py` 的 `_score_pad_heads()`；
> `qsa_select_paged_prefill.py` 的同名函数。
> 相关提交：`d9f294e`（decode）、`f0514b1`（prefill）。

## 0. 一句话

Indexer 只有 4 个 head，但 dot 的 M 一直补到 16（注释写着"tl.dot 最小 M"）。
实际上 **M 只要覆盖真实 head 数**，cube 内部会补到自己的 fractal。M 从 16 收到 4 之后，
每页的 epilogue 和 fixpipe 流量都小 4 倍：int8 score **−12%**、bf16 **−3.4%**，
结果**逐位一致**。

## 1. 优化前

```python
_SCORE_PAD_HEADS = 16  # tl.dot minimum M     ← 这个假设是错的

# host 侧
if q.shape[1] > _SCORE_PAD_HEADS:              # 4 > 16 不成立，放行
    raise NotImplementedError(...)
...
kernel[grid](..., PAD_HEADS=_SCORE_PAD_HEADS, ...)
```

kernel 里所有"按 head 展开"的操作都按 16 行做：

```python
heads = tl.arange(0, PAD_HEADS)                # 16 个 lane，其中 12 个恒为 0
qt = tl.load(q_ptr + ... , mask=heads[:, None] < NUM_HEADS, other=0.0)   # 4 真 + 12 零
prod = tl.dot(qt, tl.trans(keys))              # [16, BLOCK_N]
score = tl.sum(libdevice.relu(prod), axis=0)   # 16 行里 12 行是零，但要算
...
prod * qs[:, None]                             # int8：又一次 [16, 256] 乘
```

## 2. 机会在哪（为什么这是纯浪费）

1. `tl.dot` 在 Ascend 上只要求 M ≥ 1；后端会把 M 补齐到 cube 的 fractal（16）。
   **在 Triton 侧补 16 等于把数据宽度放大 4 倍**，而 cube 内部照样要补——补了两次。
2. epilogue 全部按 `[M, BLOCK_N]` 做：`relu`、`int32→fp32`、`qs[:,None]` 相乘、
   按 head 归约、以及 fixpipe 把 L0C 搬到 UB 的字节数——都随 M 线性放大。
   M=4 时这些全部缩到 1/4。
3. MAC 其实不是瓶颈（bf16 mac 占 AIC 窗口 19%），所以"少算 MAC"不是主要收益；
   收益来自**每页的向量工作和 fixpipe 流量**。

## 3. 优化后

```python
_SCORE_MAX_HEADS = 16          # 支持的 head 数上限（decode 用）
# 其它芯片保守用 M=16；910B 上验证过 M<16 可用
def _score_pad_heads(device_index, heads: int) -> int:
    wide = max(16, triton.next_power_of_2(heads))     # 旧行为
    narrow = max(4, triton.next_power_of_2(heads))    # 只对 heads<=8 才更小
    if narrow >= wide:                                # heads>8：两者相同
        return wide
    return narrow if _is_910b(device_index) else wide

...
pad_heads = _score_pad_heads(index, q.shape[1])       # 4 个 head → 4
kernel[grid](..., PAD_HEADS=pad_heads, ...)
```

kernel 里 `heads = tl.arange(0, PAD_HEADS)` 变成 4 个 lane，且 `heads < NUM_HEADS`
全为真（4 个真头正好填满），dot 的 M=4。

## 4. 数据（910B4，rows=512，columns=16896，**logits 逐位一致 maxdiff=0**）

| 配置 | M=16 | M=8 | M=4 |
| --- | ---: | ---: | ---: |
| int8 score，grid 20×1 | 1276.0 | 1139.1（−10.7%） | **1123.4（−12.0%）** |
| bf16 score，grid 20×4（当时） | 1198.5 | 1172.1（−2.2%） | **1157.3（−3.4%）** |

op 级交替 A/B（14 shape 均值）：**decode bf16 1.038×、int8 1.105×**；
prefill（18 case）**bf16 1.023×、int8 1.075×**（prefill 的 grouped 路径不变，
因为它的 M 是 16 行 query、不是 head 数）。

## 5. 参考实现 / 对照

- **CANN AscendC**：`constInfo.mBaseSize = constInfo.s1BaseSize * constInfo.gSize`
  ——M 是"真实行数 × 真实 head 数"，**没有任何补到硬件最小值的动作**；
  `mBasicSizeTail` 专门处理不满一块的尾巴。它的 `M_BASIC_BLOCK=256` 只是 L1 tile 上限。
  也就是说"把 M 补到 16"从头到尾是我们的误解。
- **我们的 prefill**：同样是 4 head，同样有 4 倍浪费，同一个函数修掉。
- 相邻话题：CANN 的 `M=128` 级打包（`M_BASIC_BLOCK_L0=128`）只在"多行 query 共享
  同一份 K 页表"时成立（prefill/MTP）；decode 每个 request `s1=1`，它的 M 也是 4。

## 6. 可泛化的思想

> **不要为"编译器/硬件最小值"提前补数据；先测它到底要不要。**

- 任何"为了对齐而补齐"的维度，都要问一句：这个最小值是谁要求的？后端会不会自己补？
  如果后端会补，你补的就是纯浪费，而且是**乘在 epilogue 和搬运上**的浪费。
- 这类改动往往**逐位一致**（只是少了零行），风险极低、收益确定，应该优先做。
- 补零的位置要在**最外层**（kernel 参数）而不是散落在循环里，否则很难一次改掉。

## 7. 边界与坑

- **别把 narrow 用到 heads > 8**：第一版写成 `if pad >= 16: return 16`，
  对 heads=20/64（prefill 支持的形状）会错误地压回 16，被
  `test_ascend_prefill_general_heads[20]/[64]` 抓到；现在用 `max(16, next_pow2)` 兜底。
- M<16 只在 910B 上验证过（`_is_910b` 门控）；A5/其它 SKU 保持 16 直到实测。
- decode 的上限仍是 16 head（`_SCORE_MAX_HEADS`），超过要换实现。
