# Prefill 优化 3：把 prefill dot 的 M 收到真实 head 数

> 对应提交：`pr/qsa-prefill` 的 `224eef0`（上一步 `c15ece8`）。
> 和 `decode/02` 是同一个发现，只是作用在 prefill 的两个 kernel 上。

**一句话结论**：per-row prefill kernel 把 4 个 indexer head 补齐到 `BLOCK_H=16`，
每页的 relu / `int32→fp32` / q_scale 乘法 / fixpipe 都按 16 行跑；M 收到 4 以后，
dql=1 的形状拿到 1.01–1.13x，dql≥16 的 grouped 形状不受影响（它们的 M 是 16 行 q，不是 head）。

---

> **形状与内存（就地复习）**：per-row 的 M 是 head（`PAD_HEADS`），打包的 M 是 16 行；
> 收窄 M 只改 `[M, 192]` 的出口（relu/缩放/求和/fixpipe），不改打包 tile `[16, 192]`。
> 写回地址 `row*width + c` 不变，所以 `block_indices` 逐位相同。

## 1. 改了什么

```python
# 改前
block_h = max(16, triton.next_power_of_2(q.shape[1]))    # 4 头 -> 16 行

# 改后（与 decode 共用同一套策略）
def _score_pad_heads(device_index, heads: int) -> int:
    wide = max(16, triton.next_power_of_2(heads))
    narrow = max(4, triton.next_power_of_2(heads))
    if narrow >= wide:
        return wide
    return narrow if _is_910b(device_index) else wide
```

- `max(4, ...)` 覆盖 1–4 个 head；8/16/32/64 头仍然走 16；
- 只有 910B 验证过 M<16，其它 SKU 保守不变。

### 为什么 grouped kernel 不受影响

grouped 的 tile 是 `[GROUP_ROWS=16, 128]`——**M 是 16 行 q**，本来就用满了 fragment。
`BLOCK_H` 只影响它的 per-row 尾部（请求行数不满 16 的那几行），所以收益集中在 dql 小的形状。

---

## 2. 实测（910B4，18 个基准 case，交替 A/B，`block_indices` 每个 case 都逐位相同）

| | 均值 |
| --- | --- |
| bf16 | **1.023x** |
| int8 | **1.075x** |

- dql=1 的 case：bf16 1.01–1.065x，int8 **1.03–1.13x**；
- dql≥16 的 grouped case：1.00x（符合预期）。

---

## 3. 坑

- **M<16 必须逐位验证**：这里用的是 `block_indices` 完全相同，而不是"分数接近"。
- **别把 BLOCK_H 和 GROUP_ROWS 搞混**：前者是 head 维的补齐，后者是 q 行维的打包。
- **grouped 路径下这项优化几乎无感**：如果基准里全是 dql≥16，会误判"没有收益"。

---

## 4. 自己验证

```bash
pytest -q tests/test_qsa_select_paged_prefill.py -k "accuracy"
```

源码位置（`pr/qsa-prefill`）：`_score_pad_heads`、`_score` 里的 `block_h`。
