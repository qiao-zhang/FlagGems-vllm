# Prefill 优化 2：top-k workspace 与 grouped 行基址修复、跳过 owners、跳过全选行

> 对应提交：`pr/qsa-prefill` 的 `c15ece8`（上一步 `f023082`）。
> 这次不是"再快一点"，而是"先把两个会静默出错的坑填掉，再顺手省两次工作"。

**一句话结论**：prefill 原来给 `persistent_topk` 只留了 1 MiB workspace（约 61 行），
超过 61 行的 chunk 会**静默保留旧值**；grouped kernel 又用未 rebase 的
`query_start_loc` 索引从 0 开始的缓冲区，偏移不为 0 的调用会**一行都不算**。
修完之后，再省掉"全选行"的打分和"grouped 调用"的 owners 构建。

---

> **形状与内存（就地复习）**：`visible` 被直接当作 top-k 的领域终点（`row_starts=0,
> row_ends=visible`），所以 logits 的列 `[0, visible)` 才是候选；`block_indices` 存列号。
> workspace 按 64 行分桶、按 stream 隔离、总预算 512 MiB（`FLAGGEMS_QSA_SCRATCH_MB`）；logits 是
> `[rows, width]`、行 stride = width；INT8 的 `q_scale/k_scale` 必须与 q 同 device。
> grouped 的行基址必须 rebase 到 `starts[0]`，否则"打包行"和"从 0 开始的缓冲区"会错位。

## 1. 修复 A：top-k workspace 按行数分配并缓存

`persistent_topk` 的 radix 路线会按 workspace 容量把行分批，**但后续 batch 不会自己加偏移**：

```python
# 改前：固定 1 MiB
workspace = torch.empty(1024 * 1024, dtype=torch.uint8, device=device)
# → 1 MiB 只够 ~61 行（persistent_topk 实际约 17056 B/行）；
#   第 62 行起读到的是上一批的结果
```

改成按行数分配、并缓存：

```python
_TOPK_WS_BYTES_PER_ROW = 20480
_TOPK_WS_MAX_BYTES = 128 * 1024 * 1024

def _get_topk_workspace(device, rows: int):
    key = (device, rows)
    buf = _TOPK_WS_CACHE.get(key)
    if buf is None:
        size = max(1024 * 1024, rows * _TOPK_WS_BYTES_PER_ROW)
        buf = torch.empty((size,), dtype=torch.uint8, device=device)
        _TOPK_WS_CACHE[key] = buf
    return buf
```

chunk 的上限也跟着 workspace 走（`_TOPK_WS_MAX_BYTES // _TOPK_WS_BYTES_PER_ROW`，
约 6553 行），更大的 batch 就多切几块，而不是让 top-k 静默出错。

> 为什么值得写进文档：这是**正确性 bug，不是性能 bug**，但只有在 chunk 超过 61 行时
> 才暴露；旧的 16/32 行 cap 正好把它挡住了。chunk 预算一放开（`prefill/01`），它立刻
> 变成必现。新增的 `radix_topk_workspace` 用例专门覆盖这个边界。

---

## 2. 修复 B：grouped kernel 的行基址要 rebase 到 `starts[0]`

grouped kernel 用 `query_start_loc` 遍历请求，而 `q` / `visible` / `out` 是**从 0 开始
打包**的。如果调用方的 `query_start_loc` 从非 0 开始（contract 允许），差值就对不上：

```python
# 改前：直接用绝对偏移
start = tl.load(Starts + request * START_STRIDE)
# 改后：先减掉第一条请求的起点
row_base = tl.load(Starts).to(tl.int32)
start = tl.load(Starts + request * START_STRIDE).to(tl.int32) - row_base
end   = tl.load(Starts + (request + 1) * START_STRIDE).to(tl.int32) - row_base
```

per-row kernel 通过 `_request_owners` 已经做了同样的 rebase，grouped 之前漏了。
新增 `grouped_rows_nonzero_start` 用例：在旧代码上失败，现在通过。

---

## 3. 优化 A：跳过"top-k 必然全选"的行

一行如果 `visible <= block_topk`，top-k 的结果就是 `0..visible-1` 加上 `-1` 填充，
**和分数无关**，所以根本不用打分。decode 的 score kernel 早就有这个判断，prefill 补齐：

```python
# per-row kernel
if visible > TOPK:
    ...读 q、扫页、写 score...
# grouped kernel：一组里最宽的行都装得下，就整组跳过
vmax = tl.max(vis, axis=0)
if vmax > TOPK:
    ...
# 整行全选时连 logits 都不写，top-k 走 trivial 路径
```

注意 grouped 用的是 `vmax`：一组 16 行必须**全部** `<= TOPK` 才能跳，否则窄行会拖累宽行。

实测（1024 行、page 192、k=512）：

- width=768、其中三条短请求：**−3.3%**；
- 所有行都比 k 宽：+0.1%（噪声）。

收益取决于 batch 里"短行"的占比，长行 batch 不变——这是一个**混合负载优化**，
单独测全宽 batch 是看不到的。

---

## 4. 优化 B：grouped 调用不再构建 owners

grouped kernel 只走 `query_start_loc`，**完全不读 owners**；但 op 对任何非 identity 的
batch 都会先发射 `_request_owners`。把判据抽成 `_would_group` 一处，两处共用，避免漂移：

```python
grouped = chunk_rows >= rows and _would_group(q, k_cache, page_table, width, rows,
                                              max_query_len, identity_owners)
owners = None if (identity_owners or grouped) else _build_owners(...)
```

- `_score` 内部对 per-row 的 chunk 仍会按需构建，所以"判错"最多多/少一次发射，不影响正确性。
- 实测：2048 行 −0.5%（bf16）/ +0.5%（int8，噪声）；**32 行 −15.1%**——小 batch 上一次
  发射就是大头。

---

## 5. 同一提交的 int8 epilogue 统一

per-row 的 int8 路径之前是"先乘 `q_scale`/`k_scale` 再 relu 再求和"：

```python
# 改前
prod = dot(...).to(fp32) * qs[:, None] * ks[None, :]
score = tl.sum(tl.maximum(prod, 0.0), axis=0)
```

改成与 decode/grouped 相同的形式：

```python
# 改后
prod = tl.maximum(tl.dot(query, tl.trans(keys), out_dtype=tl.int32), 0).to(tl.float32)
score = tl.sum(prod * qs[:, None], axis=0) * ks
```

省一次 `[BLOCK_H, BLOCK_N]` 的 fp32 乘、一次舍入，并让 relu 能走 fixpipe。
grouped kernel 的 per-row 尾部也复用同一形式。实测：grouped int8 −1.3%，其余在 ±0.3% 内。

另外把物理页号**在变成 L1 base 指针之前** clamp 到 `[0, num_pages)`：越界的 page_table
项属于 out of contract，但旧代码会读任意内存；clamp 的成本约 0.1%。

---

## 6. 坑

- **workspace 的正确性依赖"一次调用一个 batch"**：升级 `persistent_topk` 时要重新确认
  它的分批行为（如果它以后自己加偏移，这里的 128 MB 上限可以放宽）。
- **全选判断要用整组的 `vmax`**，per-row 的 `visible` 不能代表整组。
- **owners 的跳过是"提示"不是"事实"**：`_score` 仍要能在没有 owners 时自己建。

---

## 7. 自己验证

```bash
pytest -q tests/test_qsa_select_paged_prefill.py -k "radix_topk_workspace or grouped_rows_nonzero_start or grouped_skips_owners"
```

源码位置（`pr/qsa-prefill`）：

- `_get_topk_workspace`、`_TOPK_WS_BYTES_PER_ROW`
- `_paged_score_group_910b` 的 `row_base`
- `_would_group`、`qsa_select_paged_prefill` 的 `owners = ...`
- `_paged_score_910b` / `_paged_score_group_910b` 的 `visible > TOPK` 分支
