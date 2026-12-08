# Prefill 优化 1：chunk 预算、16 行打包、block_ptr、unroll 与两波

> 对应提交：`pr/qsa-prefill` 的 `96b102a`（基线 `8de511a`）。
> 这是 prefill 分支的第一个性能提交，内容很密：host 侧的 chunk/workspace、kernel 侧的
> 16 行打包和 `make_block_ptr`、以及流水参数。下文按"host 开销 → 搬运 → 流水"拆开讲。

**一句话结论**：prefill 和 decode 的根本区别是"一行 K 可以服务很多行 q"。
这个提交把这件事做彻底：一条请求的 16 行 q 打成一个 `[16,128]` 块，一页 K 只搬一次；
同时把 host 侧"每条 16/32 行就切一块"的旧 cap 拿掉，改成按 logits 内存预算切，
把 512 行 batch 的 ~80 次发射压成 1 次。

---

## 0. 先补概念：prefill 的 work item 是什么

- **packed 布局**：`q` 是 `[total_rows, heads, 128]`，一条请求的 `dql` 行连续排在一起；
  `query_start_loc` 给出每条请求的起止行。
- **per-row kernel**：一个 work item = (一行 q, 一页 K)。`rows` 行就要读 `rows × pages` 次 K。
- **grouped tile**：一条请求的 16 行 q 共享同一张 page table，所以一页 K 可以同时和
  16 行 q 做 dot——K 只搬一次。

---

## 1. host 侧：chunk 按"logits 预算"切，而不是按固定行数

score 的输出是 fp32 logits：`rows × width × 4` 字节。旧代码为了控制 workspace，
把 chunk 固定切在 16/32 行：

```python
# 改前（示意）：512 行 → 约 80 次 score + 80 次 top-k 发射
chunk_rows = 32
```

现在按预算算：

```python
budget_mb = int(os.environ.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512"))
chunk_rows = min(rows, max(1, budget_mb * 1024 * 1024 // (width * 4)))
# top-k 的 workspace 也有上限：一次 persistent_topk 的 batch 不能超过
# _TOPK_WS_MAX_BYTES / _TOPK_WS_BYTES_PER_ROW 行
chunk_rows = min(chunk_rows, max(1, _TOPK_WS_MAX_BYTES // _TOPK_WS_BYTES_PER_ROW))
```

- 512 MB / (16896×4B) ≈ **7900 行**，实际被 top-k 的 128 MB workspace 收到 **6553 行**；
- 常见 batch（≤2048 行）于是**只有 1 个 chunk**：一次 score + 一次 top-k。

配套的两个缓存：

```python
def _get_logits(rows, width, device, slack):
    """按 (rows,width,device,slack) 缓存 fp32 logits workspace"""
def _get_topk_workspace(device, rows):
    """persistent_topk 的 radix workspace，按 rows 缓存"""
```

以及一个小的行起点缓存：

```python
def _get_row_starts(device, rows):
    """每行都从 0 开始选，所以交给 TLE 的全零 row_starts 可以缓存。
    每次 torch.zeros 都是一次发射（小 batch 137 us）。"""
```

> `slack` 是给 seg-sort 的尾部读留的余量：排序会按 2 的幂宽度读满最后一段，
> 没有 slack 就会越界。

---

> **形状与内存（就地复习）**：打包补的是 **M**：`[16, 128] × [128, 192] → [16, 192]`，
> 4 个头各做一次再逐元素相加；写回 `Out + row*width + c`，与 16 次单独写逐位相同。
> 行是**打包**的：`row` 是全局打包行，`request` 由 `query_start_loc` 给出；
> `visible` 的单位是列，`c = page*192 + t`；K 地址 `physical*24576 + t*128 + d`。

## 2. kernel 侧：16 行 q × 1 页 K

```python
@triton.jit(do_not_specialize=["ROWS", "WIDTH"])
def _paged_score_group_910b(...):
    """Packed score tile for multi-token requests: one page, GROUP_ROWS rows.

    A request's consecutive rows share the same page table, so a page of K is
    loaded once and multiplied with a ``[GROUP_ROWS, 128]`` q block per head
    (4 heads, 16 rows = one cube fragment). ...
    """
```

关键尺寸：

- `GROUP_ROWS = 16`，`heads = 4` → 4 个 `[16,128] × [128,192]` 的 dot；
- 4 个头的结果**逐元素相加**，而不是把 head 轴塞进一个 `[G,4,BN]` 的张量再 reduce
  （后者在这个后端会被标量化）；
- UB 预算：q 4×4 KB + K 64 KB + acc 16 KB + dot temp 16 KB ≈ **116 KB / 192 KB**，
  所以 16 行可行、32 行装不下。

```python
_SCORE_GROUP_ROWS = 16
_SCORE_GROUP_OK = os.environ.get("VLLM_QSA_NO_GROUP", "") == ""   # A/B 开关
```

尾部处理：一条请求的行数不是 16 的倍数时，剩下的行走 per-row 的 kernel body；
`_would_group` 决定整块能不能用 grouped：

```python
def _would_group(q, cache, table, width, rows, max_query_len, identity_owners):
    return (
        _SCORE_GROUP_OK
        and not identity_owners
        and q.shape[1] == 4
        and _score_block_n(q, cache, table, width) >= 128
        and rows >= _SCORE_GROUP_ROWS
        and (max_query_len or 0) >= _SCORE_GROUP_ROWS
    )
```

**一条请求都不会跨 tile**：所以 grouped 永远不需要在 tile 内做 request 边界判断。

---

## 3. 搬运：`make_block_ptr` 代替手算地址

```python
key_ptr = tl.make_block_ptr(
    base=K + safe_physical.to(tl.int64) * SK0,
    shape=(PAGE, 128),
    strides=(SK1, SK3),
    offsets=((tile % tiles_per_page) * BLOCK_N, 0),
    block_shape=(BLOCK_N, 128),
    order=(1, 0),
)
keys = tl.load(key_ptr, boundary_check=(0,), padding_option="zero")
```

改之前是逐元素地址表达式 + mask，标量流水要为一页生成 `[BLOCK_N,128]` 个地址；
descriptor 形式让 DMA 直接按 `(shape, strides, offsets)` 搬，边界用 `boundary_check`
零填。prefill 上这一步单独测到 **8–9%**（decode 上无效，因为 decode 的 mask 是常量、
地址本来就便宜——见 `decode/01`）。

> 注意：`order=(1,0)` 表示第 1 维连续，`boundary_check=(0,)` 只检查行方向。
> 页宽 192、`BLOCK_N=256` 时这里会把 64 行零填，落到 `live` 里再丢掉。

---

## 4. 流水：unroll=4 + 两波 program

```python
_SCORE_UNROLL = 4          # 页循环展开 4 层
_SCORE_WAVES = 2           # 40 个 block = 20 核 × 2 波
_SCORE_MAX_PROGRAMS = 40
_SCORE_STAGES = 1
```

- **unroll=4**：让编译器把"下一页的 DMA"塞进"这一页的 dot"，512×16896 上 **−24%**，
  分数逐位相同；8 更差、16 编译失败。
- **两波 40 block**：每个 program 的 DMA stall 可以跨波重叠，比 20 block **−5%**；
  24/48/64 都实测回退，所以 40 是上限。
- **num_stages=1**：与 unroll 一起调出来的（decode 篇里也有同样的坑：
  unroll 和 stages 必须一起动）。

---

## 5. 不发射：identity owners 与编译键

- `max_query_len == 1 and page_table.shape[0] == rows` 时，`owner(row) == row`，
  直接 `IDENTITY_OWNERS=True`，**不建 owners、不发射 owners kernel**。
- `@triton.jit(do_not_specialize=["ROWS", "WIDTH", "OFFSET"])`：行数/宽度/偏移是
  **运行时参数**，不进入编译键。否则每个新形状都重新编译一次，端到端延迟会被编译抖动
  污染（测量时尤其明显）。

---

## 6. int8 的 score：和 decode 同一套 epilogue

```python
prod = tl.maximum(tl.dot(query, tl.trans(keys), out_dtype=tl.int32), 0).to(tl.float32)
score = tl.sum(prod * qs[:, None], axis=0) * ks
```

- relu 作用在精确的 int32 dot 上（两个反量化 scale 都是正数，可以先 relu 再缩放）；
- `q_scale` 每 head 乘一次，`k_scale` 在 head 求和后按列乘一次；
- bf16 路径用 `libdevice.relu`（fixpipe 的 `pre_relu`），不用 `tl.maximum`。

这两条与 `decode/01` 完全相同，原因也相同（见那篇的"为什么 `libdevice.relu` 不是写法问题"）。

---

## 7. 实测与口径

这个提交把多个改动合在一起，只有部分项有单独的 A/B：

| 项 | 收益 | 口径 |
| --- | --- | --- |
| `make_block_ptr` | 8–9% | prefill，单独开关 |
| 页循环 unroll=4 | −24% | 512×16896，score kernel |
| 两波 40 block | −5% | 对比 20 block |
| chunk 预算（去掉 16/32 行 cap） | 512 行 batch 从 ~80 次发射到 1 次 | 发射次数 |
| identity owners / row_starts 缓存 | 小 batch 每次省一次发射（137 us 量级） | host |

prefill 的端到端数字在 `04`/`05`/`06` 篇（它们各自有完整的 18 case A/B）。

---

## 8. 坑

- **16 行不是越大越好**：UB 只有 192 KB，32 行装不下；而且 request 尾部会有更多
  "不满 16 行"的 per-row 回退。
- **chunk 太大也有代价**：chunk 决定 logits workspace 和 top-k batch 的大小，
  两者都有硬上限（512 MB / 128 MB）。
- **`do_not_specialize` 是双刃剑**：它避免重编译，但把行数变成运行时值，
  kernel 里就不能用 `ROWS` 做 `tl.static_range`。
- **block_ptr 在 decode 上无效**：不要因为 prefill 赚了就照搬。

---

## 9. 自己验证

```bash
pytest -q tests/test_qsa_select_paged_prefill.py -k "grouped or chunk or owners"
VLLM_QSA_NO_GROUP=1 pytest -q tests/test_qsa_select_paged_prefill.py   # 关掉 grouped 的对照
```

源码位置（`pr/qsa-prefill`）：

- `_get_logits`、`_get_topk_workspace`、`_get_row_starts`
- `_paged_score_group_910b`、`_would_group`
- `_SCORE_GROUP_ROWS`、`_SCORE_UNROLL`、`_SCORE_WAVES`
- `_paged_score_910b` 里的 `make_block_ptr`
