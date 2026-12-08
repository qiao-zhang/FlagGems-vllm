# 通读 prefill 算子：一次调用、一种打包、两次排序

> 这是 `pr/qsa-prefill` 分支的**代码导读**。和 decode 那篇一样，沿着一次真实调用把
> host 决策、per-row kernel、16 行打包 kernel、top-k 全部走一遍。prefill 比 decode 多
> 两件事：**请求是打包的**（一条请求很多行）、**一行 K 可以服务 16 行 q**。
> 这两件事决定了它的所有优化。
>
> 前置：`01`、`02`、`06` 三章。第一次读可以先只看第 2–6 节的执行流，第二遍再算账。
> 形状/步长/内存地图的通用部分见 [`shapes_and_layouts.md`](shapes_and_layouts.md)。

---

## 0. 全貌：一次 prefill 调用的时间线

```
调用方
  │  q[total_rows,4,128], k_cache, page_table, query_start_loc, visible_blocks,
  │  token_topk, compress_ratio, max_query_len, block_indices, max_seq_len
  ▼
[public wrapper]  ops/qsa_select_paged_prefill.py   ← 通用实现 + 契约
  │  runtime.replace_customized_ops 换成 Ascend 实现
  ▼
[backend op]      _ascend/ops/qsa_select_paged_prefill.py
  ├─ 1. _validate_inputs：dtype/shape/stride/单调性
  ├─ 2. width = min(容量, 对齐到 64 列(max_seq_len/ratio))
  ├─ 3. 早退：width <= block_topk（全选，_fill_visible_indices）
  ├─ 4. chunk_rows = min(rows, logits 预算 / (width*4), topk workspace 上限)
  ├─ 5. 路由：dql=1 宽 bf16 → 复用 decode grouped；否则走 prefill score
  ├─ 6. owners：identity(=不建) / grouped(=不建) / 其余建一次
  ├─ 7. 每个 chunk：score kernel（per-row 或 16 行打包）→ top-k
  └─ 8. 写 block_indices（int32 [rows, k]，短的 -1）
```

prefill 的瓶颈和 decode 不同：decode 是"每条请求 88 页、页页都要读"，
prefill 是"**一条请求的行数很多**，如果不打包，同一页 K 会被读 `dql` 次"。
所以 prefill 的核心数字是"K 的复用倍数"。

---

## 1. 这个算子算的是什么

数学上和 decode 完全一样：

```
score[r, c] = ( Σ_h relu( q[r,h,:] · k[page(c), token(c), :] ) ) / sqrt(128)
```

差别只在布局与规模：

| | decode | prefill |
| --- | --- | --- |
| 行 | 一行一条请求（dql=1） | 一条请求 `dql` 行连续排列 |
| `query_start_loc` | 不用（`row // dql`） | `[requests+1]`，首项可以非 0 |
| 典型 dql | 1 | 1 / 4 / 16 / 64 |
| K 复用 | 无（每条请求自己的页） | **一页 K 服务同一请求的 16 行** |
| 输出 | `[rows, 512]` | 同 |

输入契约（来自 public wrapper 的 docstring）：

- `q`：`[tokens, H, D]`，H/D 由张量推断；
- `k_cache`：`[pages, page_size, 1, D]`；
- `query_start_loc`：`[requests+1]`，**首项可以非 0**（打包时常见）；
- `visible_blocks`：int32 `[tokens]`，单位是**逻辑列**，不是页；
- `block_indices`：连续 int32 `[tokens, token_topk/ratio]`，短行补 −1；
- 只有 logits workspace 受 `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` 限制（默认 512）。

---

## 2. 调用链与文件地图

| 文件 | 作用 |
| --- | --- |
| `src/flaggems_vllm/ops/qsa_select_paged_prefill.py` | 通用实现（含 `_validate_inputs`、dense 路径），Ascend 启动时被覆盖 |
| `src/flaggems_vllm/ops/__init__.py` | `from ...ops.qsa_select_paged_prefill import qsa_select_paged_prefill` |
| `src/flaggems_vllm/__init__.py` | `runtime.replace_customized_ops(globals())`：Ascend 上换成后端实现 |
| `src/flaggems_vllm/runtime/backend/_ascend/ops/qsa_select_paged_prefill.py` | 本分支的全部实现（1050 行） |

后端文件里只有 8 个顶层函数，读起来并不吓人：

```
_validate_inputs        契约校验（通用模块）→ (rows, block_topk)
_score_programs         40 = 20 核 × 2 波
_score_pad_heads        dot 的 M：max(4, next_pow2(heads))，910B 上为 4
_score_block_n          tile 宽度：192（可打包）/ 32（保守）
_would_group            能否用 16 行打包
_get_logits/_get_topk_workspace/_get_row_starts   workspace 缓存
_request_owners         owners kernel（非 identity、非 grouped 时才发）
_paged_score_910b       per-row kernel
_paged_score_group_910b 16 行打包 kernel
_score                  score 的 host 侧：选 kernel、算 grid、发 launch
qsa_select_paged_prefill 公共入口：校验 → 宽度 → chunk → 路由 → 循环
```

---

## 3. 执行逻辑 A：校验与 `width`

`_validate_inputs` 返回 `(rows, k)`，其中 `k = token_topk // compress_ratio`。
它检查的东西和 decode 类似（dtype、device、连续、`query_start_loc` 单调不减、
`block_indices` 连续），这里不重复。

真正的第一处 prefill 特有逻辑是 `width`：

```python
capacity = page_table.shape[1] * k_cache.shape[1]        # 88*192 = 16896
width = min(capacity, triton.cdiv(triton.cdiv(max_seq_len, compress_ratio), 64) * 64)
```

- `max_seq_len / compress_ratio` 是"有多少个压缩列"，再按 64 列向上取整；
- 再截到 page table 的容量（防止 max_seq_len 大于实际 cache）；
- **`width` 就是 logits 的列宽**，后面所有 workspace 都按它算。

### 早退：整批全选

```python
if width <= k:
    _fill_visible_indices[(rows,)](visible_blocks, block_indices, k, _FILL_BLOCK)
    return
```

和 decode 的 4.2 完全一样：`width <= 512` 时每个可见列都选中，不需要分数。
注意这里判断的是 **width**（全批统一），decode 判断的是 `columns`。

---

## 4. 执行逻辑 B：chunk 预算

旧代码把 chunk 切在 16/32 行，512 行的 batch 要发 ~80 次（score + top-k 各一次）。
现在的公式：

```python
budget_mb = int(os.environ.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512"))
chunk_rows = min(rows, max(1, budget_mb * 1024 * 1024 // (width * 4)))
chunk_rows = min(chunk_rows, max(1, _TOPK_WS_MAX_BYTES // _TOPK_WS_BYTES_PER_ROW))
```

代入部署形状（width=16896）：

```
logits 预算：512 MiB / (16896 × 4B) = 536,870,912 / 67,584 ≈ 7,943 行
topk 预算： 128 MiB / 20,480 B/行  = 134,217,728 / 20,480 ≈ 6,553 行
=> chunk_rows = 6,553，而常见 batch ≤ 2048 行 ⇒ 只有一个 chunk
```

一个 chunk 的 logits：`6553 × 16896 × 4B ≈ 442 MB`（在 512 MiB 预算内）。

为什么 top-k 的 128 MiB 上限更紧：`persistent_topk` 的 radix 路线按 workspace 容量
分批，而后面的 batch 不会自己加偏移（`optimizations/prefill/02` 的 bug），所以必须保证
"一次调用一个 batch"。

一个 chunk 的 logits 是 `[count, width]`，行 stride = width；每个 chunk 的行偏移是 `first`，
`block_indices[first:first+count]` 与它一一对应。

`_get_logits(rows, width, device, slack)` 按 `(stream, 2 的幂行桶, width, device)` 缓存这块 fp32；
`_get_topk_workspace` 与 `_get_row_starts` 则是 64 行桶、按 stream 隔离、受 512 MiB
总预算约束。logits 缓存的“预算判断 + 插入”在 `_LOGITS_LOCK` 内完成，两个 host 线程
不会同时通过检查把缓存撑破；
`slack=0` 是因为共享 top-k 自己会 pad。

---

## 5. 执行逻辑 C：三条路由

### 5.1 dql=1 的宽 bf16 → 复用 decode 的 grouped

```python
reuse_decode = (
    _QSA_REUSE_DECODE and max_query_len == 1 and q.dtype == torch.bfloat16
    and k == 512 and width >= 15360 and rows >= 8 and q.shape[1] <= 16
    and page_table.shape[0] == rows and page_table.dtype == torch.int32
    and page_table.shape[1] * k_cache.shape[1] <= 17280
    and q.is_contiguous() and k_cache.is_contiguous()
)
if reuse_decode:
    try:
        for first in range(0, rows, chunk_rows):
            _decode_op(q[first:first+count], k_cache, page_table[first:first+count],
                       visible_blocks[first:first+count], token_topk,
                       compress_ratio, 1, block_indices[first:first+count])
        return
    except Exception:
        warnings.warn(...); # 落到下面
```

为什么是 `max_query_len == 1`：这时每一行就是一条请求，`page_table.shape[0] == rows`，
和 decode 的入参一一对应。decode 的 grouped 已经把 top-k 藏进打分，正好治
prefill 最弱的"串行 top-k"。

> 本分支（`pr/qsa-prefill`）不带 decode 模块，所以这条路径会 `ImportError` 并打一条
> warning，然后走 prefill 自己的 score。实测代价：512×16896 bf16 从 1.059 掉到
> **0.833**（同一 CANN 基线）。这不是 bug，是"两个分支独立"的必然取舍，见
> `optimizations/prefill/06`。

### 5.2 否则：prefill score + top-k

```python
identity_owners = max_query_len == 1 and page_table.shape[0] == rows
grouped = chunk_rows >= rows and _would_group(...)
owners = None if (identity_owners or grouped) else _build_owners(...)
```

- **identity**：一行一条请求，`owner(row) == row`，owners kernel 直接不发；
- **grouped**：group kernel 只读 `query_start_loc`，不读 owners，所以也不建；
- 其余情况建一次 `[rows]` int32（`_request_owners` 一个 launch）。

### 5.3 每个 chunk 内的循环

```python
for first in range(0, rows, chunk_rows):
    _score(q, k_cache, page_table, query_start_loc, visible_blocks, chunk,
           offset=first, owners=owners, ..., topk=k)
    if count <= _QSA_SEGSORT_ROWS and _qsa_segsort_exact(width):
        _tle_top_k_with_ranges(...)          # ≤64 行：TLE 小流水线（2–3 次）
    elif _qsa_can_direct(count, width, k):
        _run_segsort_route(...)              # 大 chunk：3 次发射
    else:
        persistent_topk(...)                 # 兜底：4 次发射
```

---

## 6. 执行逻辑 D：`_score` 怎么选 kernel

`_score` 是 host 侧的"调度器"，它做四件事：

```python
block_n = _score_block_n(q, cache, table, width)     # 192 或 32
block_h = _score_pad_heads(index, q.shape[1])        # 4
programs = _score_programs(index)                    # 40
use_group = offset == 0 and _would_group(q, cache, table, width, rows,
                                         max_query_len, identity_owners)
```

- `offset == 0`：grouped kernel 假设 chunk 从打包数组的第 0 行开始（它自己按
  `query_start_loc` 遍历请求）；分块后的后续 chunk 走 per-row；
- `_would_group` 已经讲过：4 头、tile≥128、行数≥16、`max_query_len≥16`；
- 不打包且没有 owners 时，这里会自己建（`optimizations/prefill/02` 的"按需"）。

### 两种 grid

```python
# grouped：一条请求一个 program（grid0），小 batch 再把页流分 lane（grid1）
grid0 = min(programs, requests)
grid = (grid0, max(1, programs // grid0))

# per-row：一行一个 program
grid0 = min(programs, rows)
grid = (grid0, max(1, programs // grid0))
```

`programs=40` 是 20 个 cube 核 × 2 波：每个 program 的 DMA stall 可以跨波重叠，
比 20 快约 5%（`optimizations/prefill/01`）。

---

## 7. 执行逻辑 E：per-row kernel（dql 小、或不满足打包条件）

### 7.0 先看形状：两种 kernel 的 M/N 不是一回事

| | per-row kernel | 打包 kernel |
| --- | --- | --- |
| dot 的 M | `PAD_HEADS = 4`（head 数） | `GROUP_ROWS = 16`（行数） |
| dot 的 K | `head_dim = 128` | 同 |
| dot 的 N | `BLOCK_N = 192`（页宽） | 同 |
| 每页的输出 | `[4, 192]` → 求和成 `[192]` | 4 个 `[16, 192]` → 逐元素相加仍 `[16, 192]` |
| 写回 | 1 行 × 192 列（768 B） | 16 行 × 192 列（12 KiB） |
| K 读一次服务几行 | 1 | 16 |

两种 kernel 的**列坐标完全相同**（`c = page*192 + t`），差别只在"M 是谁"：
per-row 的 M 是 head，打包的 M 是行。这就是为什么打包能让 K 复用 16 次——
它把"16 个独立的 `[4,128]`"换成了"1 个 `[16,128]` × 4 个头"。

坐标和地址（更一般的推导见 [`shapes_and_layouts.md`](shapes_and_layouts.md)）：

```
打包 kernel 的 q 地址：q + global_row*512 + h*128 + d
其中 global_row = request 的起点 + 组内行号
K 地址：              k_cache + physical*24576 + t*128 + d
输出地址：            Out + global_row*width + c
```

注意 `Out` 的宽度是**这个 chunk 的 width**，行号是 chunk 内的局部行号；
`offset` 只影响 per-row kernel（`row = local_row + OFFSET`），打包 kernel 只在
`offset == 0` 的第一个 chunk 使用。

"两个 padding"别搞混：

- **M 方向的 16 行**：一条请求的行数不是 16 的倍数时，尾部走 per-row body；
- **N 方向的 192 列**：`BLOCK_N` 盖住一页，页宽以外没有死列（256 tile 时代才有）。

等价性见 `shapes_and_layouts.md` 的 7.7：dot 在 M 方向独立，逐行结果不变，
打包只改变"K 读几次"和"一次 store 多少行"。


结构和 decode 的 score kernel 几乎一样，但有三处 prefill 特征：

### 7.1 行 → 请求：owners 或 identity

```python
request = row if IDENTITY_OWNERS else tl.load(Owners + row)
```

decode 用 `row // dql`；prefill 的行是打包的，必须查表（或 identity）。

### 7.2 页循环 + block_ptr

```python
row_tiles = tl.cdiv(tl.minimum(visible, WIDTH), PAGE) * tiles_per_page
for tile in tl.range(lane_tile, row_tiles, tl.num_programs(1),
                     num_stages=STAGES, loop_unroll_factor=UNROLL):
    ...
    key_ptr = tl.make_block_ptr(
        base=K + safe_physical.to(tl.int64) * SK0,
        shape=(PAGE, 128), strides=(SK1, SK3),
        offsets=((tile % tiles_per_page) * BLOCK_N, 0),
        block_shape=(BLOCK_N, 128), order=(1, 0),
    )
    keys = tl.load(key_ptr, boundary_check=(0,), padding_option="zero")
```

- `make_block_ptr` 让 DMA 只吃一个 descriptor；在 prefill 上单独测到 8–9%
  （decode 上无效，因为那边 mask 是常量、地址本来便宜）；
- `boundary_check=(0,)` 补零，越界的行由 `live` 丢掉。

### 7.3 epilogue 与 store

```python
if WITH_SCALE:
    prod = tl.maximum(tl.dot(query, tl.trans(keys), out_dtype=tl.int32), 0).to(tl.float32)
    score = tl.sum(prod * qs[:, None], axis=0) * ks
else:
    prod = tl.dot(query, tl.trans(keys), out_dtype=tl.float32)
    score = tl.sum(libdevice.relu(prod), axis=0)
tl.store(Out + row * SO0 + columns * SO1, score, mask=live)
```

和 decode 同一套 relu/缩放形式。区别是 prefill 的 `Out` 是**本 chunk 的 logits**，
行号是 chunk 内的局部行号（`local_row`），列号是全局 `columns`。

---

## 8. 执行逻辑 F：16 行打包 kernel（prefill 的核心）

### 8.1 为什么打包

不打包时，一条 64 行的请求要读 64 次同一页 K：

```
不打包： 64 行 × 43 页 × 48 KiB ≈ 129 MiB
打包：   4 组(64/16) × 43 页 × 48 KiB ≈ 8.1 MiB      （K 的复用倍数 = 16）
```

而 MAC 数不变（16 行 q 本来就要算 16 次），所以**算术强度直接从 4 FLOP/B 提到 64 FLOP/B**：

```
每页每组的 MAC = 4 heads × 16 rows × 128 × 192 = 1,572,864
每页每组的 FLOP = 3,145,728
每页 K 字节 = 49,152
算术强度 = 3,145,728 / 49,152 = 64 FLOP/B（对比 per-row 的 4 FLOP/B）
```

### 8.2 代码：一次载入、4 个 dot、逐元素加

```python
for group in range(0, full):
    r0 = lo + group * GROUP_ROWS
    rows = r0 + rows_h
    vis = tl.load(Visible + rows)
    vmax = tl.max(vis, axis=0)
    if vmax > TOPK:
        q0 = tl.load(Q + rows[:, None] * SQ0 + 0 * SQ1 + dims[None, :] * SQ2)
        q1 = ...; q2 = ...; q3 = ...
        ...
        for tile in tl.range(lane_tile, row_tiles, ...):
            ... 载入一页 K ...
            prod = _relu_dot(q0, kt)
            prod += _relu_dot(q1, kt)
            prod += _relu_dot(q2, kt)
            prod += _relu_dot(q3, kt)
            tl.store(Out + rows[:, None] * SO0 + columns[None, :] * SO1,
                     prod, mask=live[None, :] & (columns[None, :] < vis[:, None]))
```

- 4 个 head 分别做 `[16,128] × [128,192]`，再**逐元素相加**；不把 head 轴塞进
  `[16,4,192]` 再 reduce（那个形式在这个后端会被标量化）；
- 一次 store 写 `[16, 192]` fp32（12 KiB），而不是 16 次 768 B；
- `vmax` 是组内最宽的行：只有整组都 `<= TOPK` 才跳过，窄行不能拖累宽行；
- 尾部（`rows % 16`）走 per-row 的 body，代码上就是第 7 节那段。

### 8.3 UB 预算（为什么是 16 行，不是 32）

```
q：4 heads × 16 rows × 128 × 2B       = 16 KiB
K：256 rows × 128 × 2B（旧 256 tile） = 64 KiB   （192 tile 时 48 KiB）
acc：16 × 256 × 4B                    = 16 KiB
dot 临时：                              ≈ 16 KiB
合计 ≈ 112 KiB（代码注释按 116 KiB 估算）/ 192 KiB
```

32 行时 q 和 acc 翻倍，直接超出 UB，所以 `GROUP_ROWS` 固定在 16。

### 8.4 实测（本分支，bf16，同进程，CANN 基线）

| 形状 | CANN | Gems | SpeedUp |
| --- | ---: | ---: | ---: |
| 1024 行（16×64），8192 列 | 1186.4 us | **944.6 us** | 1.256 |
| 512 行（8×64），16896 列 | 1073.2 us | **955.1 us** | 1.124 |
| 256 行（16×16），8192 列 | 365.9 us | **255.3 us** | 1.433 |
| 256 行（64×4），8192 列 | 372.3 us | 365.3 us | 1.019 |

对 1024 行的 case 反推：

```
K 字节（打包后） = 16 请求 × 4 组 × 43 页 × 48 KiB ≈ 129 MiB
FLOPs            = 2752 页组 × 3.15 MFLOP ≈ 8.65 GFLOP
944.6 us ⇒ ≈ 9.2 TFLOP/s、≈ 140 GB/s
```

9.2 TFLOP/s 离 cube 峰值很远，说明这个形状不是算力受限，而是 **UB/指令/同步** 受限；
这也解释了为什么 prefill 的后续优化都在"减少搬运次数和发射次数"，而不是"提高算力利用率"。

> dql=4 的 case 只有 1.02：4 行不满 16，打包不生效，走 per-row，和 decode 的单页路径一样。

---

## 9. 执行逻辑 G：top-k

**形状**：输入是 `[count, width]` 的 fp32（chunk 内的行），输出是 `[count, 512]` int32；
`row_starts` 是全 0、`row_ends` 是 `visible`（单位是列）。段按列切
（`segs = ceil(width/2048)`），候选写到 `(row*slots + g)*1024`，最后的 index 是列号。

prefill 的 top-k 与 decode 共用同一套共享算子，但有两点不同：

1. **入口按 chunk 的行数分档**：≤64 行走 TLE range 入口（`_tle_top_k_with_ranges`，
   2–3 次发射的小流水线）；更大的 chunk 直连 `_run_segsort_route`（3 次发射）；再不行走
   `persistent_topk`（4 次）。
2. **row_starts 是全 0 缓存**：

```python
def _get_row_starts(device, rows):
    """每行都从 0 开始选，零 buffer 按 (device, rows) 缓存。
    每次 torch.zeros 是一次发射（小 batch 137 us）。"""
```

`_tl_top_k_with_ranges` 需要 `row_starts` / `row_ends`：这里 `row_starts=0`、
`row_ends=visible_blocks`，所以 QSA 的"可见列"直接当 top-k 的范围，不用再算 ranges。

8 段宽度（`columns ≈ 32768`）必须走 `persistent_topk`：共享归并的第二层只有 7 路，
8 段会静默丢结果（`optimizations/prefill/04`）。

---

## 10. 数字总表

| 量 | 公式 | 值 |
| --- | --- | --- |
| `width` | `min(capacity, ceil(ceil(max_seq/ratio)/64)*64)` | 16896（部署） |
| `chunk_rows` | `min(rows, 512MiB/(width·4), 128MiB/20480)` | 6553 |
| 一个 chunk 的 logits | `chunk_rows × width × 4B` | 6553×16896×4 ≈ 442 MB |
| 每页 MAC（per-row） | `4×128×192` | 98,304 |
| 每页 MAC（打包，16 行） | `4×16×128×192` | 1,572,864 |
| 算术强度（per-row） | `2·MAC / 48KiB` | 4 FLOP/B |
| 算术强度（打包） | `2·MAC / 48KiB` | **64 FLOP/B** |
| K 复用倍数 | `GROUP_ROWS` | 16（64 行请求：64 次读 → 4 次读） |
| 打包 UB 占用 | q+K+acc+tmp | ≈112 KiB / 192 KiB |
| topk 兜底 workspace | `rows × 20,480B` | 512 行 = 10 MiB |
| 1024 行 case 的 K 流量 | 2752 页 × 48 KiB | ≈129 MiB |

测试依据：`tests/test_qsa_select_paged_prefill.py`（46 个数值用例 + grouped/chunk/owners
覆盖）；benchmark：`benchmark/test_qsa_select_paged_prefill.py` 的 18 个 case，对
`benchmark/qsa_cann_ascend_baseline.py`，同进程交替 A/B。

---

## 10.1 本分支实测汇总

18 个部署 case，kernel 模式，同一进程内与 CANN 基线交替（`pr/qsa-prefill` 上，
**不含** decode 模块，所以 dql=1 宽 bf16 走的是回退路径）：

| | 均值 SpeedUp |
| --- | ---: |
| bf16 | **1.377** |
| int8 | **1.457** |

独立 prefill 分支（没有 decode 模块）此前测得 bf16 1.305 / int8 1.449；差额集中在
128/256/512 × 16896 这几个 case（本分支 0.888/0.837/0.833，工作分支 1.147/1.127/1.059）。
int8 不受 grouped 影响（只支持 bf16），1.457 与之前的 1.418–1.449 在漂移范围内。

## 11. 优化点 → 代码位置

| 优化 | 代码 | 文档 |
| --- | --- | --- |
| chunk 预算 / 16 行打包 / block_ptr / 两波 | `qsa_select_paged_prefill`、`_paged_score_group_910b`、`_SCORE_WAVES` | `optimizations/prefill/01` |
| workspace / 行基址 / 跳过 owners 与全选行 | `_get_topk_workspace`、`row_base`、`_would_group` | `optimizations/prefill/02` |
| dot M 收窄 | `_score_pad_heads` | `optimizations/prefill/03` |
| 宽 chunk 直连 segsort | `_qsa_can_direct`、`_run_segsort_route` | `optimizations/prefill/04` |
| 页宽 192 | `_score_block_n` | `optimizations/prefill/05` |
| 复用 decode grouped | `reuse_decode` | `optimizations/prefill/06` |

---

## 12. 调试清单

| 症状 | 先查 |
| --- | --- |
| 打包路径没生效 | `max_query_len >= 16`？`q.shape[1] == 4`？`block_n >= 128`？`VLLM_QSA_NO_GROUP`？ |
| 只有部分请求结果为空 | `query_start_loc` 首项非 0 时 grouped 的 `row_base` rebase |
| 大 chunk 结果尾部是旧值 | `_get_topk_workspace` 是否按 rows 分配、chunk 是否超过 6553 |
| dql=1 宽 bf16 比预期慢 | 本分支没有 decode 模块 → `reuse_decode` 回退（正常）；工作分支上应看到 1.05+ |
| 输出列数不对 | `width` 的 64 列对齐、`visible_blocks` 的单位（列不是页） |

---

## 13. 读完之后你应该能回答

1. prefill 和 decode 的 K 复用为什么差 16 倍？在哪一行代码里体现？
2. 为什么 chunk 不是越大越好？两个上限分别来自谁？
3. 一条 64 行的请求在 grouped kernel 里被切成几个 tile？尾部怎么办？
4. 为什么 `make_block_ptr` 在 prefill 有 8–9%、在 decode 没有？
5. dql=1 时 prefill 为什么可以直接调 decode？（以及不装 decode 时会发生什么）
