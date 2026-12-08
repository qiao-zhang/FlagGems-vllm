# 通读 decode 算子：从一次调用到 512 个 index

> 这是 `pr/qsa-decode` 分支的**代码导读**。目标不是复述注释，而是让你能顺着一次真实的
> 调用把整条路径走完：host 校验 → 形状推导 → 路由 → score kernel → top-k → 输出。
> 每个数字（字节、MAC、内存）都给推导；每个性能结论都指向 `optimizations/decode/*`
> 里的实测来源。
>
> 前置：读过 `01`（算子在算什么）和 `02`（形状浪费）。第一次读可以跳过所有"为什么快"，
> 只跟执行流走一遍，第二遍再回来看数字。形状/步长/内存地图的通用部分见
> [`shapes_and_layouts.md`](shapes_and_layouts.md)。

---

## 0. 先看全貌：一次 decode 调用的时间线

```
调用方
  │  q, k_cache, page_table, visible_blocks, token_topk, compress_ratio, dql, block_indices
  ▼
[public wrapper]  ops/qsa_select_paged_decode.py      ← 契约校验（通用）
  │  运行时被 runtime.replace_customized_ops 换成 Ascend 实现
  ▼
[backend op]      _ascend/ops/qsa_select_paged_decode.py
  ├─ 1. 参数校验（dtype/device/stride/shape 契约）
  ├─ 2. 形状推导：rows / requests / columns / block_topk / block_d
  ├─ 3. 两条早退：rows==0；columns <= block_topk（全选）
  ├─ 4. 准备：logits workspace、topk workspace、sort 几何、grouped 几何
  ├─ 5. 发射 score kernel（逐页）或 grouped kernel（融合选择）
  ├─ 6. 发射 top-k（seg-sort no-pad / persistent）
  └─ 7. 写 block_indices（int32 [rows, block_topk]，短的用 -1 填充）
```

读代码时建议一直带着一个问题：**"这一行在等什么？"**
decode 的瓶颈几乎全在"等 K 搬进来"和"等结果出去（fixpipe）"，而不是乘加。

---

## 1. 这个算子算的是什么

输入（Ascend 生产配置）：

| 名字 | 形状 | 含义 |
| --- | --- | --- |
| `q` | `[rows, 4, 128]` | 每行一条 query（decode 时 `rows = 请求数 × decode_query_len`） |
| `k_cache` | `[pages, 192, 1, 128]` | 压缩后的 paged K cache，一页 192 个 token 的压缩块 |
| `page_table` | `[requests, 88]` | 逻辑页 → 物理页 |
| `visible_blocks` | `[rows]` | 这一行能看到前多少个**逻辑列**（列 = 压缩块） |
| `token_topk=2048`, `compress_ratio=4` | | `block_topk = 2048/4 = 512` |
| `block_indices` | `[rows, 512]` | 输出：被选中的逻辑列号，短的补 −1 |

打分公式（`D=128`）：

```
score[r, c] = ( Σ_h relu( q[r,h,:] · k[page(c), token(c), :] ) ) / sqrt(D)
```

- 求和只对可见的 head（4 个），`relu` 在点积之后；
- 分母 `sqrt(D) = 11.3137`，kernel 里预先算成 `inv_score_divisor = 1/11.3137`；
- 然后对 `c < visible[r]` 的列做 top-`block_topk`；`c >= visible[r]` 视为 −∞。

int8 变体：`dot` 直接出 int32（精确），
`score = (Σ_h relu(dot_int32) * q_scale[r,h]) * k_scale[page] / sqrt(D)`。

> 注意输出的是**逻辑列号**，不是物理页号；top-k 完全在 logits 的地址空间里做。

---

## 2. 第一层：public wrapper 与 dispatch

`flaggems_vllm.qsa_select_paged_decode` 在 `ops/qsa_select_paged_decode.py` 里定义了一份
**通用实现**（带 eager 路径，给没有 Ascend kernel 的后端用），同时 `flaggems_vllm/__init__.py`
在 import 时做了替换：

```python
device = runtime.device.name
vendor_name = runtime.device.vendor_name
runtime.replace_customized_ops(globals())   # 用后端实现覆盖同名符号
```

所以一旦跑在 Ascend 上，`flaggems_vllm.qsa_select_paged_decode` 指向的就是
`runtime/backend/_ascend/ops/qsa_select_paged_decode.py` 里的函数。**两个文件的签名完全一样**
——这是"不改外部接口"的约束。

通用文件里还有两样 Ascend 会用到的东西：

- `_MAX_BLOCK_TOPK = 4096`：契约允许的最大 `block_topk`；
- `_get_logits(rows, columns, device, slack)`：fp32 logits 的**缓存 workspace**（见第 5 节）。

---

## 2.5 编译窗口：`_pipelined_compile()`

Ascend 实现里所有 kernel 的编译/发射都包在

```python
with torch_device_fn.device(q.device), _pipelined_compile():
```

里。它只做一件事：在自己的窗口内 `pop` 掉 `TRITON_ALL_BLOCKS_PARALLEL`，退出时恢复。

为什么需要：`flag_gems` 在 import 时把这个变量置 1，Ascend 后端在该模式下"所有 block
并行调度"、放弃多级流水；而第 6 节的页循环正靠流水把"下一页 K 的 DMA"和"当前页的 dot"
叠起来。变量是否还留着取决于**进程的 import 顺序**（`deep_gemm_fp8_o_proj` 会在模块级
顺手 pop 一次），所以换一个 base 就可能从 329 µs 变 384 µs。把窗口收窄到我们自己，
行为就与 import 顺序无关，也不影响其它算子（`09.10`、`optimizations/decode/07`）。

---

## 3. 执行逻辑 A：host 校验与形状推导

### 3.1 校验（按代码顺序）

```python
if q.dtype != k_cache.dtype: ...
if q.dtype not in (torch.bfloat16, torch.int8): ...
is_int8 = q.dtype == torch.int8
if (q_scale is None) != (k_scale is None): ...
if is_int8 != (q_scale is not None and k_scale is not None): ...
```

接着是形状/布局：

```python
if k_cache.shape[3] != q.shape[2]: ...              # head_dim 必须一致
if any(t.device != q.device for t in (k_cache, page_table, visible_blocks, block_indices)): ...
if page_table.dtype != torch.int32: ...
if block_indices.dtype != torch.int32: ...
if q.stride(-1) != 1 or k_cache.stride(-1) != 1 or ...: ...
if block_indices.stride(0) != block_topk: ...       # 行必须紧挨着
```

为什么要这么严：

- kernel 里所有地址都是 `base + row*stride` 手算的；`block_indices` 的行 stride 不等于
  `block_topk` 时，top-k 的 `row * block_topk` 寻址会写错行——这是"静默写坏"级别的问题；
- `page_table` 的越界值在 kernel 里会被 clamp 成 `page 0` 并靠 `live` 丢掉，但那属于
  **out of contract**，host 侧只能保证形状/类型对。

然后是语义约束：

```python
if compress_ratio <= 0 or token_topk % compress_ratio != 0: ...
block_topk = token_topk // compress_ratio
if block_topk < 1 or block_topk > _MAX_BLOCK_TOPK: ...
rows = q.shape[0]
if decode_query_len <= 0 or rows % decode_query_len != 0: ...
num_requests = rows // decode_query_len
if page_table.shape[0] != num_requests: ...
```

### 3.2 形状推导

```python
columns = page_table.shape[1] * k_cache.shape[1]     # 88 * 192 = 16896
block_d = max(16, triton.next_power_of_2(head_dim))  # 128
if q.shape[1] > _SCORE_MAX_HEADS or head_dim != block_d: ...
```

- `columns` 是**逻辑列数**，也就是 logits 的宽度；
- `block_d=128` 是 dot 的 K 维，必须正好是 2 的幂（dot 不做 K 维 mask）；
- `_SCORE_MAX_HEADS=16` 是 M 的上限。

这一段的输出就四个数：`rows`、`num_requests`、`columns`、`block_topk`。
后面的所有决策都只依赖它们和 dtype/page_size。

---

## 4. 执行逻辑 B：两条早退路径

### 4.1 `rows == 0`

直接 `return`，不发射任何 kernel。

### 4.2 整批全选：`columns <= block_topk`

```python
if columns <= block_topk:
    # 每个可见列都会被选中，答案与分数无关
    _fill_visible_indices[(rows,)](visible_blocks, block_indices,
                                   TOPK=block_topk, BLOCK=_FILL_BLOCK)
    return
```

kernel 只有 10 行：

```python
row = tl.program_id(0)
n = tl.load(visible_blocks_ptr + row)
lane = tl.arange(0, BLOCK)
out_row = out_ptr + row * TOPK
for c in tl.static_range(0, (TOPK + BLOCK - 1) // BLOCK):
    pos = c * BLOCK + lane
    tl.store(out_row + pos, pos, mask=pos < n)
    tl.store(out_row + pos, -1, mask=(pos >= n) & (pos < TOPK))
```

`rows` 个 program，每个写 512 个 int32 = 2 KiB，整批不到 1 MB。这是短上下文
（`columns <= 512`）的常见情形：**一次 score 都不做**。

> 混合情形（一部分行全选、一部分不全选）不是整批早退，而是在 score kernel 里按行跳过
> （见 6.2 的 `if visible > block_topk`）。

---

## 5. 执行逻辑 C：workspace 与路由决策

### 5.1 logits

```python
logits = _get_logits(rows, columns, q.device, slack)
```

`_get_logits` 现在在 Ascend 文件里（通用缓存是 device 级的，跨 stream 会共享），按
**(stream, 64 行桶, columns, slack, device)** 缓存一块 fp32（行数每步都在变，按精确行数
做 key 会几乎每步重新分配）：

- 视图大小：`rows * columns * 4` 字节；512 行、16896 列 = **33.0 MiB**（实际分配按行桶，可能略大）；
- `slack`：给 seg-sort 的尾部读留的余量，通常是一段（2048 列）；没有 slack 时排序会越界；
- 为什么是 fp32：top-k 需要稳定的比较；bf16 的 8 位尾数在 16896 个候选里会产生大量并列。

### 5.2 top-k workspace

```python
_get_topk_workspace(logits.device, rows)   # 64 行桶 + stream key
```

persistent_topk 的 radix 路线按 workspace 容量分批，**后续 batch 不会自己加偏移**，
所以按 `20480 B/行` 一次性分配（512 行 = 10 MiB），保证一次调用只走一个 batch。
所有 scratch 都带当前 stream 的 key：两个 stream 不会拿到同一块 buffer；淘汰只在本
stream 内进行，预算用满时返回不缓存的临时 buffer，缓存保留量不会超过 512 MiB。
注意这个 workspace 只在 fallback 时才用；主路径（seg-sort）用的是另一块 `props`。

### 5.3 top-k 几何

```python
sort_geom = _segsort_geometry(rows, columns, block_topk) if _TLE_TOPK_ENABLED and dql == 1 else None
```

`_segsort_geometry` 决定能不能走共享 seg-sort：

```python
if topk != 512 or not _tle_topk_safe(columns): return None
seg_len = SEGSORT_SEG if columns <= 8 * SEGSORT_SEG else 2 * SEGSORT_SEG
segs = cdiv(columns, seg_len)
if segs > 7: return None
slots = segs + (1 if segs > 4 else 0)
if rows * slots * 2 * topk * 4 > 96 MiB: return None
```

`_tle_topk_safe` 是同一套规则：≤7 段才精确（8 段会静默丢结果，见 `optimizations/decode/01`）。

### 5.4 grouped 几何

```python
geometry = _grouped_geometry(rows, columns, k_cache.shape[1], tiles_per_page,
                             block_topk, is_int8, k_cache.is_contiguous())
```

命中条件（全部满足才返回 `(gp, seg, group_cols, groups, slots)`）：

- 不是 int8；`block_topk == 512`；`rows >= _grouped_min_rows()`；
- `tiles_per_page == 1` 且 cache 连续；
- `gp = 2048 // page_size = 10`，`group_cols = 1920`，`groups = ceil(16896/1920) = 9`，
  且 8 ≤ groups ≤ 9。

不满足就退回逐页路径。**注意这两个几何是互斥的**：grouped 走自己的 merge，不再调 top-k。

---

## 6. 执行逻辑 D：逐页 score kernel

### 6.0 先看形状：这一步每个东西长什么样

读 kernel 之前先把形状写在纸上（更一般的坐标/步长/内存地图见
[`shapes_and_layouts.md`](shapes_and_layouts.md)）：

| 名字 | 形状 | 谁的第几维 |
| --- | --- | --- |
| `q` | `[rows, 4, 128]` | 行 / head / dim |
| `qt` | `[4, 128]` | dot 的 M=4、K=128 |
| `keys` | `[192, 128]` | 一页的 192 个 token × dim |
| `keys.T` | `[128, 192]` | dot 的 B：K=128、N=192 |
| `prod` | `[4, 192]` | 每页每 head 的乘积 |
| `score` | `[192]` | 按 head 求和后的页内分数 |
| logits 行 | `[16896]` | 页与页在列方向上相邻 |
| `block_indices` 行 | `[512]` | 逻辑列号 |

地址都手算（`q` 连续时 `stride = (512, 128, 1)`）：

```
qt[h, d]      = q + row*512 + h*128 + d
keys[t, d]    = k_cache + physical*24576 + t*128 + d
score[c]      -> logits + row*columns + c
```

**尺寸是怎么定的**：`M` 只补到真实 head 数（`PAD_HEADS=4`），`N` 用页宽（192），
`K` 是 `head_dim=128`。这三句话分别对应 `optimizations/decode/02`、`06` 和"必须先连续"。

```python
# dot 的两种写法，数学上完全一样：
prod = tl.dot(qt, tl.trans(keys))            # [4,128] x [128,192] -> [4,192]
# 等价于把 4 个 head 分别做 dot 再拼起来；trans 不搬数据，只改变 cube 读 L1 的顺序
```


### 6.1 发射前：grid 与参数

```python
page_size = k_cache.shape[1]
block_n = page_size if page_size % 16 == 0 else next_pow2(page_size)   # 192
block_n = min(_SCORE_MAX_BLOCK_N, max(128, block_n))
tiles_per_page = triton.cdiv(page_size, block_n)     # 1
one_page_tile = block_n == page_size
interior_unmasked = ...                              # 见 6.5
pad_heads = _score_pad_heads(index, q.shape[1])      # 4（910B）
cores = _score_programs(index)                       # 20
grid0 = min(rows, cores)
lanes = _SCORE_PAGE_LANES                             # 2
if not is_int8 and cores <= rows < _GROUPED_MIN_ROWS: lanes = _SCORE_MID_LANES   # 3
if is_int8 and rows >= 256: lanes = 1
grid1 = lanes if rows >= cores else max(1, min(8, cores // grid0))
grid = (grid0, grid1)
```

- `rows >= 20` 时，`grid0=20`，每条 row 的页流再切 `grid1` 条 lane；
- `rows < 20` 时，`grid0=rows`，`grid1 = 20//rows`（最多 8 条）——一行 decode 也要铺满核。

kernel 参数里所有 stride 都是显式传的（`stride_q_row`、`stride_q_head`、...），
因为 Triton kernel 不能从张量自动拿 stride。

### 6.2 行循环与"全选行"跳过

```python
for row in range(tl.program_id(0), num_rows, tl.num_programs(0)):
    visible = tl.load(visible_blocks_ptr + row)
    if visible > block_topk:
        request = row // decode_query_len
        qt = tl.load(q_ptr + row * stride_q_row + heads[:, None] * stride_q_head
                     + dims[None, :], mask=heads[:, None] < NUM_HEADS, other=0.0)
```

- 行是**持久循环**：一个 CTA 处理多行（stride = grid0），避免行数超过核数时再开一轮；
- `visible <= block_topk` 的行整行跳过：top-k 的 trivial 分支会直接输出 `0..visible-1`，
  根本不需要 score。跳过的行 logits 保留旧值——所有消费者都是长度感知的。

### 6.3 页循环：只扫可见页

```python
vis = tl.minimum(visible, columns)
num_tiles = tl.cdiv(vis, PAGE_SIZE) * TILES_PER_PAGE
for tile in tl.range(lane_page, num_tiles, page_stride, loop_unroll_factor=UNROLL):
    page = tile // TILES_PER_PAGE
    offs_p = (tile % TILES_PER_PAGE) * BLOCK_N + offs
    cols = page * PAGE_SIZE + offs_p
```

- 页数是 `ceil(visible/192)`，不是 `columns/192`：不可见页完全不扫，省掉 DMA 和 mask；
- `page_stride = num_programs(1)` 就是 lane 数：第 0 条 lane 扫 0,2,4…，第 1 条扫 1,3,5…
- `loop_unroll_factor=UNROLL`（bf16=4 / int8=16）让编译器把下一页的 DMA 提前发。

### 6.4 物理页、clamp 与 `live`

```python
physical_page = tl.load(page_table_ptr + request * stride_table_req + page)
clamped_page = tl.minimum(tl.maximum(physical_page, 0), num_pages - 1)
live = ((cols < vis) & (offs_p < PAGE_SIZE) & (clamped_page == physical_page))
```

`live` 一个 mask 干了三件事：

1. 丢掉 `cols >= visible` 的尾列；
2. 丢掉 `BLOCK_N` 里超出页宽的列（192 时没有）；
3. 丢掉 page_table 越界的页（clamp 改写了值，所以 `clamped != physical`）。

用"clamp 是否是恒等"同时判断上下界，比两次比较便宜，而且保证越界读不会发生。

### 6.5 K 载入：一条 descriptor，还是有 mask

```python
k_ptrs = (k_cache_ptr + safe_page * stride_cache_block
          + offs_p[:, None] * stride_cache_token + dims[None, :])
if INTERIOR_UNMASKED and clamped_page <= num_pages - PAGE_SPAN:
    keys = tl.load(k_ptrs)                      # 单 descriptor，无谓词
else:
    keys = tl.load(k_ptrs, mask=offs_p[:, None] < PAGE_SIZE, other=0.0)
```

- `PAGE_SPAN = ceil(BLOCK_N / PAGE_SIZE)`：tile 可能跨几个物理页；
- 只有最后 `PAGE_SPAN` 个页可能读越界，其余走无 mask；
- 192 tile 时 `PAGE_SPAN=1`，无 mask 读的字节和有 mask 一样，所以 int8 也开（大 pool 也开）。

### 6.6 dot 与 epilogue

```python
if WITH_SCALE:                                   # int8
    ks = tl.load(k_scale_ptr + safe_page * stride_kscale_block + offs_p,
                 mask=offs_p < PAGE_SIZE, other=0.0).to(tl.float32)
    prod = tl.maximum(tl.dot(qt, tl.trans(keys), out_dtype=tl.int32), 0).to(tl.float32)
    score = tl.sum(prod * qs[:, None], axis=0) * ks
else:                                            # bf16
    prod = tl.dot(qt, tl.trans(keys), out_dtype=tl.float32)
    score = tl.sum(libdevice.relu(prod), axis=0)
tl.store(logits_ptr + row * stride_logits_row + cols, score * inv_score_divisor, mask=live)
```

逐行解释：

- `qt` 是 `[PAD_HEADS=4, 128]`，`keys` 是 `[192, 128]`，`tl.trans(keys)` 是 `[128, 192]`；
  `dot` 出 `[4, 192]`；
- bf16 的 `libdevice.relu` 被折进 fixpipe 的 `pre_relu`；`tl.maximum` 会多三条向量指令；
- int8 的 relu 在 int32 上做（精确），然后按 head 乘 `q_scale`、求和、按列乘 `k_scale`；
- 最后乘一次 `1/sqrt(128)`，不用除法。

### 6.7 这一段的字节/算力账

一眼就能看出谁在限制：

| 每页 | 数值 |
| --- | --- |
| MACs | `4 heads × 128 × 192 = 98,304` |
| FLOPs | `196,608` |
| K 字节（bf16） | `192 × 128 × 2 = 49,152 B = 48 KiB` |
| 算术强度 | `196,608 / 49,152 = 4 FLOP/B` |

910B 的 cube:HBM 比值是**上百 FLOP/B** 的量级，4 FLOP/B 意味着**只靠搬 K 就到不了算力上限**。
用实测反推（512 行、visible 在 8192–16896 之间均匀取，均值 ~65 页）：

```
页数 × 行数 ≈ 65 × 512 = 33,280 页
K 字节 ≈ 33,280 × 48 KiB ≈ 1.6 GB
score 时间 ≈ 0.95 ms（guide 00 的拆分）
⇒ 隐含带宽 ≈ 1.6 GB / 0.95 ms ≈ 1.7 TB/s（与 910B HBM 峰值同量级）
```

这就解释了两件事：

1. 为什么"少读 33% 的死列"（256→192）能直接变成时间——它省的是**字节**；
2. 为什么 int8 的优化重点不在字节（字节减半之后反而暴露固定开销），而在 epilogue 和 lane。

---

## 7. 执行逻辑 E：grouped（bf16 宽 batch 的默认路径）

逐页 kernel 的问题是"每页一次 cube↔vector 握手"，而且 top-k 只能等所有分数写完。
grouped 把 10 页打成一个 2048 列的组（`[4, 2048]` 乘积 → `[2048]` 分数 → `2×512` 候选，见 `shapes_and_layouts.md` 的 4.2）：

```python
for g in tl.static_range(0, GROUPS):           # 9 组
    if g % GSPLIT == tl.program_id(1):        # 2 条组 lane
        for i in tl.range(0, n_here, loop_unroll_factor=UNROLL):
            ...读一页 K、dot、relu...
            tl.store(w_ptr + ((row * WS_SLOTS + g) * PAD_HEADS + heads[:, None]) * SEG + off,
                     prod, mask=...)
        if MANUAL_SYNC:
            al.sync_block_set("cube", "vector", 1 + g, ...)
            al.sync_block_wait("cube", "vector", 1 + g, ...)
        x = tl.load(w_ptr + ...)              # 读回本组乘积
        score = tl.sum(x, axis=0)
        proposals = tle.dsa.ascend.raw("sort_1d_pack", score * inv_score_divisor, ...)
        tl.store(props_ptr + (row * SLOTS + g) * 2 * TOPK + oo, proposals)
```

要点：

- **存的是 relu 后的乘积**，不是分数：`[4, 2048]` fp32 一组 = 32 KiB/行/组（bf16 模式 16 KiB，但多一次舍入；`test_ascend_decode_grouped_fp32_keeps_near_tie_order` 用构造反例钉住这点）；
- 排序在 vector 侧做，与下一组的 dot 重叠；同步事件 id 是 `1+g`，`g` 必须是编译期常量；
- 每组产出 `TOPK` 个"打包的 value/index 对"（`2*TOPK` 个 fp32），存进 props；
- 9 组的候选由 merge kernel 合并：先 4 路一对（0-3、4-7），再 2–3 路 final；
  8 组时第 8 组已经在 `got_b` 里，不能再当第三路（`optimizations/decode/05` 的 bug）。

workspace 大小（`_get_grouped_ws`）：

```
rows × groups × pad_heads × seg × 2B
= 512 × 9 × 4 × 2048 × 4 = 150,994,944 B = 144 MiB（bf16 模式 72 MiB）
```

props（`SLOTS = groups + 2 = 11`，最后两槽给归并暂存）：

```
rows × slots × 2·TOPK × 4B = 512 × 11 × 1024 × 4 = 22 MiB
```

> 这就是为什么 grouped 只对宽 batch 开：几十 MiB 的 workspace 对 8 行是浪费。

---

## 8. 执行逻辑 F：top-k

### 8.0 形状（一句话）

top-k 的输入是 `[rows, columns]` fp32（行 stride = columns），输出是 `[rows, 512]` int32
（行 stride 必须正好 512）；`block_indices[r, j]` 存的是**列号** `c`，短行补 −1。
列号到内存的映射始终是 `logits + r*columns + c`，与 `c = page*192 + t` 无关——
页只在打分阶段用。

### 8.1 走哪条

```python
def _select_topk(..., geometry=None):
    if _TLE_TOPK_ENABLED and dql == 1 and columns not in _TLE_TOPK_BAD_VOCAB and geometry:
        try:
            _run_segsort_nopad(...)      # 2 次发射
            return
        except:
            _TLE_TOPK_BAD_VOCAB.add(columns)   # 该宽度改用 persistent
            ...
    persistent_topk(...)                 # 4 次发射的兜底
```

`_run_segsort_nopad` 做两件事：

1. `_ascend_topk_seg_sort_kernel[(rows * segs,)]`：每段一个 program，就地排序；
   传 `pad_rows=0` 和一个 1 元素的 dummy，**省掉 pad kernel**；
2. `_ascend_topk_seg_merge_kernel[(rows,)]`：每行把 9 段归并成 512 个 index。

"就地"依赖两点：logits 后面留了一段 slack；`row_starts` 全 0（每个行都从 0 开始选）。

### 8.2 结果写回

`block_indices` 是 `[rows, 512]` int32。短行（`visible < 512`）在 kernel 里写
`0..visible-1`，其余写 −1（merge 里有专门的 `row_len <= TOPK` 分支）。

---

## 9. 数字总表（把这篇用到的数一次列清）

| 量 | 公式 | 值 |
| --- | --- | --- |
| `columns` | `page_table.shape[1] × page_size` | 88 × 192 = 16896 |
| `block_topk` | `token_topk / compress_ratio` | 2048 / 4 = 512 |
| logits | `rows × columns × 4B` | 512 × 16896 × 4 = 33.0 MiB |
| 每页 MAC | `heads × D × page` | 4 × 128 × 192 = 98,304 |
| 每页 K 字节（bf16） | `page × D × 2` | 192 × 128 × 2 = 48 KiB |
| 每页算术强度 | `2·MAC / bytes` | 4 FLOP/B |
| grouped workspace | `rows × groups × pad_heads × seg × 4` | 512×9×4×2048×4 = 144 MiB |
| grouped props | `rows × slots × 2·topk × 4`（slots=11） | 512×11×1024×4 = 22 MiB |
| topk 兜底 workspace | `rows × 20480 B` | 512 × 20 KiB = 10 MiB |
| 每页输出（logits） | `page × 4B` | 192 × 4 = 768 B |
| 隐含 K 带宽（512 行） | `≈33k 页 × 48 KiB / 0.95 ms` | ≈1.7 TB/s |

测试依据：`tests/test_qsa_select_paged_decode.py`（accuracy / grouped / page_tail /
large_pool / tle_topk_safe_geometry）；benchmark：`benchmark/test_qsa_select_paged_decode.py`
对 `benchmark/qsa_cann_ascend_baseline.py`，同进程交替 A/B。

---

## 9.1 本分支实测汇总

14 个部署形状，kernel 模式，同一进程内与 CANN 基线交替（`pr/qsa-decode` 上，
带共享 top-k 的已落地改动）：

| | 均值 SpeedUp |
| --- | ---: |
| bf16 | **0.986** |
| int8 | **1.004** |

同一代码的两次完整运行给出 bf16 0.986–1.008、int8 0.999–1.004（跨进程漂移）；fp32 grouped workspace 在 512 行上比 bf16 慢约 7%，换来的是逐位精确的分数；bf16 可显式开回（`FLAGGEMS_QSA_GROUPED_WS=bf16`）。
完整工作分支的其他改动与这里一致；两分支代码逐文件相同。两个数在共享机器
±5% 的漂移内，说明 decode 分支的代码与工作分支等价（逐文件 diff 为空，只有注册表按算子切分）。
分形状的明细见 `optimizations/decode/*` 各篇引用的 A/B。

## 10. 优化点 → 代码位置对照

| 优化 | 代码 | 文档 |
| --- | --- | --- |
| 无 mask 载入 / 页 lane / epilogue | `_qsa_mqa_paged_score_page_kernel` | `optimizations/decode/01` |
| dot M 收窄 / unroll / stages / lane 重调 | `_score_pad_heads`、launch 段 | `optimizations/decode/02` |
| int8 载入 / 单 lane / seg-sort 直连 | `interior_unmasked`、`_segsort_geometry`、`_select_topk` | `optimizations/decode/03` |
| grouped 融合 + 手工同步 + 融合归并 | `_qsa_grouped_*` | `optimizations/decode/04` |
| 组 lane / 8 组归并修复 / 阈值 8 | `_grouped_gsplit`、merge | `optimizations/decode/05` |
| 192 tile / int8 重调 / 大 pool | `block_n`、`one_page_tile` | `optimizations/decode/06` |

---

## 11. 怎么调试（按症状查）

| 症状 | 先看 |
| --- | --- |
| 结果整体错位/全 −1 | `block_indices.stride(0)`、`columns <= block_topk` 的早退、`visible` 单位（列不是页） |
| 只有 8 组宽度错 | `_grouped_geometry` 的 groups、merge 的 `N_REST` |
| 性能像"没走 grouped" | `FLAGGEMS_ASCEND_QSA_GROUPED_SYNC`、`block_topk != 512`、`rows < 8`、int8 |
| 性能像"没走 seg-sort" | `_TLE_TOPK_BAD_VOCAB`（一次编译失败会永久禁用该宽度）、`segs > 7`、props 超 96 MiB |
| 分数对、index 对、但很慢 | 先确认 top-k 路由（route 打印/环境变量 `FLAGGEMS_ASCEND_QSA_TOPK=persistent` 对照） |

一个实用的检查：把 `FLAGGEMS_ASCEND_QSA_GROUPED_SYNC=0` 和
`FLAGGEMS_ASCEND_QSA_TOPK=persistent` 各跑一遍，如果时间几乎不变，说明你以为走的路
其实没走——这正是 `09` 章"route validity"那条教训。
