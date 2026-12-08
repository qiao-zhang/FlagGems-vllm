# Decode 优化 1：页内 K 去掉 mask、宽 batch 分页 lane、更便宜的 epilogue

> 对应提交：`pr/qsa-decode` 的 `0f4c9b4`（基线 `c69d588` + 这一次）。
> 这是 decode 分支的第一个性能提交，同时做了三件互相独立的事，外加一批正确性加固。

**一句话结论**：decode 的每条"页"只做一次 `[4,128] × [128,192]` 的 dot，所以瓶颈不在算力，
而在**每页的 K 怎么搬进来、算完的那点结果怎么出去**。这个提交把搬入的 mask 去掉、把宽 batch
的页流分给多条 lane、并把每页的 epilogue 砍掉一半以上。

---

## 0. 先补概念：一次 decode 到底在算什么

设 `rows` 条请求、每条 `visible` 个页、页宽 192、每页 `[1,128]`：

```
一条 row 的工作 = visible 个 work item
一个 work item   = 读一页 K（192×128）→ dot 一次 → 得到一个 192 维 score 向量
```

- **work item 的并行度**：`grid[0] = min(rows, 20)`（20 个 cube 核），不够就再把一条
  row 的页流切成 `grid[1]` 条 **lane**（本提交叫 page lane）。
- **MTE2 / DMA**：K 从 HBM 搬到 UB 的搬运单元。一次搬一整块（descriptor）比搬
  "带逐元素谓词的块"便宜得多。
- **fixpipe / L0C**：cube 算完的结果从 L0C 出去要经过 fixpipe（`pre_relu`、反量化、格式转换
  都在这里做）。**fixpipe 的字节数只和 tile 的 M×N 有关**——这就是后面 `02` 篇收 M 的动机。

---

> **形状与内存（就地复习）**：`k_cache` 连续时 `stride = (24576, 128, 128, 1)`，一页
> `[192, 128]` = 48 KiB；tile 是 `[BLOCK_N, 128]`（N 是列/token）。
> `PAGE_SPAN = ceil(BLOCK_N / 192)`：256 时是 2，所以"无 mask"只对
> `physical <= num_pages - 2` 成立；192 时是 1，只有最后一个物理页需要 mask。
> 多读的 64 行列号落在 `c >= 192`，被 `live` 丢掉——只花字节，不改结果。

## 1. 改动 A：interior page 的 K 不再带 mask

### 改之前

```python
safe_page = tl.minimum(tl.maximum(physical_page, 0), num_pages - 1).to(tl.int64)
keys = tl.load(
    k_cache_ptr
    + safe_page * stride_cache_block
    + offs_p[:, None] * stride_cache_token
    + dims[None, :],
    mask=offs_p[:, None] < PAGE_SIZE,   # 每页都带谓词
    other=0.0,
)
```

`BLOCK_N = next_pow2(page_size) = 256`，而页只有 192 行，所以每个 tile 里有 64 行是
"为了凑 2 的幂"而补出来的死行。这段代码用 mask 把它们清零，代价是：

- 每个元素都要算谓词、选 `other`（标量/向量指令多一轮）；
- 搬运从"一个 descriptor"退化成"带逐 lane 谓词的搬入"。

### 改之后

```python
k_ptrs = (
    k_cache_ptr
    + safe_page * stride_cache_block
    + offs_p[:, None] * stride_cache_token
    + dims[None, :]
)
if INTERIOR_UNMASKED:
    if clamped_page <= num_pages - PAGE_SPAN:
        # 整块 tile 都落在 cache 内，一条 descriptor 搬完
        keys = tl.load(k_ptrs)
    else:
        keys = tl.load(k_ptrs, mask=offs_p[:, None] < PAGE_SIZE, other=0.0)
else:
    keys = tl.load(k_ptrs, mask=offs_p[:, None] < PAGE_SIZE, other=0.0)
```

只有**最后一个物理页**可能越界，所以只给它留 mask；中间页全部走无 mask 的单 descriptor。
多读出来的列由后面的 `live = (offs_p < PAGE) & (columns < visible)` 丢掉，**logits 不变**。

### 这笔账：省指令 vs 多搬字节

- 省下的：每页一次谓词计算 + 让 DMA 变成单 descriptor。
- 多花的：tile 从 192 行变 256 行，多搬 64×128×2B = **16 KiB/页**（bf16），相当于 K 字节的 +33%。

哪个赢取决于**这块 cache 会不会被重复读**：

| K pool（页数） | 2712 | 4096 | 6144 | 8192 | 16384 |
| --- | --- | --- | --- | --- | --- |
| 无 mask 相对有 mask | **+7%** | +6% | +2% | 持平 | **−4%** |

（910B、rows=512、page 192，同进程交替 A/B。）所以 host 侧加了闸门：

```python
interior_unmasked = (
    k_cache.is_contiguous()
    and tiles_per_page == 1
    and k_cache.shape[0] <= _INTERIOR_UNMASKED_MAX_PAGES  # 8192
)
```

生产 pool 远小于 8192，吃满收益；超大 cache 自动退回 masked（16384 页时 masked 快 5.1%）。

> 注意：这里 int8 被排除在外了（当时测 int8 +5~7%）。后来 epilogue 收窄（`02` 篇）之后
> 结论翻转，`03` 篇把它重新打开——这是"结构性改动后必须重扫开关"的典型例子。

---

## 2. 改动 B：一条 row 的页流切成多条 lane

### 改之前

```python
grid0 = min(rows, cores)
grid1 = max(1, cores // grid0)   # rows >= cores 时 grid1 == 1
grid = (grid0, grid1)
```

`rows >= 20` 之后，一条 row 由**一个** CTA 从头扫到尾。问题在于每条 row 的 `visible`
可以差 2 倍：快的 CTA 先干完，慢的 CTA 还在扫，batch 的尾巴由最慢那条决定。

### 改之后

```python
if rows >= cores and not is_int8:
    grid1 = 4          # 80 个 CTA 铺到 20 个 cube 核上
```

每条 row 的页流由 4 个 CTA 轮流取页（`lane_page = tl.program_id(1)`，
`for page in range(lane_page, pages, num_programs(1))`），一条 lane 的 DMA 正好覆盖
另一条 lane 的尾巴。

实测（转换前后的整 op）：rows=256 **−9.6%**，320 **−7.7%**，512 **−8.2%**，128 行以下中性。

> 4 条 lane 是当时的结论。`02` 篇在 M 收窄后重扫，bf16 最优变成 2 条、`06` 篇给 48–79 行
> 加了 3 条的特例。**lane 数和 epilogue 大小是耦合的**，这是本篇最值得记住的一点。

---

## 3. 改动 C：epilogue 从"整块 fp32 运算"变成"整数 relu + 一次缩放"

### int8 路径

改之前：

```python
prod = (
    tl.dot(qt, tl.trans(keys), out_dtype=tl.int32).to(tl.float32)
    * qs[:, None]      # [PAD_HEADS, 1]
    * ks[None, :]      # [1, BLOCK_N]
)
...
score = tl.sum(tl.maximum(prod, 0.0), axis=0) / score_divisor
```

对 `[16, 256]` 的 fp32 tile 做了两次广播乘（q_scale、k_scale），再做 max、求和、除法。

改之后：

```python
# relu 在精确的 int32 dot 上做：两个反量化 scale 都是正数，
# 所以 relu(qs*ks*dot) == qs*ks*relu(dot)
prod = tl.maximum(tl.dot(qt, tl.trans(keys), out_dtype=tl.int32), 0).to(tl.float32)
score = tl.sum(prod * qs[:, None], axis=0) * ks
```

三件事：

1. relu 作用在 int32 上（12/16 行是 0，更便宜）；
2. `k_scale` 从"每列乘一次整块 tile"变成"head 求和之后按列乘一次向量"——省掉一整块
   `[PAD_HEADS, BLOCK_N]` 的 fp32 乘；
3. `score / score_divisor` 改成 `score * inv_score_divisor`，倒数在 kernel 开头算一次，
   顺带把 bf16 路径的除法也去掉了。

### bf16 路径：为什么是 `libdevice.relu` 而不是 `tl.maximum`

```python
# 改前
score = tl.sum(tl.maximum(prod, 0.0), axis=0)
# 改后
score = tl.sum(libdevice.relu(prod), axis=0)
```

`tl.maximum(x, 0.0)` 会 lower 成 `maxnumf`：`vmax` + `vcmp/vsel` 的 NaN 修正，三条向量指令，
而且**挡掉了 fixpipe 的融合**；`libdevice.relu` 被后端识别成 L0C 出口 fixpipe 的 `pre_relu`，
等于免费。这个差异在 `07` 章"没落地的主意"里也出现过，是 Ascend 上很典型的"同一个语义、
两种 lowering"。

### 实测

int8，14 个形状、同一 CANN 基线（这是 M 还是 16 的时候测的，绝对值会比现在大）：

- kernel 模式均值 0.582 → **0.703**，每个形状 −15%…−24%；
- rows=512 2.36 → **1.89 ms**，rows=320 1.60 → **1.21 ms**；
- bf16 基本不动（0.566 → 0.567，在 ±3% kernel 噪声内）——bf16 的收益主要来自 relu 融合。

---

## 4. 同一次提交里的"顺手正确性"

这些不产生性能数字，但决定了上面的优化能不能安全地打开：

1. **TLE 的 8 段规则**（`_tle_topk_safe`）：共享 seg-sort 的第二层归并只装得下 7 路，
   `columns` 刚好切成 8 段时结果会**静默丢一部分**（32768 时 capture 只有 0.9978）。
   所以 8 段宽度一律走 `persistent_topk`。
2. **元数据 contract**：`k_cache` 的 head dim 必须等于 q；所有张量必须在同一 device；
   `block_indices.stride(0) == block_topk`（fill/top-k kernel 用 `row * block_topk` 寻址）。
   以前这些错会以越界读/写的形式出现，现在在 host 侧直接报错。
3. **device index 归一化**：`q.device.index` 在部分路径是 `None`，统一走
   `torch_device_fn.current_device()`，否则 `_score_programs` 会查错卡。
4. **删掉死分支**：`top_k_per_row_decode` 的回退分支永远不可达（TLE 整体被
   `_TLE_IMPORT_OK` 门控），删掉后 import 也少了。

---

## 5. 边界与坑

- **无 mask 载入只有三种情况成立**：cache 连续、`tiles_per_page == 1`、tile 不跨页。
  多 tile 的页（页宽 > `_SCORE_MAX_BLOCK_N`）和非连续 cache 必须保留 mask。
- **pool 大于 8192 页时不要无脑开**：那 33% 的额外字节会真的变成 HBM 带宽。
- **lane 数不是常数**：本提交的 4 lane 在 M 收窄后就被 2 lane 取代；写死之前先看
  `_SCORE_PAGE_LANES` 当前值。
- **`tl.maximum` 和 `libdevice.relu` 不等价于"只是写法不同"**：前者会引入 3 条向量指令并
  破坏 fixpipe 融合，后者不是。

---

## 6. 自己验证

```bash
# 页尾 / 单页 cache / 大 pool 的行为
pytest -q tests/test_qsa_select_paged_decode.py -k "page_tail or large_pool or page_split_grid"
# 路由：8 段宽度必须落到 persistent_topk
pytest -q tests/test_qsa_select_paged_decode.py -k "tle_topk_safe_geometry"
```

源码位置（`pr/qsa-decode`）：

- `_qsa_mqa_paged_score_page_kernel`：无 mask 载入、`PAGE_SPAN`、lane 循环；
- `qsa_select_paged_decode` 里的 `interior_unmasked` / `grid1` / `pad_heads`；
- `_tle_topk_safe`、`_select_topk`。
