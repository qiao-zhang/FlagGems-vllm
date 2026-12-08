# 形状、分块与内存：QSA 的坐标系统

> 这是 `walkthrough/decode.md` 和 `walkthrough/prefill.md` 的"共同底座"。
> 如果你曾经被这些问题卡住——
> "`visible_blocks` 的单位到底是页还是列？"、"`block_indices` 为什么不是物理页号？"、
> "`BLOCK_N=192` 和 `PAD_HEADS=4` 分别补的是哪个维度？"、"为什么 16 行打包还能保证结果不变？"、
> "grouped 把 9 个组的候选合起来，凭什么等于全局 top-k？"——
> 这一篇就是为了把它们一次讲透。
>
> 读法：先看第 1–5 节建立坐标和内存的直觉，第 6 节手算一个 8 列的小例子，第 7 节是
> 等价性证明（每个都对应代码里的一行），第 8 节把这些形状变化换算成字节和实测收益。
>
> 这套内容会以"就地复习"的小框重复出现在 `00`–`10`、`optimizations/*` 和两篇
> walkthrough 里——**重复是故意的**：在不同上下文里再看到一次，比回头翻这一篇更有效。

---

## 1. 四个坐标系统（混淆的根源）

QSA 里同时存在四种"第几"：

| 坐标 | 范围 | 谁在用 |
| --- | --- | --- |
| **行 row** | `0 .. rows-1` | `q`、`logits`、`block_indices` 的第一维 |
| **请求 request** | `0 .. num_requests-1` | `page_table` / `query_start_loc` 的第一维 |
| **逻辑列 column** `c` | `0 .. columns-1` | 分数、top-k、`block_indices` 里的值 |
| **逻辑页 page** `p` | `0 .. pages-1` | `page_table` 的第二维 |
| **页内 token** `t` | `0 .. page_size-1` | `k_cache` 的第二维 |
| **物理页 physical** | `0 .. num_pages-1` | `k_cache` 的第一维 |

它们的关系只有三条公式：

```
columns   = pages * page_size                 # 16896 = 88 * 192
p         = c // page_size                    # 逻辑列 -> 逻辑页
t         = c %  page_size                    # 逻辑列 -> 页内 token
physical  = page_table[request, p]            # 逻辑页 -> 物理页
```

举个例子，`c = 200`、`page_size = 192`：

```
p = 200 // 192 = 1          （第 1 个逻辑页）
t = 200 %  192 = 8          （页内第 8 个 token）
physical = page_table[req, 1]
地址 = k_cache + physical * (192*128) + 8 * 128 + d
```

**最容易错的三件事**：

1. `visible_blocks` 的单位是**列**，不是页。`visible=1000` 表示"能看到前 1000 个压缩列"，
   也就是前 6 个页（`ceil(1000/192)`），第 6 页只到 `t=39`。
2. `block_indices` 里存的是**逻辑列** `c`，不是逻辑页 `p`，更不是物理页。
   top-k 全程在列索引空间里做。
3. decode 里 `request = row // decode_query_len`；prefill 里请求是**打包**的，
   行到请求的映射要么查 `owners`，要么走 `query_start_loc`。

---

## 2. 张量 = 一段连续内存 + 步长

PyTorch 的 `tensor[i, j, k]` 本质是：

```
address = base + i*stride(0) + j*stride(1) + k*stride(2)
```

对连续（contiguous）张量，`stride` 是"后面维度的产品"：

| 张量 | shape | strides | 一个元素的地址 |
| --- | --- | --- | --- |
| `q` | `[rows, 4, 128]` | `(512, 128, 1)` | `r*512 + h*128 + d` |
| `k_cache` | `[pages, 192, 1, 128]` | `(24576, 128, 128, 1)` | `p*24576 + t*128 + d` |
| `k_scale` | `[pages, 192, 1]` | `(192, 1, 1)` | `p*192 + t` |
| `page_table` | `[requests, 88]` | `(88, 1)` | `req*88 + p` |
| `logits` | `[rows, columns]` | `(columns, 1)` | `r*columns + c` |
| `block_indices` | `[rows, k]` | `(k, 1)` | `r*k + j` |

kernel 里所有地址都是手写的，比如解码的 score kernel：

```python
qt = tl.load(q_ptr + row * stride_q_row
             + heads[:, None] * stride_q_head
             + dims[None, :])          # [PAD_HEADS, 128]
```

这也就是为什么 host 侧要检查：

```python
if q.stride(-1) != 1 or k_cache.stride(-1) != 1 or ...: raise ValueError
if block_indices.stride(0) != block_topk: raise ValueError
```

- **最内维 stride=1**：才能用 affine descriptor 一次搬一块；否则变成逐 lane gather，
  `tl.dot` 会被标量化（这是"必须连续"的真正原因，不是洁癖）。
- **`block_indices` 行 stride = k**：top-k/fill kernel 用 `row * TOPK` 直接算地址，
  行间有空隙就会写错行。

### 2.1 `k_cache` 的"三种看法"

同一块内存，可以看成：

```
[pages, 192, 1, 128]      ← 张量形状（那个 1 是 CANN 的占位维）
[pages, 192, 128]         ← 去掉占位维
[pages*192, 128]          ← 把所有 token 拉平
```

`page_size * 128 * 2B = 49,152B = 48KiB` 就是"一页"的字节数。int8 时是 24 KiB。

---

## 3. 分块字典：每个 `BLOCK_*` 补的是哪一维

一次 dot 是 `[M, K] × [K, N] → [M, N]`。QSA 的三维含义：

```
M = 一次算多少行 query（head 或 16 行 q）
K = head_dim = 128（收缩维，永远是 2 的幂）
N = 一次算多少列（页内 token / 组内列）
```

| 常量 | 值 | 补哪一维 | 为什么是这个数 |
| --- | --- | --- | --- |
| `BLOCK_D` | 128 | K | head_dim；`tl.dot` 不做 K 维 mask，必须正好 2 的幂 |
| `PAD_HEADS` | `max(4, next_pow2(heads))` = 4 | M（decode / per-row） | cube 内部按 fractal 补 M，只要盖住真实 head；补 16 会白付 4 倍 epilogue |
| `GROUP_ROWS` | 16 | M（prefill 打包） | 4 头 × 16 行 = 一个完整 fragment；再大 UB 装不下 |
| `BLOCK_N` | 页宽 192（或 256 旧值 / 32 保守） | N | 一页一 tile，省掉 64 行死列；非 16 对齐才回 pow2 |
| `SEG` | 2048 | N（grouped） | 排序原语宽度是 2 的幂，一个组不跨 program |
| `GP` | `2048 // 192` = 10 | 组内页数 | 10 页 × 192 = 1920 ≤ 2048 |
| `TOPK` | `token_topk / ratio` = 512 | 输出宽度 | 契约 |
| `SLOTS` | `groups + 2` | workspace 槽 | 9 个组 + 2 个归并暂存 |

记住一句话：**M 是"行"，N 是"列"，K 是 `head_dim`**。decode 的 M 是 head 数，
prefill 打包的 M 是 16 行 query——这是两个算子最本质的区别。

---

## 4. 形状流水表

### 4.1 decode 逐页路径

| 步骤 | 形状 | 内存 |
| --- | --- | --- |
| 取一行 q | `[4, 128]` (`qt`) | 从 `q[row]` 读 |
| 取一页 K | `[192, 128]` (`keys`) | 从 `k_cache[physical]` 读 48 KiB |
| 转置（逻辑） | `[128, 192]` (`keys.T`) | 不搬数据，只是 dot 的 B 操作数视图 |
| dot | `[4, 192]` (`prod`) | L0C |
| relu + 按 head 求和 | `[192]` (`score`) | UB / fixpipe |
| 写回 | 写进 `logits[row, page*192 : page*192+192]` | 192 × 4B = 768B |
| top-k | `[rows, 512]` | 读 logits，写 `block_indices` |

### 4.2 decode grouped 路径

| 步骤 | 形状 | 内存 |
| --- | --- | --- |
| 一页的乘积 | `[4, 192]` | 写进 workspace 的 `(row, group)` 槽，偏移 `i*192` |
| 一组（10 页） | `[4, 2048]` | 32 KiB fp32（bf16 模式 16 KiB） |
| 组内求和 | `[2048]` | 无效列置 −∞ |
| 组内排序 | `2*512` 个 fp32（value/index 打包） | 写进 props 的 `(row, group)` 槽 |
| 归并 9 组 | `2*512` | 先 4 路一对，再 2–3 路 final |
| 解开 | `[512]` int32 | 写 `block_indices[row]` |

### 4.3 prefill 打包路径

| 步骤 | 形状 | 内存 |
| --- | --- | --- |
| 一组 q | `q0..q3` 各 `[16, 128]` | 4 × 4 KiB = 16 KiB |
| 一页 K | `[192, 128]` → `[128, 192]` | 48 KiB |
| 每个 head 的乘积 | `[16, 192]` | dot 结果 |
| 4 头逐元素相加 | `[16, 192]` | 一次 store 12 KiB |
| 写回 | `Out[r0:r0+16, page*192:...]` | 与 16 次单独 store 完全相同 |
| 尾部（rows%16） | `[4, 192]` → `[192]` | 走 per-row body |

**关键观察**：打包只改变"一次算多少行"和"K 读几次"，**不改变任何一行最终写到哪里**。
这就是为什么输出能逐位相同。

---

## 5. 内存地图（谁和谁挨着）

### 5.1 logits

```
logits (fp32, [rows, columns], 行 stride = columns)
┌────────────── row 0 ──────────────┬──────── row 1 ────────┬───
│ c0 c1 c2 ... c(columns-1)         │ c0 ...                │
└───────────────────────────────────┴───────────────────────┴───
   ↑ 一页 192 列是一段连续区间；页与页在 logits 里也连续
```

最后还留了一个 `slack`（一段 2048 列）给 seg-sort 的尾读，避免 pad 拷贝。

### 5.2 grouped workspace

```
w[row, slot, head, seg]     # 逻辑形状
addr = ((row * WS_SLOTS + slot) * PAD_HEADS + head) * SEG + off
```

- `slot` 在手工同步模式下是 `group`（9 个），自动同步模式复用 0 号槽；
- `head` 是 `PAD_HEADS`（4）；
- `off = i*PAGE_SIZE + t`，即"组内第 i 页的第 t 个 token"；
- 一个槽 `4*2048*4B = 32 KiB`（fp32；bf16 模式 16 KiB）。

### 5.3 props（排序候选）

```
addr = (row * SLOTS + g) * (2*TOPK) + [0..2*TOPK)
```

整块 `2*TOPK` 个浮点是 `sort_1d_pack` 的打包候选（value 与 index 的编码由该原语决定，
归并只按整块搬运，不拆开解释）。
`SLOTS = groups + 2`：最后两个槽给归并暂存（pair 的结果和 final 的结果）。

### 5.4 block_indices

```
[row, 0..511] int32，短行写 0..row_len-1，其余 -1
```

---

## 6. 手算一个 8 列的小例子

配置：`page_size=4`、`D=2`、`heads=2`、`columns=8`（2 页）、`visible=6`、`k=2`。

```
q = [[[1, 0], [0, 1]]]          # 1 行，2 个 head
k_cache（物理页）:
  page 0: (1,0) (0,1) (1,1) (2,0)
  page 1: (0,2) (1,1) (0,0) (3,3)
page_table = [[1, 0]]           # 逻辑页 0 -> 物理 1；逻辑页 1 -> 物理 0
```

逐列映射与打分（`score = (relu(q0·k) + relu(q1·k)) / sqrt(2)`，`sqrt(2)=1.414`）：

| c | 逻辑页 | 物理页 | token | k | score |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 1 | 0 | (0,2) | 2/1.414 = **1.414** |
| 1 | 0 | 1 | 1 | (1,1) | 2/1.414 = **1.414** |
| 2 | 0 | 1 | 2 | (0,0) | 0 |
| 3 | 0 | 1 | 3 | (3,3) | 6/1.414 = **4.243** |
| 4 | 1 | 0 | 0 | (1,0) | 1/1.414 = 0.707 |
| 5 | 1 | 0 | 1 | (0,1) | 0.707 |
| 6 | 1 | 0 | 2 | (1,1) | 1.414（**越界**） |
| 7 | 1 | 0 | 3 | (2,0) | 1.414（**越界**） |

`visible=6` ⇒ c6、c7 视为 −∞。全局 top-2 = **c3 (4.243)** 和 c0/c1 中的一个（都是 1.414，
并列）。输出（举例）`[3, 0]`。

如果用 grouped（`SEG=4`，两个 4 列组）：

- 组 0（c0–c3）top-2 = c3, c0（c0/c1 并列，取谁取决于排序稳定性）；
- 组 1（c4–c7）有效列只有 c4、c5，top-2 = c4, c5（c6/c7 是 −∞）；
- 归并：候选 c3, c0, c4, c5 → 全局 top-2 = **c3, c0**。

和直接算一模一样。注意归并时要告诉它"每组实际有几个有效候选"
（`l0 = min(k, row_len)`，`l1 = min(k, row_len - seg)`），否则会把 −∞ 的占位也合进去。

这个例子同时解释了：

1. `page_table` 是"逻辑页 → 物理页"，打分时先映射再取 token；
2. `visible` 切在**列**上，可以切在页中间（这里 c6 就是第 2 页的第 3 个 token）；
3. `−∞` 是"无效列"的统一表示，排序会把它排到最后；
4. 并列时输出可能不同（c0 vs c1），所以 correctness 用 **capture / set 比较**，
   而不是逐元素相等。

---

## 7. 等价性：每一个形状变换为什么合法

### 7.1 补 head（`PAD_HEADS`）：多出来的行是 0

```python
qt = tl.load(..., mask=heads[:, None] < NUM_HEADS, other=0.0)
```

补出来的行整行是 0 ⇒ dot 出来是 0 ⇒ relu 之后还是 0 ⇒ 求和不变。
代价不在算力（cube 反正按 fractal 补），而在 **epilogue 和 fixpipe 按 `PAD_HEADS` 行跑**。

### 7.2 补列（`BLOCK_N > page_size`）：多出来的列被 `live` 丢掉

```python
live = (cols < vis) & (offs_p < PAGE_SIZE) & (clamped_page == physical_page)
tl.store(..., mask=live)
```

- 192 tile：没有多余的列；
- 256 tile：`offs_p >= 192` 的 64 列**不写**，top-k 看不到它们；
- 无 mask 载入时这 64 列读到的是下一块内存的"垃圾"，但同样被 `live` 丢掉——
  所以"无 mask"只影响字节，不影响结果。

### 7.3 `tl.trans(keys)`：只是给 dot 换个视角

dot 需要 `[K, N]` 的 B 操作数；`keys` 是 `[N, K]`。`trans` 不搬 48 KiB 的数据，
只是改变 cube 读 L1 的顺序（Ascend 的 cube 支持转置读）。
**数学上就是同一个矩阵**，`(A·Bᵀ)` 和 `(A·Bᵀ)ᵀ` 的转置关系。

### 7.4 relu 与正数缩放可交换

两个反量化 scale（`q_scale`、`k_scale`）都 > 0，所以

```
relu(dot * qs * ks) = relu(dot) * qs * ks
```

这就是 int8 路径可以把 relu 放在 int32 上做的原因：少一次 fp32 乘、少一次舍入。

### 7.5 `k_scale` 可以从 head 求和里提出来

`k_scale` 是"每列一个数"，与 head 无关：

```
Σ_h (d_h * q_h) * ks = (Σ_h d_h * q_h) * ks
```

所以先按 head 求和、再按列乘一次，省掉一整块 `[PAD_HEADS, BLOCK_N]` 的 fp32 乘。

### 7.6 int8 的 int32 累加是精确的

`|dot| ≤ 128 × 127 × 127 = 2,064,384 < 2^31`，所以 int32 不会溢出，
`relu(dot)` 在整数上是精确的。这也是为什么 "int8 先 relu 再缩放" 没有精度损失。

### 7.7 16 行打包 == 16 次单独计算

打包 kernel 对每一行 r 算的都是 `q[r] · k[c]`，只是把 16 行拼成一个 `[16,128]` 的 M。
dot 在 M 方向是独立的（每一行只和 B 的列做内积），所以

```
dot([q0; q1; ...; q15], Kᵀ) = [q0·Kᵀ; q1·Kᵀ; ...]
```

存回去的地址 `rows[:, None]*width + columns[None, :]` 与 16 次 `row*width + c` 完全相同，
所以 logits 逐位相同。收益只在 **K 从读 16 次变成读 1 次**。

### 7.8 grouped + 归并 == 全局 top-k

**引理**：如果元素 x 在全局 top-k 里，那么 x 一定在它所属组的 top-k 里。

证明：若 x 不在组内 top-k，则组内至少有 k 个元素 ≥ x；它们也是全局的候选，
于是 x 在全局里排不进前 k，矛盾（并列时退化为"集合可能不同、分数相同"）。

所以"每组取 top-k，再归并"不会漏掉任何全局 top-k 元素；归并只需要每组贡献
`l_i = min(k, 该组有效元素数)` 个候选。组数 8–9 时用两级 4 路归并（7 路以上
共享归并装不下，所以 QSA 自己写 pair/final）。

**并列**：不同实现可能取到不同的等分元素，所以正确性判据是
`capture（选中集合与参考的重合度）`，实测最差 0.999992（只差 tie-break）。

### 7.9 分块（chunk）== 整批

每一行的分数只依赖 `q[row]`、`page_table[request]`、`visible[row]`，行与行之间没有耦合；
chunk 只是把行切成几段，`offset` 把段内局部行映射回全局行：

```python
_score(..., offset=first, ...)      # kernel 里 row = local_row + OFFSET
```

logits 的 workspace 复用同一块，所以 chunk 不影响结果，只影响 workspace 大小和发射次数。

### 7.10 prefill 的 dql=1 == decode

`max_query_len == 1` 时一行就是一条请求，`page_table.shape[0] == rows`，
`visible[row]` 的含义完全一致，于是 decode 的 grouped 路径可以按 chunk 直接复用
（`optimizations/prefill/06`）。

---

## 8. 形状变化 → 性能差异

| 变化 | 数学上 | 字节/指令上的变化 | 实测 |
| --- | --- | --- | --- |
| `BLOCK_N` 256 → 192 | 不变（死列被 mask） | 每页 K 64→48 KiB（−25%），fixpipe 也 −25% | bf16 decode −9…−16%，prefill −17…−33% |
| `PAD_HEADS` 16 → 4 | 不变（0 行） | epilogue/fixpipe 的 M 从 16 行降到 4 行 | decode int8 score −12.0%，bf16 −3.4% |
| 16 行打包 | 不变（M 方向独立） | K 读取次数 /16，K 字节 /16 | 1024 行 case 1.26x（对 CANN） |
| grouped（存乘积） | 不变（7.8 的引理） | 多 144 MiB workspace 读写，少每页一次握手 | 512 行 −18…−22% |
| 页 lane 2/3/4 条 | 不变（页的划分） | 摊平 `visible` 的尾部不均衡 | 宽 batch −6…−10% |
| int8 | 不变（7.4/7.6） | 每页字节减半，int32 精确累加 | epilogue 占比升高，需单独调参 |
| `make_block_ptr` | 不变（地址生成方式） | 去掉逐 lane 地址计算 | prefill 8–9%，decode 无效 |

对齐的硬约束：

- `BLOCK_D` 必须是 2 的幂（dot 不做 K 维 mask）；
- `BLOCK_N` 需要 16 对齐（192 = 12×16），否则退回 `next_pow2`；
- `page_size` 与 tile 的关系决定 `PAGE_SPAN`：`BLOCK_N > page_size` 时一块读跨多页，
  无 mask 载入必须留够 slack。

---

## 9. 三个最容易记错的点

1. **"N 必须是 2 的幂"是错的**。那是 TensorView gather 的限制，不是 `tl.dot` 的；
   plain dot 接受 192。
2. **`visible` 是列不是页**；`block_indices` 是列不是物理页。
3. **打包不改变输出地址**。它只改变"一次算几行、K 读几次"；
   任何"打包会让结果不一样"的怀疑，先回到 7.7 的逐行独立性。
