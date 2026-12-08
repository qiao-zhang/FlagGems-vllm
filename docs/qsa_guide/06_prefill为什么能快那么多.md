# 06. Prefill：为什么它能"一行 K 服务 16 行"

decode 每行是一个独立请求（页表不同），所以 K 没法复用。prefill 不一样：
**同一个请求的连续多行 query 共享同一份 K 页表**。这给了 decode 没有的机会：
一次搬进来的 K，可以同时服务十几行。这一章讲这个"共享"怎么变成加速。

---

## 6.1 先算账：逐行打分浪费了多少

设一个请求有 `S = 16` 行 query（prefill 的典型 chunk），每行可见 `P` 页。

**逐行打分**（旧实现）：每行自己走一遍页循环，每页搬 48 KiB：

```
K 流量 = S × P × 48 KiB = 16 × P × 48 KiB
```

**按 16 行一组**：一页 K 只搬一次，服务 16 行：

```
K 流量 = P × 48 KiB          （少 16 倍）
```

同时，dot 的形状也变好了：

- 逐行：每个 head 一行，M=4（4 个 head），但只有 1 行 query → 每个 dot 只算 1 行；
- 分组：每个 head 一次 dot，M=16（16 行 query），4 个 head 做 4 次 dot。

一个 16 行组的乘加量 = `4 heads × 16 行 × 192 列 × 128 维 = 1.57 M`，
摊到每行是 `98 K`——和 decode 每行一页的 `4×192×128 = 98 K` 完全一样。
**所以分组不增加计算量，只减少 K 的搬运和每页的固定开销。**

---

> **形状与内存（就地复习）**：打包 kernel 的 dot 是 `[16, 128] × [128, 192]`——
> M=16 是**行**（一条请求的连续 16 行），N=192 是**列**（一页）；per-row kernel 的 M 是
> **head 数（4）**，两个 M 不是一回事。4 个头各做一次 dot，再逐元素相加，仍是 `[16, 192]`；
> 写回地址 `Out + row*width + c` 和 16 次单独写完全相同。K 地址仍是
> `physical*24576 + t*128 + d`，只是这次它服务 16 行。

## 6.2 为什么是"4 个头分别 dot，再逐元素相加"

数学上，分数是

```
score[r, c] = Σ_h relu(q[r,h,:] · k_c) * w_h
```

最直观的写法是把 4 个 head 拼成一个 `[4, N]` 的张量再沿 head 维求和。但在这个后端上：

```python
# 不推荐的写法：先拼 [G, 4, BN]，再沿 4 宽轴 reduce
prod = tl.dot(q_all, kt)        # [4, BN]（G=4 个 head）
score = tl.sum(prod, axis=0)
```

4 这个宽度不是 2 的幂的"好宽度"，后端会把它**标量化**（逐元素循环）。
上游 `indexer_epilogue` 的实测是 **139 µs/行 vs 5 µs/行**——差 28 倍。

所以正确的写法是**把 4 个 head 当成 4 次独立的 dot**，结果逐元素相加：

```python
p0 = tl.dot(q0, kt)   # [16, BN]：16 行 × head0
p1 = tl.dot(q1, kt)   # [16, BN]
p2 = tl.dot(q2, kt)
p3 = tl.dot(q3, kt)
score = relu(p0)*qs0[:,None] + relu(p1)*qs1[:,None] \
      + relu(p2)*qs2[:,None] + relu(p3)*qs3[:,None]
```

这样每次 dot 的 M 是 16（正好一个 cube fragment），没有"4 宽轴"的问题。

---

## 6.3 代码：分组打分（当前实现）

```python
rows_h = tl.arange(0, GROUP_ROWS)                 # 16 行
rows = r0 + rows_h                                # 这 16 行的全局行号
vis = tl.load(Visible + rows)                     # 每行各自的可见列数
vmax = tl.max(vis, axis=0)                        # 组内最宽的那一行
if vmax > TOPK:                                   # 组内没人被全选才需要打分
    # 4 个 head 各一份 [16,128]；一组只读一次（否则页循环里要读 88 次）
    q0 = tl.load(Q + rows[:,None]*SQ0 + 0*SQ1 + dims[None,:]*SQ2)
    q1 = tl.load(Q + rows[:,None]*SQ0 + 1*SQ1 + dims[None,:]*SQ2)
    q2 = tl.load(Q + rows[:,None]*SQ0 + 2*SQ1 + dims[None,:]*SQ2)
    q3 = tl.load(Q + rows[:,None]*SQ0 + 3*SQ1 + dims[None,:]*SQ2)
    # 页循环上界取组内最宽的 visible：窄的行多读几页，但 store 会按行 mask 掉
    row_tiles = tl.cdiv(tl.minimum(vmax, WIDTH), PAGE) * tiles_per_page
    for tile in tl.range(lane_tile, row_tiles, tl.num_programs(1), ...):
        page = tile // tiles_per_page
        physical = tl.load(Table + request*ST0 + page*ST1)
        safe = tl.minimum(tl.maximum(physical, 0), NUM_PAGES - 1)
        key_ptr = tl.make_block_ptr(                        # 见 03.1 的另一种载入
            base=K + safe.to(tl.int64)*SK0,
            shape=(PAGE, 128), strides=(SK1, SK3),
            offsets=((tile % tiles_per_page)*BLOCK_N, 0),
            block_shape=(BLOCK_N, 128), order=(1,0))
        keys = tl.load(key_ptr, boundary_check=(0,), padding_option="zero")
        kt = tl.trans(keys)                                 # 只转置一次，4 个 dot 复用
        prod  = _relu_dot(q0, kt) * qs0[:,None]
        prod += _relu_dot(q1, kt) * qs1[:,None]
        prod += _relu_dot(q2, kt) * qs2[:,None]
        prod += _relu_dot(q3, kt) * qs3[:,None]
        # 每行各自的可见长度不同：store 时按 (columns < vmax) 和行级 mask
        tl.store(Output + rows[:,None]*SO0 + columns[None,:], prod,
                 mask=(columns[None,:] < vis[:,None]) & ...)
```

几个细节值得解释：

- **`vmax` 作为页循环上界**：组里 16 行的 `visible` 可能从 8k 到 16k 不等。
  取最大值走完所有页，窄的行多的那几页"搬了但不写"（store 按行 mask）。
  用 `vmax` 而不是每行各自的上界，是因为一个页 tile 一次搬进来服务 16 行，
  不可能为每行单独设上界。
- **`kt` 只转置一次**：4 个 head 共用同一个 `[128, N]`，这是分组带来的第二个复用。
- **`make_block_ptr`**：prefill 的地址（行在变、页表在 kernel 里）比 decode 复杂，
  block pointer 在这里稳定赚 8~9%（`03.1`）。

---

## 6.4 数据

| shape | 逐行 | 分组 16 行 | 加速 |
| --- | ---: | ---: | ---: |
| 256 行 × 8192 | 0.511 ms | 0.427 ms | 1.20× |
| 1024 行 × 8192 | 1.846 ms | 1.602 ms | 1.15× |
| 512 行 × 16896 | 1.926 ms | 1.561 ms | 1.23× |
| int8 各档 | — | — | 1.16~1.19× |

**为什么不是 4×？** K 流量明明降了 16 倍、dot 数也降了 4 倍。因为：

1. 每页的**固定开销**（页表读、trans、fixpipe/UB 往返、mask）不随行数变，
   它本来就是大头（`01`）；
2. `BLOCK_N=256 > PAGE=192` 时每个 dot 有 25% 的死列（改成 192 后这部分消失，
   prefill 的 18-case 均值因此到 bf16 1.360+（后续完整重跑 1.377）/ int8 1.418+（重跑 1.457））；
3. 组内 `visible` 取 `vmax`，最宽的行决定了整组的页数，窄的行要陪着多读。

`GROUP_ROWS` 为什么是 16 而不是 32？UB：`q` 4×4 KiB + K 64 KiB + acc 16 KiB +
dot 临时 16 KiB ≈ 116 KiB；32 行时 `Cbuf overflow`（192 KiB 放不下）。

---

## 6.5 其它几个 prefill 优化

| 优化 | 做法 | 收益 |
| --- | --- | --- |
| owners 跳过 | `dql==1` 时 `owner(row)==row`，省掉 owners kernel | 一次 launch（~28 µs→0） |
| 短行跳过 | `visible <= k` 的行整行都被 top-k 选中，不打分 | 小 shape 明显 |
| chunk 预算 | 按 logits 字节预算决定一次 launch 的 chunk 行数（原来 512 行要 ~80 次 launch） | host 从 ~11 ms 降到 ~0.2 ms |
| 页宽容纳 | `_score_block_n` 返回页宽 192（而不是补到 256） | 18-case bf16 −17%（多数档） |
| 复用 decode grouped | dql=1 的宽 bf16 chunk 本质是 decode 负载，直接调 decode 的 grouped | 见 `04` |

---

## 6.6 适用边界

- 只在 `HEADS==4`、`BLOCK_N==页宽（或 ≥128）`、单 chunk、`max_query_len>=16` 时启用；
  `VLLM_QSA_NO_GROUP=1` 可强制回逐行路径做 A/B。
- 组内 `visible` 差异极大时要评估是否拆组（现在统一用 `vmax`）。
- 请求尾部（`rows % GROUP_ROWS`）落回逐行 kernel；多请求混在一个 chunk 里时，
  分组不跨请求（`row_base`/`Starts` 保证一个组只属于一个请求）。

---

## 小结

> prefill 的提速来自"**输入之间的共享结构**"：同一请求的行共享页表，
> 所以并行单位从"行"变成"行组"，K 和转置都只做一次。
> 打包时要注意后端对宽轴的脾气（4 宽的 head 轴会被标量化，所以要拆成 4 次 dot），
> 组大小由 UB 决定（16 行是上限）。
