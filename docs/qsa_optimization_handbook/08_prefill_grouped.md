# 08. Prefill：16 行 × 4 头打包（一行 K 服务 16 个 query 行）

> 对应代码：`qsa_select_paged_prefill.py` 的 `_paged_score_group_910b`。
> 相关提交：P8（`ba` 系提交，见 `docs/reports.txt` 2026-11-28 条）。

## 0. 一句话

Prefill 里一个请求的多行 query **共享同一份 K 页表**，所以一页 K 可以只搬一次、
服务 16 行；每行 4 个 head 各做一次 `[16,128] × [128,192]` 的 dot，
16 行正好填满一个 cube fragment。kernel 均值 **1.15~1.23×**。

## 1. 优化前（逐行打分）

```python
# 工作项 = (行, 页)；同一请求的 16 行会把同一页 K 搬 16 遍
for row in ...:
    q = load q[row]                      # [4, 128] → 补到 [16,128]
    for page in ...:
        keys = load page                 # 64 KB，每行都重新搬
        prod = tl.dot(q, trans(keys))    # M=16 里只有 4 行有效，12 行是零
```

两个浪费：

1. **K 流量 ×行数**：16 行 × 64 KB；
2. **dot 的 M 只有 4/16 有效**（每个 head 一行，其余补零）。

## 2. 优化后（按请求分组，一页 16 行）

```python
# 工作项 = (请求, 页组)；一个 group = GROUP_ROWS=16 行
rows_h = tl.arange(0, GROUP_ROWS)                 # 16 行
q0 = tl.load(Q + rows[:, None] * SQ0 + 0 * SQ1 + dims[None, :])   # 4 个 head 各一份
q1 = ...; q2 = ...; q3 = ...
for tile in ...:
    keys = load page                              # 一页只搬一次
    kt = tl.trans(keys)                           # 转置也只做一次
    p0 = tl.dot(q0, kt)                           # [16, 192] ← 16 行 × 1 个 head
    p1 = tl.dot(q1, kt)
    p2 = tl.dot(q2, kt)
    p3 = tl.dot(q3, kt)
    score = (relu(p0)*qs0[:,None] + relu(p1)*qs1[:,None]
             + relu(p2)*qs2[:,None] + relu(p3)*qs3[:,None])   # 逐元素相加，不拼 [G,4,BN]
    store(..., mask=每行各自的 visible)            # 组内每行 visible 不同，按行 mask
```

三个关键决定：

- **4 个头分开 dot、结果逐元素相加**，而不是 `[G, 4, BN]` 再 reduce：
  这个后端会把 4 宽轴标量化（上游 `indexer_epilogue` 实测 139 µs/行 vs 5 µs）。
- **组内每行 visible 不同**：页循环上界取组内 `vmax`，store 按行 mask。
- 请求尾部（`rows % 16`）落回逐行 kernel。

## 3. 数据

| shape | 优化前 | 优化后 | 加速 |
| --- | ---: | ---: | ---: |
| 256 行 × 8192 | 0.511 ms | 0.427 ms | 1.20× |
| 1024 行 × 8192 | 1.846 ms | 1.602 ms | 1.15× |
| 512 行 × 16896 | 1.926 ms | 1.561 ms | 1.23× |
| int8 各档 | — | — | 1.16~1.19× |

为什么不是 4×（K 流量降 16×、dot 降 4×）：**每页的固定开销**（页表读、trans、
fixpipe/UB 往返、mask）占了大头。`GROUP_ROWS=32` 会 Cbuf overflow（192 KiB 放不下），
16 是上限。

> **2026-12-07：BLOCK_N 从 256 改到页宽 192**（decode 的 `01` §7 同款）。
> 之前 `BLOCK_N=256 > PAGE=192`，每个 dot 有 25% 的列是死的；改成 192 后
> K tile 48 KiB、没有 padding。同进程 18-case A/B（256→192）：
> bf16 大多数 case **−17~−33%**，int8 **−9~−26%**；官方 benchmark 均值
> **bf16 1.289、int8 1.445**。grouped 路径（16×64 token）也一并受益（−25~−33%）。

### 2026-12-07：dql=1 的宽 bf16 chunk 直接复用 decode grouped

prefill 的 dql=1 宽 chunk 其实就是 decode 的工作负载：一行一个请求、一份页表、
columns=16896（9 组）。此前它走 row-parallel score + 独立 top-k；现在满足

```python
max_query_len == 1 and q.dtype == bf16 and k == 512
and width >= 15360 and rows >= 8 and q.shape[1] <= 16
and page_table.shape[0] == rows and page_table.dtype == int32
and capacity <= 17280
```

时，按 chunk 直接调用 `qsa_select_paged_decode`（内部的 grouped score+select），
把 top-k 藏进 score，省掉 prefill 的独立选择阶段。异常自动回退到 prefill
原路径（`_QSA_REUSE_DECODE` 可关）。

官方 prefill benchmark（18 case）：

| dtype | 复用前 | 复用后 |
| --- | ---: | ---: |
| bf16 | 1.289 | **1.360** |
| int8 | 1.445 | 1.418（不走复用，漂移） |

最弱的几个 case 提升最大：

| case | 复用前 | 复用后 |
| --- | ---: | ---: |
| 64×16896 | 0.961 | **1.179** |
| 128×16896 | 0.889 | **1.147** |
| 256×16896 | 0.897 | **1.127** |
| 512×16896 | 0.845 | **1.059** |
| 8×16896 | 1.485 | **1.804** |

正确性：46 个 prefill 数值测试通过；与 fp32 参考的 score capture 最低
0.999992（差异只是近阈值 tie-break），优于测试的 0.999 门槛。int8 不走
grouped（decode grouped 只支持 bf16），所以 int8 的宽 case 仍是 top-k 串行。

## 4. 参考实现 / 对照

- **CANN AscendC**：`s1BaseSize = 8`（k≤2048 时）、`mBaseSize = s1BaseSize × gSize = 32`，
  即它也是"若干行 × 4 头"打包（8 行）；decode `s1=1` 时退化成 M=4。
  它的 L0 tile 是 M=128，说明在长 query 场景它能 pack 更多。
- **我们的 decode**：每行是独立请求（页表不同），无法共享 K → 只能 M=4。

## 5. 其它 prefill 优化（同一篇）

| 优化 | 做法 | 收益 |
| --- | --- | --- |
| owners 跳过 | `dql==1` 时 `owner(row)==row`，省掉 owners kernel | 一次 launch（~28 µs→0） |
| 短行跳过 | `visible <= k` 的行整行被 top-k 选中，不打分 | 小 shape 明显 |
| chunk 预算 | 按 logits 字节预算决定每次 launch 的 chunk 行数（原来是 16/32 行一 chunk，512 行要 ~80 次 launch） | host 从 ~11 ms 降到 ~0.2 ms |
| K 的 block_ptr | 见 `05` | bf16 −8~9% |

## 6. 可泛化的思想

> **先找"输入之间的共享结构"，再决定并行单位。**

- prefill 的共享结构是"同一请求的行共享页表" → 并行单位从"行"变成"行组"；
- 打包时要注意**后端对宽轴的脾气**：4 宽的 head 轴会被标量化，所以拆成 4 次 dot；
- 组大小由 UB 决定（16 行是上限，32 行 Cbuf overflow），不是越大越好。

## 7. 边界与坑

- 只在 `HEADS==4`、`BLOCK_N==192`（页宽）、单 chunk、`max_query_len>=16` 时启用；
  `VLLM_QSA_NO_GROUP=1` 可强制回逐行路径做 A/B。
- 组内 visible 取 `vmax`，多读的页只多搬不写，代价可接受；但如果 visible 差异
  极大（比如组内一个 8k 一个 16k），要评估是否值得拆组。
