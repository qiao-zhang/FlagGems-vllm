# 02. 并行形状：行 × 页 lane 的 grid

> 对应代码：`qsa_select_paged_decode.py` 里 `grid0/grid1` 的计算与
> `_SCORE_PAGE_LANES` / `_SCORE_MID_LANES` / `_SCORE_SMALL_GRID_CAP`；
> `_score_programs()`。
> 相关提交：`80ee730`（宽 batch 分页 lane）、`69ef21c`（lane 收到 2）、
> `6bded29`（小 batch cap 8）、`ba56ca0`（中档 bf16 3 条）。

## 0. 一句话

把 grid 从"一行一个 program"改成 **`grid0 = min(rows, cube 核数)` × `grid1 = 页 lane 数`**，
让"行数不足"和"行之间 visible 差异大"这两种情况都不会让 cube 空转。

## 1. 优化前（只有 `grid = (rows,)`）

```python
grid = (rows,)          # 一行一个 program
# 问题 1：rows=1 时只有一个核在干活，另外 19 个 cube 全空
# 问题 2：rows=512 但每行 visible 在 [8192, 16896] 波动时，
#         行与行之间时长差最多 2×，最后一批 program 里少数行决定总时长
```

## 2. 优化后

```python
cores = _score_programs(index)            # 910B 上实测饱和于 20（cube 核数）
grid0 = min(rows, cores)                  # 行方向先铺满核
lanes = 2                                 # bf16/int8 默认
if not is_int8 and cores <= rows < 56:    # 中档 bf16：3 条（见 §3）
    lanes = 3
if is_int8 and rows >= 256:               # int8 大档：1 条（见 §3）
    lanes = 1
# rows < cores：不再用 cores//rows（rows=1 会得到 20 条、每条 4 页），
# 而是给页 lane 数设上限 8，让小 batch 的 per-program 固定开销不失控
grid1 = lanes if rows >= cores else max(1, min(8, cores // grid0))
grid = (grid0, grid1)
```

kernel 里对应：

```python
page_stride = tl.num_programs(1)          # 页 lane 数
lane_page = tl.program_id(1)              # 本 program 的 lane 号
for tile in tl.range(lane_page, num_tiles, page_stride, ...):
    # 交错取页：lane 0 拿 0,2,4…；lane 1 拿 1,3,5…
```

**为什么是"交错"而不是"连续切段"？** 连续切段（lane 0 拿前 1/2 页、lane 1 拿后 1/2）
在行与行 visible 不同时会失衡更严重；实测连续切段（flat `(row, chunk)` 映射）
在生产分布上 **回退 14~29%**。交错取页让每条 lane 的页数最多差 1。

## 3. 数据

- `rows=1` 时若强行开 40 个 program（grid0=40）会 **0.84×** 回退，所以 `grid0` 必须
  `min(rows, cores)`；小 batch 用 `grid1` 补满。
- 页 lane（M=16 时代，bf16）：1→4 lane 在 256+ 行时 **−6~8%**。
- M 收窄后重扫（本手册写作时）：**bf16 和 int8 的最优点都变成 2**
  （bf16 4→2：rows=128/512 −4.7%/−1.8%；int8 1→2：−6.6%/−3.9%；lane=8 是 +20%）。
- 为什么 int8 以前是 1 条 lane：它的 tile 只有 32 KiB，lane 多了反而排队；
  M 收窄后每 lane 的 epilogue 变轻，2 条才划算。
- 2026-12-05 在 int8 unroll=8 / stages=1 定稿后再扫：int8 在 **rows≥256 又回到 1 条 lane**
  （交替 A/B：512 −1.7~−3.5%、320 −4.2%、256 −0.6~−2.4%）。128 行两轮结果正负翻转
  （+2.6% / −2.8%），所以门槛放在 **256**；64/53/32 仍是 2 条。bf16 保持 2 条。
  实现：`_SCORE_PAGE_LANES_INT8` + `_SCORE_INT8_ONE_LANE_ROWS`，dispatch 里按
  dtype 和行数选，`lanes` 再走原来的 `rows >= cores` 判断。
- 2026-12-07 小 batch：`rows < cores` 原来是 `grid1 = cores // rows`（rows=1 →
  20 个 CTA、每个 ~4 页），per-program 固定开销占主导。改成 `min(8, cores//rows)`：
  rows=1 bf16 **−13.4%** / int8 **−16.0%**，rows=2 −4.8% / −7.1%，4/8 行噪声级。
- 2026-12-07 中档 bf16：`cores ≤ rows < 56` 从 2 条改 **3 条**（int8 保持 2 条，
  3 条实测 +3~4%）。同进程 A/B：rows=20/24/32/40/48/53 分别是
  0/−1.2%/**−4.5%**/**−5.2%**/−1.7%/**−5.1%**，从不回退。
  同日之后 bf16 rows≥8 改走分组路径（`14`），所以这条规则现在只在分组不可用/
  回退时生效；int8 仍按自己的规则选 lane。

## 4. 参考实现 / 对照

- **CANN AscendC**：`blockDim = CalcTschBlockDim(aivNum, aicNum, aivNum)`，
  它把**一次调用**摊到所有核上，靠 `SplitCoreInfo`（`s2Start/s2End/gS1Start/gS1End`）
  把 s1/s2 两个维度切给每个核——本质也是"行/页两维切分"。
  它的 vector 侧再按 `blockId_ % 2` 把行分给 2 个 AIV（这个我们学不了，见 `10`）。
- **我们的 prefill**：`grid = (grid0, max(1, programs // grid0))`，同一套思路。

## 5. 可泛化的思想

> **并行维度要"两段式"：先按最粗的资源（核数）铺，再按数据维度切细，且切细要交错。**

- 第一维用 `min(工作项数, 核数)`，避免"核比活多"时的空转；
- 第二维（数据切分）用**交错**而不是连续，天然均衡；
- 切分的粒度要跟着"每份工作的固定开销"变——M 收窄让每页固定开销变小，
  最优点就从 4 条 lane 移到 2 条（`03` 里同样的现象）。

## 6. 适用边界与坑

- `grid1` 太大（8）会让每个 program 的页数太少，固定开销占比上升 → +20%。
- 小 batch（rows<cores）不要用 `_SCORE_PAGE_LANES`，否则 `grid0` 会小于核数而 `grid1`
  又去抢同一批核；此时按 `cores // rows` 补满，但**要设上限**（8）——不限的话
  rows=1 会退化成 20 个只干 4 页的 CTA。
- 中档的 3 条 lane 是 **bf16 专属**：同样规则套到 int8 会 +3~4%（它的 tile 更小，
  多一条 lane 只是多一次排队）。
- 交错页的代价是 `tile` 上的 `//`/`%`（取页号、页内偏移）——这两个是标量除，
  在 `TILES_PER_PAGE=1` 时编译器能约掉；如果页宽不是 2 的幂要注意它们变贵。
