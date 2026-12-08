# QSA 45 分钟分享 · PPT 生成说明（可直接交给 agent）

> 配套口播稿：`talk/script.md`（页序与本文一一对应）。
> 目标：一份 16:9、可编辑、约 21 页的 PPT；每页的文字、代码、示意图元素都写在下文，
> 生成时不要自行增加或删除技术结论，不要编造数字。

---

## 0. 给生成 agent 的指令（可直接复制）

```
你是一名技术分享 PPT 生成器。请严格按 `docs/qsa_guide/talk/ppt_brief.md` 生成一份
可编辑的 PowerPoint（.pptx），16:9，中文，共 21 页。要求：

1. 每页标题、要点、代码、图的内容必须与 brief 一致；不要添加 brief 之外的数字或结论。
2. 所有示意图用 PowerPoint 形状（矩形、圆角矩形、箭头、文本）绘制，不要插入位图；
   需要「流水对比」的页用两条横向时间轴（色块 + 箭头）表示。
3. 代码用等宽字体（Consolas / JetBrains Mono），11–13pt，深色背景块，最多 12 行/页；
   超出部分用 `...` 省略，不要改代码语义。
4. 版式统一：左上角页标题，右上角页码；页脚固定文字
   "QSA block selection · Ascend 910B · 2026-12"。
5. 颜色：主色 #1F3A5F（深蓝），强调 #E07B39（橙），正确/收益 #2E7D32（绿），
   风险/坑 #C62828（红）；背景 #FFFFFF，代码块 #0F172A。
6. 每页右下角留 2 行「讲者提示」（10pt 灰色），内容取 brief 的「备注」。
7. 不要使用动画；不要用 emoji 作为图标。
8. 输出文件：`docs/qsa_guide/talk/qsa_share.pptx`。

如果当前环境没有 python-pptx，则生成等价的 Marp Markdown（同一页序、同一内容），
文件名 `docs/qsa_guide/talk/qsa_share.md`，并在开头注明构建命令。
```

## 1. 全局版式

- 内容页三栏可选：左「问题/动机」、中「代码或图」、右「效果数字」；没有代码的页面用两栏。
- 「效果」数字一律加口径小字：`同进程交替 A/B，910B4`。
- 每个优化页固定用同一个四段式标题条：**问题 → 对策 → 效果**（图/代码占中间）。

---

## 2. 逐页内容

### S1 封面（0:30）

- 主标题：**把 top-k 藏进打分里**
- 副标题：QSA 块选择算子在 Ascend 910B 上的实现与优化
- 署名行：FlagGems-vllm · QSA decode / prefill · 2026-12
- 背景：一张极简的「页表 → 打分 → 选 512 块」三格示意（形状绘制，浅灰）
- 备注：先抛一句"45 分钟，讲一个算子怎么从 0.63 做到 1.03，以及中间踩过的坑"。

### S2 今天讲什么（1:00）

- 三条主线（三栏）：
  1. **它在算什么**：长上下文稀疏注意力的"块选择"阶段
  2. **怎么实现**：decode / prefill 两条路径，paged 压缩 cache 上打分 + top-k
  3. **怎么优化**：少读字节、少吃 epilogue、把 top-k 藏进打分、prefill 16 行打包
- 底部一行：**所有数字都来自同进程交替 A/B，和厂商 CANN 实现对比**
- 备注：先给听众一个"听完能记住什么"的承诺：三个数字 + 三句话。

### S3 它解决什么问题（2:30）

- 标题：**注意力之前，先要决定"看哪些块"**
- 要点：
  - 长上下文稀疏注意力：每个 query 只 attend 一小部分 KV
  - 压缩：`compress_ratio=4`，4 个 token 压成 1 个"压缩块"（列）
  - 选择：给每个可见列打分，选分数最高的 `block_topk=512` 列
  - 下游：sparse attention 内核只 gather 这 512 列
- 右侧图（形状）：`Q → [indexer 选择] → 512 个列号 → [sparse attention] → 输出`
- 备注：强调"不是 attention 本身，是 attention 的前置选择器；它慢，GPU 就在等指针"。

### S4 用在哪个模型、哪个阶段（2:00）

- 标题：**Qwen 长上下文稀疏注意力的 indexer，decode 和 prefill 都要跑**
- 左栏（模型）：
  - Qwen4-exp / Qwen3.8-Flash-Next 系列，FP8 部署
  - vLLM 路径：`vllm.models.qwen4_exp.nvidia.ops.qsa_indexer`
  - 每层稀疏注意力之前调用一次
- 右栏（阶段）：
  - **prefill**：多 token 一次算完，一条请求很多行，行共享页表
  - **decode**：每步每请求一行，K 不复用，延迟敏感
- 底部：输入/输出一句话（`q`, `k_cache`, `page_table`, `visible_blocks` → `block_indices`）
- 备注：这页只讲"在哪"，数学留到下一页；强调两个阶段形状不同，后面优化会分叉。

### S5 数学定义与数据流（2:30）

- 标题：**一个分数矩阵加一次 top-k**
- 公式（居中大字）：
  `score[r,c] = ( Σ_h relu( q[r,h,:] · k[page(c), token(c), :] ) ) / sqrt(D)`
- 三条坐标（下方小字）：
  - `columns = pages × page_size`（88 × 192 = 16896）
  - `page = c // 192`，`token = c % 192`
  - `physical = page_table[request, page]`
- 右侧图（形状）：`c → page/token → physical → 一页 [192,128]`
- 备注：只强调"输出的 512 是**列号**，不是物理页号"；这是后面很多 bug 的根源。

### S6 规模与成本模型（2:30）

- 标题：**每页 98,304 个 MAC，48 KiB 的 K：算术强度只有 4 FLOP/B**
- 左表（三行）：
  - 每页 MAC = 4 × 128 × 192 = 98,304
  - 每页 K 字节（bf16）= 192 × 128 × 2 = 48 KiB
  - 算术强度 = 2×MAC / 字节 = **4 FLOP/B**
- 右图（roofline 简化）：横轴 AI，纵轴性能；cube:HBM 分界在 ~100+ FLOP/B；
  QSA 点落在最左侧"带宽受限"区
- 底部实测反推：512 行 × ~65 页 × 48 KiB ≈ 1.6 GB，score ~0.95 ms ⇒ **~1.7 TB/s**
- 备注：这一页是全场的地基：后面每个优化都在减少字节、同步或发射次数，而不是"提高算力利用率"。

### S7 decode 与 prefill 的形状差异（2:00）

- 标题：**同一套公式，两种形状：M 是 head，还是 16 行 q**
- 两栏对比表：
  | | decode | prefill |
  | --- | --- | --- |
  | 行 | 一行一请求 | 一请求多行，打包 |
  | 每页 K 服务几行 | 1 | **16** |
  | dot | `[4,128]×[128,192]` | `[16,128]×[128,192]` |
  | 算术强度 | 4 FLOP/B | **64 FLOP/B** |
- 图（右）：左边 16 个 `[4,128]` 各读一次 K；右边 1 个 `[16,128]` 读一次 K，箭头标 "K /16"
- 备注：这是 prefill 能比 decode 快得多的根本原因，下一页开始进入优化。

### S8 基线实现与瓶颈（2:30）

- 标题：**朴素流水线：每页一次握手，top-k 永远在 critical path**
- 左侧流水图（横向时间轴）：
  `[score 页0][score 页1]... [所有分数写完] [top-k]`
  下方标注：top-k ≈ 0.46 ms，score ≈ 0.95 ms（512 行）
- 右侧代码（8 行）：
  ```python
  for page in range(pages):
      keys = load(k_cache[physical[page]])   # [192,128]
      prod = dot(qt, trans(keys))            # [4,192]
      score = sum(relu(prod), axis=0)        # [192]
      store(logits[row, page*192 : ...])
  # 然后另一个 kernel：
  topk(logits, visible, out)
  ```
- 三个瓶颈标签（红色）：
  1. 每页一次 cube↔vector 同步
  2. top-k 串行等在后面
  3. 256 宽 tile 多读 33% 死列
- 备注：不要念代码，指着三处标签说"我们分别用三种办法解决"。

### S9 优化地图（1:30）

- 标题：**四类手法，八个改动**
- 2×4 矩阵（每格一句话）：
  - 少读：N=192；无 mask 载入
  - 少吃：M=4；int8 relu-on-int32
  - 藏起来：grouped 融合；prefill 16 行打包
  - 少等：页 lane；直连 segsort / chunk 预算
- 底部：**先结构（tile/融合），后参数（unroll/lane）；结构一变，参数全部重扫**
- 备注：给听众一张地图，后面按地图走；强调顺序不能反。

### S10 优化 1：N 用页宽 192（2:30）

- 标题：**问题：256 的 tile，每个 192 页多读 64 行死数据**
- 左：代码对照（上旧下新，8 行内）
  ```python
  # 旧：next_pow2(192) = 256
  block_n = min(256, max(128, next_power_of_2(page_size)))
  # 新：页宽 16 对齐就用页宽
  block_n = page_size if page_size % 16 == 0 else next_power_of_2(page_size)
  ```
- 右：字节账（大字）`64/192 = +33%`，tile 从 64 KiB → 48 KiB
- 效果条（绿色）：decode bf16 **−9…−16%**；prefill bf16 **−17…−33%**，int8 −9…−26%
- 备注：补一句"以前说 N 必须 2 的幂，是 TensorView gather 的限制，不是 dot"。

### S11 优化 2：M 收到真实 head（2:00）

- 标题：**问题：4 个头补到 16 行，epilogue 和白搬 4 倍**
- 左代码（6 行）：
  ```python
  pad = max(4, next_power_of_2(heads))   # 910B
  # 旧: _SCORE_PAD_HEADS = 16  # "tl.dot minimum M"
  ```
- 右图（形状）：`[16,192]` 的 fixpipe/relu/缩放 vs `[4,192]`，标 "×4 流量"
- 效果：int8 score **−12.0%**，bf16 −3.4%，logits 逐位相同（maxdiff 0）
- 备注：强调"cube 内部会按 fractal 补 M，你补的只是 epilogue"。

### S12 优化 3：无 mask 载入与 PAGE_SPAN（2:00）

- 标题：**问题：每页都带谓词，DMA 退化成逐 lane 搬**
- 图（形状）：页边界图，`[BLOCK_N]` 跨 1 页 vs 2 页；标 `PAGE_SPAN = ceil(BLOCK_N/192)`
- 代码（6 行）：
  ```python
  if clamped_page <= num_pages - PAGE_SPAN:
      keys = tl.load(k_ptrs)                 # 单 descriptor
  else:
      keys = tl.load(k_ptrs, mask=..., other=0.0)
  ```
- 效果：256 tile 时 2712 页 +7%，16384 页 −4% → 闸门 8192；
  192 tile 后 span=1，int8 全 pool **−5.0…−7.1%**
- 备注：讲"这笔交易随 pool 大小翻转"，以及"192 之后闸门自然放宽"。

### S13 优化 4：页 lane（2:00）

- 标题：**问题：visible 差 2 倍，batch 尾巴由最慢那行决定**
- 图（甘特图，形状）：3 行不同长度，1 lane 时尾部空白；2/4 lane 时被切平
- 代码（4 行）：
  ```python
  lanes = 2            # bf16；48–79 行用 3
  if is_int8 and rows >= 256: lanes = 1
  grid = (min(rows, cores), lanes)
  ```
- 效果：4 lane 时 256/320/512 行 **−9.6 / −7.7 / −8.2%**；8 lane +20%
- 备注：补一句"lane 数和 epilogue 大小耦合，M 改了要重扫"。

### S14 优化 5：grouped，把 top-k 藏进打分（3:00）

- 标题：**问题：top-k 只能等所有分数写完；对策：按 2048 列一组边算边排**
- 上半：两条流水对比（形状）
  - 旧：`score 页0..页N` → `topk`
  - 新：`score 组0 | sort 组0` / `score 组1 | sort 组1` 交错，末尾 `merge`
- 下半：代码（10 行）
  ```python
  for g in tl.static_range(0, GROUPS):
      for i in range(pages_in_group):
          prod = relu(dot(qt, keys))          # [4,192]
          store(ws[(row, g)], prod, off=i*192)
      sync_block_set("cube","vector", 1+g)
      score = sum(load(ws[(row,g)]), axis=0)  # [2048]
      sort_1d_pack(score, TOPK=512)           # 2*512 候选
  # 9 组 -> 4 路 pair -> 2-3 路 final
  ```
- 右侧数字：workspace 144 MiB（512 行，fp32）、props 22 MiB、手工同步 **−18…−22.6%**
- 备注：解释"为什么不会漏解"：全局 top-512 必在各组 top-512 内（一句话，不展开证明）。

### S15 grouped 的同步与两个坑（2:00）

- 标题：**手写 sync_block 换来 20%，代价是编译补丁和一个 8 组的坑**
- 左图：`cube: dot g → set(1+g)` / `vector: wait(1+g) → sort g` 两条时间线
- 右侧三条风险（红色/黄色）：
  1. 事件 id 必须是编译期常量（`g` 静态），动态 `g` 会静默失效（capture 0.674）
  2. 8 组时第 8 组已在 `got_b`，不能当第三路再合一次（重复归并）
  3. 需要 bytecode-v4 补丁；失败自动退回自动同步
- 备注：这页讲"优化不是免费的"，并给出"失败只降级不抛错"的原则。

### S16 优化 6：prefill 16 行打包（3:00）

- 标题：**问题：同一页 K 被同一条请求的 64 行读 64 次**
- 左图（形状）：左边 64 个 `[4,128]` 各自读 K；右边 4 个 `[16,128]`，K 只读 4 次
- 中间代码（10 行）：
  ```python
  q0..q3 = load [16,128] per head
  for page in pages:
      keys = block_ptr(...) -> [128,192]
      prod  = relu(dot(q0, keys))
      prod += relu(dot(q1, keys))
      prod += relu(dot(q2, keys))
      prod += relu(dot(q3, keys))
      store(Out + rows*width + columns, prod)   # [16,192]
  ```
- 右侧账：K 129 MiB → **8.1 MiB**（一个 64 行请求）；AI **4 → 64 FLOP/B**；
  实测 1024 行 case **944.6 us vs CANN 1186.4 us**
- 底部小字：`GROUP_ROWS=16` 是 UB 决定的（~112 KiB / 192 KiB），32 行装不下
- 备注：强调"打包只改 K 读几次，写回地址和逐行完全一样，所以结果逐位相同"。

### S17 优化 7：少发射（2:00）

- 标题：**问题：512 行的 batch 被切成 80 次发射；top-k 还多绕 1 次**
- 左图（形状）：16/32 行一块 → 80 个 "score+topk"；右边 1 个 chunk
- 代码（6 行）：
  ```python
  chunk_rows = min(rows, 512MiB // (width*4))       # ~7900
  chunk_rows = min(chunk_rows, 128MiB // 20480)     # 6553
  ```
- 右侧三行：chunk 预算、top-k workspace 20,480 B/行、直连 segsort 3 次发射（4→3）
- 效果：top-k 186→130 us（128 行）、574→457 us（512 行）
- 备注：强调"小 batch 上一次发射就是大头；host 侧也是性能"。

### S18 优化 8：dql=1 复用 decode（1:30）

- 标题：**形状一样，就别维护第二套**
- 图：prefill 的 dql=1 chunk ≡ decode 的 workload（一行一请求、9 组）
- 闸门（代码 5 行）：
  ```python
  reuse = (max_query_len == 1 and dtype == bf16 and k == 512
           and width >= 15360 and rows >= 8 and heads <= 16)
  ```
- 效果：prefill 18 case bf16 均值 **1.289 → 1.360**；最弱 512×16896 **0.845 → 1.059**
- 备注：说明"没有 decode 模块时自动回退，代价是这几个 case 掉到 0.83–0.89"。

### S19 结果（2:30）

- 标题：**最终成绩：decode 1.03 / prefill 1.36，但弱项要说清楚**
- 左表：
  | | bf16 | int8 | 口径 |
  | --- | ---: | ---: | --- |
  | decode（14 形状） | 0.986 | 1.004 | 对 CANN，kernel；fp32 workspace；另次运行 1.008/0.999 |
  | prefill（18 case） | **1.377**（独立分支 1.305） | 1.457 | 工作分支含 decode 复用 |
- 右图（per-shape 条形图，形状）：128/256/512×16896 的 decode 1.0+，prefill dql=1 回退时 0.83–0.89
- 底部诚实说明：小 batch、int8 大 pool、prefill 的 dql=1 宽 bf16 仍是弱项
- 备注：不要只报均值；主动说弱项，可信度更高。

### S20 没落地的与教训（2:30）

- 标题：**五条走不通的路，和它们教我们的事**
- 五行（每条一句 + 一句教训）：
  1. 全融合（score+select 一个 kernel）→ 三级归并会 fault
  2. TensorView gather 喂 dot → 非 pow2 N / 不能喂 dot
  3. `tl.maximum(x,0)` → 三条向量指令还挡 fixpipe 融合；换 `libdevice.relu`
  4. 路由静默回退 → 测试全绿但测的是 fallback；必须断言路由
  5. 跨进程比性能 → ±5–12% 漂移；只认同进程交替 A/B
- 备注：这页是"工程方法"页，分享里最容易加分的部分。

### S21 三句话 / Q&A（1:30）

- 三行大字：
  1. **先算算术强度，再谈优化**：4 FLOP/B 的算子，省字节就是省时间
  2. **结构改动会让旧参数作废**：M/N 变了，unroll/lane 必须重扫
  3. **把 top-k 藏进打分**：融合不是把两个 kernel 塞一起，而是让排序与下一页的 dot 重叠
- 底部：文档入口（roadmap / walkthrough / optimizations / skill）+ 二维码占位
- 备注：留 3–5 分钟提问；提示可以现场打开 `docs/qsa_guide/ROADMAP.md`。

---

## 3. 生成后的自检清单

- [ ] 21 页，页序与 `script.md` 的编号一致
- [ ] 每页有页码、页脚、讲者提示
- [ ] 所有数字与本文一致（特别是 4 FLOP/B、144 MiB、−18…−22.6%、0.986/1.377/1.457）
- [ ] 代码块没有被自动换行截断，未改变语义
- [ ] 图全部是形状/文本框，可编辑
- [ ] 没有 brief 之外的结论
