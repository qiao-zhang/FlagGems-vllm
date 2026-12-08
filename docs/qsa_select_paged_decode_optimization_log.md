# QSA Select Paged Decode 优化迭代记录

> 对应文档：[`qsa_select_paged_decode_deep_dive.md`](./qsa_select_paged_decode_deep_dive.md)
>
> 硬件/软件环境（本次实测）：
> - 设备：Ascend 910B4（`num_aicore=20`，`num_vectorcore=40`，单 device）
> - Python 3.12.16 / torch 2.10.0 / torch_npu 2.10.0.post7 / triton-ascend 3.5.1
> - CANN 9.2.1，bishengir 随 CANN 提供
> - 基线 commit：`a5e719a`（工作区干净，除未跟踪的 `docs/qsa_*.md`、`temp.py`）

本文按“一次迭代 = 一次改动 + 一次验证”组织，每一节都记录 **改了什么 / 为什么这样改 / 结果 / 分析**，
并在每节末尾给出可复现的关键命令。所有数字均为本机实测，非估算。

---

## 0. 结论速览

| 指标（rows=512, columns=16896, bf16, kernel 模式） | 基线 | 最终 | 变化 |
| --- | --- | --- | --- |
| Gems 端到端 device 时间 | 4.627 ms | 2.709 ms | **-41%（1.71x）** |
| 其中 score kernel | 3.90 ms | 2.05 ms | **-47%（1.90x）** |
| 其中 Top-K（persistent segmerge） | 0.67 ms | 0.67 ms | 持平 |
| 相对 CANN `LightningIndexer` 的 SpeedUp | 0.243 | 0.417 | +72% |
| rows=64 device 时间 | 0.624 ms | 0.384 ms | -38% |
| rows=8 device 时间 | 0.089 ms | 0.065 ms | -27% |
| rows=1 device 时间 | 0.0309 ms | 0.0309 ms | 持平（已优于 CANN） |

**验收目标（kernel 模式的“全 shape 算术平均 SpeedUp”）对比如下**（详见 §7.1，共 14 个 shape）：

| dtype | 平均 SpeedUp 基线 | 平均 SpeedUp 最终 | 目标 |
| --- | --- | --- | --- |
| bf16 | 0.343 | **0.498** | 0.95 |
| int8 | 0.325 | **0.552** | 0.95 |

> **2026-11-26 更新**：prefill 的两项优化回流后，kernel 平均 SpeedUp bf16 0.498 → **0.605**、
> int8 0.552 → **0.593**（rows≥128 平均 0.425/0.371 → 0.569/0.463）。详见 §23。

结论：**本次收益几乎全部来自 score kernel 的结构改造**（工作项从 `(row, tile)` 改为
“一行 + 每页一次 dot”），kernel 模式平均 SpeedUp 提升约 1.45x（bf16）/ 1.70x（int8），
但离 0.95 仍有明显差距。差距集中在 `rows >= 128` 的大 batch 档（平均仅 0.40 / 0.37）：
这些档位耗时 75% 在 score kernel，而 score 目前被“单 block 单 DMA ~800 GB/s”卡住，
CANN 的单 kernel 融合实现（1.11 ms 里还包含 Top-K）等效带宽 ≥1.5 TB/s，至少是我们的 1.9 倍
（详见 §2.5 / §5 / §7.1）。

按 §7.1 的预算分析：要让 14-shape 平均到 0.95，等于要求 `rows >= 32` 的 12 个 shape
全部“贴近 CANN 打平”（平均 0.954），而大 batch 档受 DMA 上限约束、现实天花板约 0.7~0.85x。
所以**当前工具链下 0.95 的算术平均不可达，现实可达区间约 0.65~0.75**（需要 §14 的 ①/④ 落地）；
短期更合理的目标是“关键档位（rows ≥ 128）逐个 ≥0.9”。
Top-K 阶段的固定开销是下一阶段的主要目标，但本轮尝试的空段剪枝
在该工具链上没有产生收益（原因见 §3.2）。

**下一步的完整方向清单与行动计划见 §14**（page-major 复用 / 多流重叠 / stage-1 融合 /
custom op / 小额项，含收益估算、门禁条件和验收命令）。

---

## 1. 基线：先测量，再动手

### 1.1 正确性基线

```bash
TRITON_ALWAYS_COMPILE=1 pytest tests/test_qsa_select_paged_decode.py -sv
```

结果：`3 failed, 105 passed, 9 skipped`。
3 个失败全部是 `test_qsa_select_paged_decode_vs_vllm`，失败点是 **vLLM 参考实现自己编译失败**
（`arange's arguments must be of type tl.constexpr`，发生在 `vllm_qsa_select_paged_decode` 内部），
与本次改动无关，改动前后完全一致。后文所有正确性结论都以此为“已存在的失败”。

### 1.2 性能基线

```bash
python -m pytest -v -s benchmark/test_qsa_select_paged_decode.py --mode=kernel
python -m pytest -v -s benchmark/test_qsa_select_paged_decode.py --mode=operator
```

基线 bf16（`mode=kernel`，单位 ms，第二列是相对 CANN 的 SpeedUp）：

| rows | 1 | 8 | 32 | 64 | 128 | 256 | 512 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Torch (CANN) | 0.0368 | 0.0432 | 0.0931 | 0.1661 | 0.3065 | 0.5904 | 1.1229 |
| Gems | 0.0309 | 0.0894 | 0.3128 | 0.6238 | 1.1872 | 2.3427 | 4.6267 |
| SpeedUp | 1.190 | 0.483 | 0.297 | 0.266 | 0.258 | 0.252 | 0.243 |

int8 在 rows=512 时为 4.928 ms（0.196x）。

### 1.3 阶段拆分（关键，决定优化顺序）

用 `torch_npu.profiler` 抓取 device kernel 时间（脚本见 §9 的 `prof3.py`）：

| kernel | 时间（rows=512, bf16） | 占比 |
| --- | --- | --- |
| `_qsa_mqa_paged_score_dot_kernel` | 3.90 ms | 83% |
| `_psegmerge_seg_sort` | 0.47 ms | 10% |
| `_psegmerge_merge_final` | 0.10 ms | 2% |
| `_psegmerge_merge_level` | 0.08 ms | 2% |
| `_radix_hist_trivial_all` | 0.02 ms | <1% |

同时对比 CANN：`npu_lightning_indexer` 是**一个** `LightningIndexer` kernel，20 block，
rows=512 时 1.11 ms，**score + topk 全包**。所以差距几乎全在 score kernel 上。

### 1.4 定位 score kernel 的天花板

写了 3 个“只读 K、不做 dot”的探针 kernel，测同一份输入、同一遍历顺序下的纯读带宽
（`/tmp/opencode/exp_read.py`、`exp_read2.py`）：

| 探针 | grid | 读带宽 |
| --- | --- | --- |
| 纯读，BLOCK_N=128 | 20 program | 904 GB/s |
| 纯读，BLOCK_N=128 | 40 program | **1743 GB/s** |
| 纯读，BLOCK_N=128 | 160 program | 1778 GB/s |
| 纯读，BLOCK_N=64 × 4 个并发 load | 20 program | 1378 GB/s |

而 `torch.sum(x)` / `x.mul(2)` 在 133MB~1GB 上测得约 **1.14 TB/s**，说明 1743 GB/s 已经吃到 L2
（benchmark 里 `num_blocks=2712` → 唯一 K 数据只有 133 MB，被 512 个 request 反复命中）。

由这组数据得到两个重要事实：

1. **`num_aicore=20`、`num_vectorcore=40`**：纯读 kernel 能用到 40 个 AIV，所以 grid=40 就翻倍；
   带 `tl.dot` 的 kernel 只能用到 20 个 AIC，**一个 block 只发一个 DMA 时就是 ~45 GB/s/core**。
2. 因此带 dot 的 kernel 若“每页一次 load + 一次 dot”串行执行，理论下限 ≈ 1.64 GB / 800 GB/s ≈ 2 ms；
   想更快必须让 **多个 DMA 同时在飞**（多 buffer）或走真正的 MIX（AIV 取数 / AIC 计算）。

基线 3.90 ms 明显高于 2 ms，说明还有大量非带宽浪费（空转 tile、每 tile 重读 q、半张 tile 被 mask）。

---

## 2. 迭代 1：score kernel 改成“一行 + 每页一次 dot”

**改动文件**：`src/flaggems_vllm/runtime/backend/_ascend/ops/qsa_select_paged_decode.py`

### 2.1 改动内容

1. 工作项从 `(row, tile)` 改为 **`row` 外层 + `page` 内层**的两级 persistent 循环：
   - `q` / `visible` / `request` **每行只加载一次**（原来每个 tile 都重读，一行最多 176 次）；
   - `page` 循环上界改成 `cdiv(visible, PAGE_SIZE)`，**visible 之外的整页直接不存在**，
     不再“进循环 → 读 visible → 分支跳过”；
   - `page_table` 每页只读一次（原来每个 tile 读一次）。
2. `BLOCK_N` 从固定 128 改为 **页对齐**：`min(256, max(128, next_pow2(page_size)))`。
   page_size=192 → `BLOCK_N=256`，一页一次 `tl.dot`，而不是每页 2 个 tile（第二个 tile 只有 64/128 有效）。
3. grid 从 `(min(20, rows*tiles),)` 改为 `(min(rows, 20), max(1, 20 // min(rows, 20)))`：
   rows < 核数时把 **页维再切一刀**，让 rows=1/8 也能用满 20 个核。
4. 顺手修了深度解析文档 §10.10.1 的正确性隐患：
   `safe_page = min(max(physical_page, 0), num_pages - 1)`（原来只 clamp 下界，
   若 page_table 出现 `>= num_pages` 的正数会越界读）。

### 2.2 为什么这样改

- 文档 §10.1 / §10.3 的判断被实测证实：**每个工作项的固定开销（元数据加载 + cube/vector 同步）
  远比“多算了多少 MAC”重要**。把工作项从 176/行 降到 `ceil(visible/192)`/行 ≈ 65/行，
  同时把 q 的重读从 176 次/行降到 1 次/行，收益最大且改动局部。
- `BLOCK_N` 用页对齐而不是 192 这种非 2 次幂，是为了跨版本可移植（`tl.arange` 的 2 次幂要求）。

### 2.3 改之前的参数实验（支撑上面的选择）

`/tmp/opencode/exp_score.py`（旧 kernel，只改 BLOCK_N/grid，rows=512）：

| 配置 | score 时间 |
| --- | --- |
| BLOCK_N=64（3 tile/页） | 5786 us |
| BLOCK_N=128（2 tile/页，基线） | 3984 us |
| BLOCK_N=256（1 tile/页） | 2267 us |
| BLOCK_N=512（1 tile/页，更多 padding） | 2882 us |
| BLOCK_N=256, grid=40 / 80 | 2191 / 2112 us |
| BLOCK_N=256, num_warps=2 / 8 | 2236 / 2254 us |

`/tmp/opencode/exp_v2.py`（新结构，row/page 两级循环，rows=512）：

| 配置 | score 时间 |
| --- | --- |
| BLOCK_N=256, grid=(20,1) | 2064 us |
| BLOCK_N=256, grid=(40,1) / (80,1) | 2093 / 2075 us |
| BLOCK_N=128, grid=(20,1) | 2039 us |

要点：新结构下 128 和 256 基本等价（说明此时已接近“每页一次 DMA”的带宽下限），
所以选 256（每次 dot 覆盖整页、尾页 mask 少）；grid 超过 20 没有收益（见 §2.5 的解释）。

### 2.4 结果

device 时间（profiler，rows=512, bf16）：

| kernel | 迭代前 | 迭代后 |
| --- | --- | --- |
| score | 3.90 ms | **2.05 ms**（1.90x） |
| topk 合计 | 0.67 ms | 0.67 ms |
| 总计 | 4.63 ms | **2.71 ms**（1.71x） |

`mode=kernel` 全量（bf16）：

| rows | 1 | 8 | 32 | 64 | 128 | 256 | 512 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gems 基线 | 0.0309 | 0.0894 | 0.3128 | 0.6238 | 1.1872 | 2.3427 | 4.6267 |
| Gems 迭代1 | 0.0313 | 0.0659 | 0.1974 | 0.3980 | 0.7221 | 1.4083 | 2.7062 |
| SpeedUp | 1.151 | 0.674 | 0.462 | 0.413 | 0.418 | 0.422 | 0.404 |

### 2.5 分析：为什么卡在 ~800 GB/s

- 新结构 2.05 ms 对应 1.64 GB / 2.05 ms ≈ **800 GB/s**，与 §1.4“grid=20 纯读 904 GB/s”基本吻合，
  说明 kernel 已经到“**单 block 单 DMA 串行**”的上限，dot 本身不是瓶颈（一次 dot ≈ 0.07 us 的计算量）。
- grid 从 20 加到 40/80 没用，因为这是 **persistent kernel**：每个 block 处理一整天的工作，
  同核上的第二个 block 只能等第一个跑完（cubin 级别的“一核一 block”），所以不会变成 2 个并发 DMA。
- 纯读探针能到 1743 GB/s，正是因为它只用 AIV、40 个 block = 40 个核。
  这条差距是后续所有“负结果”的根源（§5）。

### 2.6 正确性

```bash
TRITON_ALWAYS_COMPILE=1 pytest tests/test_qsa_select_paged_decode.py -sv
# -> 3 failed(vs_vllm 预存在), 105 passed, 9 skipped
```

---

## 3. 迭代 2：Top-K 侧的两处小改动

**改动文件**：`src/flaggems_vllm/runtime/backend/_ascend/ops/persistent_topk.py`、
`qsa_select_paged_decode.py`

### 3.1 TLE 路由的 `rows` 边界改为闭区间（有效）

`_select_topk()` 原来是 `rows < _TLE_TOPK_MAX_ROWS`（即 ≤63 走 TLE），
但 TLE 的 segsort 快路实际覆盖 `rows <= 64`。实测（rows×16896 列，只测 Top-K 阶段）：

| rows | persistent | TLE decode |
| --- | --- | --- |
| 64 | 110.5 us | **74.0 us** |
| 65 | **117.6 us** | 125.1 us |
| 128 | **195.5 us** | 257.8 us |
| 256 | **348.8 us** | 445.3 us |
| 512 | **655.6 us** | 811.5 us |

→ 改成 `rows <= _TLE_TOPK_MAX_ROWS`。只影响 rows=64（benchmark 里恰好有这一档），
rows=64 总时间 0.398 → 0.384 ms。65 行以上仍走 persistent（与文档 §10.5 的结论一致）。

### 3.2 `persistent_topk` 段排序跳过纯空段（本环境**无收益**，保留）

改动：`_psegmerge_seg_sort` 的判定从 `if n_eff > TOPK:` 改为
`if n_eff > TOPK and seg * SEG < n_eff:`，空段只写 `nv=0`（合并层本来就处理空 way，
`_psegmerge_half_seg_sort` 已有同样先例）。

期望：columns=16896(segs=5)、visible∈[8192,16896] 时约 1.3/5 ≈ 26% 的段是纯空段，
段排序应省 ~20%。

实测（`/tmp/opencode/exp_topk2.py`，`do_bench_npu` 按 kernel 名过滤）：

| visible | total | `_psegmerge_seg_sort` |
| --- | --- | --- |
| 600（只有 1 段有数据） | 614 us | 431 us |
| 8448 | 653 us | 460 us |
| 12544 | 652 us | 460 us |
| 16896（5 段全有数据） | 666 us | 461 us |

**结论：段排序的时间与“真正要排序的段数”几乎无关**（1 段 431us vs 5 段 461us），
说明该 kernel 的耗时是 **每个 task 的固定开销**（UB buffer 绑定 + `tl.debug_barrier()` +
`sort_1d_pack` op 调用），不是排序元素量。这也解释了为什么加了 skip 分支后耗时完全不变
（分支内的 `tle.dsa.ascend.raw(..., out=...)` 很可能被编译器按“有无副作用”提到分支之外）。

处理：**保留**该改动（语义更严谨、对其他后端/未来工具链可能有效、实测无回归），
但在报告里明确“本工具链上无收益”，不再投入。真正要动 Top-K 得减少 task 数量
（例如按实际 `max(visible)` 选 `segs`，需要 device 侧规约）或换算法，属于下一阶段工作。

其它 Top-K 侧实验（无收益，未落地）：

- `_PSEGMERGE_GRID` 20 / 40 / 80：segsort 909 / 462 / 464 us（40 已是拐点，80 仅再省 3% 总量，噪声内）。
- 强制 rows=512 走 TLE：812 us（比 persistent 的 656 us 慢），维持原判据。

### 3.3 正确性

同 §2.6（Top-K 两条路径都在测试里各跑一遍：`--topk_path` 的 `tle` / `persistent`）。

---

## 4. 迭代 3：全选 / 欠填的零计算路径（文档 §10.2）

**改动文件**：`qsa_select_paged_decode.py`、`tests/test_qsa_select_paged_decode.py`

### 4.1 改动

1. **批级**：`columns <= block_topk` 时，所有可见列必然全部入选，输出就是
   `[0, visible) + (-1) 填充`，与分数无关。新增 `_fill_visible_indices` 小 kernel，
   直接返回，**跳过 logits 分配、score kernel 和 Top-K**。
2. **行级**：score kernel 里把 `if visible > 0:` 改成 `if visible > block_topk:`。
   可见列不超过 `block_topk` 的行，Top-K 两个后端都会走 trivial 分支（不读 logits），
   所以打分是纯浪费；跳过它（logits 留旧值，两个后端都是 length-aware，安全）。
3. 新增测试 `test_qsa_select_paged_decode_all_columns_selected`：
   `max_pages=16, page_size=16 → columns=256 <= block_topk=512`，校验
   “选中数 == visible、下标集合 == arange(visible)、其余全为 -1”。

### 4.2 为什么

- 这是文档里唯一“数量级”级别的优化点：短上下文（`columns <= block_topk`）从
  “ms 级”降到“一次 fill kernel（几十 us）”。
- 生产 trace（visible ≥ 8192）不会命中批级路径，但**混合 batch**（部分行短上下文）会命中行级路径，
  且行级路径与 §2 的页循环天然兼容（`visible > block_topk` 是标量比较）。

### 4.3 结果

- 新增测试通过；`underfilled` / `mixed_fill_rows` 等原有边界测试仍通过。
- benchmark 的生产 shape 不命中该路径，因此 §7 的总表不含此项收益。

---

## 5. 负结果记录（避免后人重复踩坑）

以下都做了真实实验，全部失败，命令和结论一并记录。

| 尝试 | 做法 | 结果 | 结论 |
| --- | --- | --- | --- |
| 向量化 score（不用 dot） | 逐 head `sum(keys * q[h], axis=1)`，40 AIV | **83 GB/s**（19.7 ms） | Ascend 上沿“连续轴”归约很慢，不可用 |
| 转置加载 K + axis=0 归约 | `load(dims[:,None] + offs[None,:]*stride)` | BN=128 编译 UB 溢出；BN=64 只有 176 GB/s | 跨步 load 退化成低效访问 |
| dot 方向互换 | `dot(keys, trans(qt))`，归约 axis=1 | 2049 us（与 2046 持平） | 换方向无收益，说明瓶颈不是 trans |
| 编译选项 | `multibuffer` / `enable_ubuf_saving` / `disable_auto_cv_work_space_manage` / `unit_flag` / `sync_solver` / `auto_bind_sub_block` | 1993~2052 us（±2%） | 自动 MIX 没有把 load 真正放到 AIV |
| 每页 3 个 64 列 load（并发） | 3 个 `tl.load` + 3 个 `tl.dot`/页 | **5978 us**（275 GB/s） | 小而多的 dot 反而更慢 |
| 手动 prefetch（旋转 buffer） | 循环携带 `k_cur/k_nxt`，预取距离 2 | bishengir **SIGABRT** | 该编译器版本不支持这种 loop-carried tensor |
| 每迭代 2 页 2 个 dot | 两个独立 load + 两个 dot | bishengir **SIGSEGV** | 同上；同一循环体里“两路 mmad 输入”编译器崩 |
| Top-K 空段剪枝 | 见 §3.2 | 无变化 | task 固定开销主导 |

纯读探针的正向信息（也是唯一还没被利用的）：

- `grid=40`（40 AIV）纯读 1743 GB/s，`grid=20` 只有 904 GB/s；
- 同一 block 内 4 个 64 行并发 load（`unroll=4`）= 1378 GB/s @ grid=20。

也就是说：**只要能让一个 block 同时持有 2 个以上在飞的 K DMA，score 就能再快 1.5~2x**。
在 Triton 层面可行的两条路（都需要更大改动，留作后续）：

1. 用 `triton.language.extra.cann.extension as al` 写显式 MIX kernel（参照本仓库
   `lightning_indexer.py` 的 `al.sync_block_set/wait` 模式）：AIV 负责 GM→UB 的搬运，
   AIC 只做 dot，二者靠 workspace + 显式同步解耦；
2. 用 `tle.dsa.to_buffer(bind_buffer=UB)` 把 K 显式落到 UB 再喂给 dot，
   迫使编译器走“AIV 取数 → UB → L1”的路径（需要验证 UB→L1 是否免费）。

---

## 6. 最终正确性验证

```bash
TRITON_ALWAYS_COMPILE=1 pytest tests/test_qsa_select_paged_decode.py -sv
```

结果：

```
3 failed, 106 passed, 9 skipped
FAILED tests/test_qsa_select_paged_decode.py::test_qsa_select_paged_decode_vs_vllm[shape0]
FAILED tests/test_qsa_select_paged_decode.py::test_qsa_select_paged_decode_vs_vllm[shape1]
FAILED tests/test_qsa_select_paged_decode.py::test_qsa_select_paged_decode_vs_vllm[shape2]
```

- 3 个失败与基线完全一致，失败点在 **vLLM 参考实现自身编译**
  （`arange's arguments must be of type tl.constexpr`），不是本仓库算子；本仓库算子输出
  与 fp32 参考（capture ratio / strict set / 结构校验）在 bf16、int8、dql=1/2/4、
  heads=4/8、多列宽、欠填/混合填充、两条 Top-K 后端上都通过。
- 新增用例：`test_qsa_select_paged_decode_all_columns_selected`（§4）。

顺带跑的静态规则检查（`NO_TORCH_COMPUTE_FALLBACK`）：

```bash
python tools/ci_checks/check_no_torch_fallback.py \
  src/flaggems_vllm/runtime/backend/_ascend/ops/qsa_select_paged_decode.py \
  src/flaggems_vllm/runtime/backend/_ascend/ops/persistent_topk.py
# checked 2 files, 0 violation(s)
```

---

## 7. 最终性能（对比基线）

> 下文每个 run 都覆盖 benchmark 文件里的 **全部 14 个 shape**（10 个 2712-block pool 档 + 4 个 512-block pool 档）。
> “平均”一行是这 14 个 shape 的**算术平均**（`sum(x)/14`，不是调和平均、不按延迟加权），
> 也就是仓库验收口径 `SpeedUp = latency_vllm_baseline / latency_flaggems` 的平均值。
>
> Torch（CANN）这一列的 latency 在不同 run 之间有 ±3% 抖动，所以“SpeedUp”取各自 run 的实测比值，
> 不严格等于同表两列相除。

### 7.1 `--mode=kernel`（纯 device kernel 时间，CANN 为 Torch 基线）

bf16（14 shape 算术平均：**0.343 → 0.498**，提升 1.45x）：

| rows | pool | Torch 基线 (ms) | Gems 基线 (ms) | Gems 最终 (ms) | SpeedUp 基线 → 最终 |
| --- | --- | --- | --- | --- | --- |
| 1 | 2712 | 0.0368 | 0.0309 | 0.0299 | 1.190 → **1.196** |
| 8 | 2712 | 0.0432 | 0.0894 | 0.0656 | 0.483 → **0.659** |
| 32 | 2712 | 0.0931 | 0.3128 | 0.2046 | 0.297 → **0.466** |
| 53 | 2712 | 0.1369 | 0.4786 | 0.3009 | 0.286 → **0.464** |
| 56 | 2712 | 0.1446 | 0.4998 | 0.3116 | 0.289 → **0.473** |
| 64 | 2712 | 0.1661 | 0.6238 | 0.3836 | 0.266 → **0.448** |
| 128 | 2712 | 0.3065 | 1.1872 | 0.7403 | 0.258 → **0.426** |
| 256 | 2712 | 0.5904 | 2.3427 | 1.3759 | 0.252 → **0.414** |
| 320 | 2712 | 0.7156 | 2.8298 | 1.7362 | 0.253 → **0.412** |
| 512 | 2712 | 1.1229 | 4.6267 | 2.7337 | 0.243 → **0.414** |
| 32 | 512 | 0.0874 | 0.3070 | 0.1916 | 0.285 → **0.450** |
| 128 | 512 | 0.2727 | 1.1557 | 0.7434 | 0.236 → **0.382** |
| 256 | 512 | 0.5296 | 2.2617 | 1.4273 | 0.234 → **0.385** |
| 512 | 512 | 1.0245 | 4.5371 | 2.7066 | 0.226 → **0.380** |
| **平均（14 shape）** | — | **0.3764** | **1.5202** | **0.9251** | **0.343 → 0.498** |

int8（14 shape 算术平均：**0.325 → 0.552**，提升 1.70x）：

| rows | pool | Torch 基线 (ms) | Gems 基线 (ms) | Gems 最终 (ms) | SpeedUp 基线 → 最终 |
| --- | --- | --- | --- | --- | --- |
| 1 | 2712 | 0.0407 | 0.0343 | 0.0306 | 1.186 → **1.360** |
| 8 | 2712 | 0.0783 | 0.1159 | 0.0654 | 0.676 → **1.221** |
| 32 | 2712 | 0.1188 | 0.3749 | 0.2118 | 0.317 → **0.557** |
| 53 | 2712 | 0.1586 | 0.6525 | 0.3230 | 0.243 → **0.486** |
| 56 | 2712 | 0.1568 | 0.6564 | 0.3236 | 0.239 → **0.502** |
| 64 | 2712 | 0.1721 | 0.7894 | 0.3859 | 0.218 → **0.458** |
| 128 | 2712 | 0.2816 | 1.4942 | 0.7506 | 0.188 → **0.385** |
| 256 | 2712 | 0.5374 | 2.7798 | 1.4246 | 0.193 → **0.369** |
| 320 | 2712 | 0.6208 | 3.3960 | 1.7116 | 0.183 → **0.360** |
| 512 | 2712 | 0.9635 | 4.9278 | 2.7170 | 0.196 → **0.351** |
| 32 | 512 | 0.1177 | 0.3565 | 0.2115 | 0.330 → **0.561** |
| 128 | 512 | 0.2917 | 1.5008 | 0.7416 | 0.194 → **0.385** |
| 256 | 512 | 0.5217 | 2.6856 | 1.3942 | 0.194 → **0.375** |
| 512 | 512 | 0.9601 | 5.1157 | 2.6997 | 0.188 → **0.356** |
| **平均（14 shape）** | — | **0.3585** | **1.7771** | **0.9279** | **0.325 → 0.552** |

**距离 0.95 的差距拆解**（用最终数据按档位再平均）：

| 档位 | bf16 平均 SpeedUp | int8 平均 SpeedUp |
| --- | --- | --- |
| `rows <= 8`（2 个 shape） | (1.196+0.659)/2 = **0.928** | (1.360+1.221)/2 = **1.291** |
| `32 <= rows <= 64`（5 个 shape） | **0.460** | **0.513** |
| `rows >= 128`（7 个 shape） | **0.402** | **0.369** |
| 全 14 shape | **0.498** | **0.552** |

也就是说：小 batch 已经接近/超过 0.95，**平均值被 `rows >= 128` 的大 batch 档拉到 0.4 左右**。
大 batch 档当前耗时里 score ≈ 75%、Top-K ≈ 25%，而 score 的上限是 §2.5 的 ~800 GB/s
（CANN 的单 kernel 融合实现 1.11 ms 里还含 Top-K，等效 ≥1.5 TB/s）。

**目标可行性（诚实结论）**：以 bf16 为例，14-shape 平均要 ≥0.95 需要 SpeedUp 总和 ≥13.3，
当前总和 6.97。拆开看：

| 档位 | shape 数 | 当前 SpeedUp 之和 | 当前平均 |
| --- | --- | --- | --- |
| `rows <= 8` | 2 | 1.855 | 0.928 |
| `32 <= rows <= 64` | 5 | 2.301 | 0.460 |
| `rows >= 128` | 7 | 2.813 | 0.402 |

- 若只想靠大 batch 档补：需要它的 7 个 shape 平均到 **1.31**（比 CANN 快 31%），不现实；
- 若中 + 大两档一起提：`1.855 + 12·s = 13.3` → **s ≈ 0.954**，也就是
  **其余 12 个 shape 全都要贴近 CANN 打平**。

而本机纯读探针（40 AIV、grid=40）的上限是 1743 GB/s ≈ 0.94 ms / 1.64 GB；大 batch 档即使
把 score 做到“纯读上限”并保留 0.35~0.65 ms 的 Top-K，也只有 1.3~1.6 ms，
对 CANN 1.13 ms 约为 **0.7~0.85x**。所以：

- **0.95 的“全 14-shape 算术平均”在当前工具链下不可达**（它等价于“所有档位≈CANN 打平，
  且大 batch 档还要略胜”）；现实可达区间约 **0.65~0.75**（需要 §8 第 1 项 + Top-K 减 task）；
- 更有意义的口径是“关键档位（rows ≥ 128）逐个 ≥0.9”或“大 batch 平均 ≥0.9”，
  前提是先和 CANN 的单 kernel 融合实现打平 —— CANN 把 score、分段排序、归并、unpack
  全塞进了一个 `LightningIndexer` kernel，而我们至少要发 2~5 个 kernel。

### 7.2 `--mode=operator`（端到端 wall time，含 host 开销）

bf16（14 shape 算术平均：**0.276 → 0.362**）：

| rows | pool | Torch 基线 (ms) | Gems 基线 (ms) | Gems 最终 (ms) | SpeedUp 基线 → 最终 |
| --- | --- | --- | --- | --- | --- |
| 1 | 2712 | 0.2577 | 0.7582 | 0.7234 | 0.340 → **0.419** |
| 8 | 2712 | 0.2263 | 0.6771 | 0.7047 | 0.334 → **0.291** |
| 32 | 2712 | 0.2068 | 0.6809 | 0.6812 | 0.304 → **0.304** |
| 53 | 2712 | 0.1999 | 0.6673 | 0.6752 | 0.300 → **0.306** |
| 56 | 2712 | 0.2048 | 0.6674 | 0.6688 | 0.307 → **0.306** |
| 64 | 2712 | 0.2173 | 0.7600 | 0.6704 | 0.286 → **0.303** |
| 128 | 2712 | 0.3122 | 1.2113 | 0.7929 | 0.258 → **0.394** |
| 256 | 2712 | 0.5921 | 2.3326 | 1.4010 | 0.254 → **0.428** |
| 320 | 2712 | 0.7213 | 2.8533 | 1.7393 | 0.253 → **0.425** |
| 512 | 2712 | 1.1486 | 4.5997 | 2.7434 | 0.250 → **0.429** |
| 32 | 512 | 0.1877 | 0.6585 | 0.6681 | 0.285 → **0.307** |
| 128 | 512 | 0.2899 | 1.2290 | 0.7239 | 0.236 → **0.387** |
| 256 | 512 | 0.5225 | 2.2527 | 1.3871 | 0.232 → **0.388** |
| 512 | 512 | 1.0313 | 4.5527 | 2.6867 | 0.227 → **0.382** |
| **平均（14 shape）** | — | **0.4370** | **1.7072** | **1.1619** | **0.276 → 0.362** |

int8（14 shape 算术平均：**0.382 → 0.511**）：

| rows | pool | Torch 基线 (ms) | Gems 基线 (ms) | Gems 最终 (ms) | SpeedUp 基线 → 最终 |
| --- | --- | --- | --- | --- | --- |
| 1 | 2712 | 0.4774 | 0.6942 | 0.6717 | 0.688 → **0.670** |
| 8 | 2712 | 0.4065 | 0.6905 | 0.6739 | 0.589 → **0.602** |
| 32 | 2712 | 0.3896 | 0.6764 | 0.6798 | 0.576 → **0.597** |
| 53 | 2712 | 0.3921 | 0.7206 | 0.6614 | 0.544 → **0.602** |
| 56 | 2712 | 0.3932 | 0.7266 | 0.6673 | 0.541 → **0.607** |
| 64 | 2712 | 0.3904 | 0.8842 | 0.6610 | 0.442 → **0.610** |
| 128 | 2712 | 0.3893 | 1.6694 | 0.7990 | 0.233 → **0.510** |
| 256 | 2712 | 0.5377 | 2.9581 | 1.4160 | 0.182 → **0.377** |
| 320 | 2712 | 0.6360 | 3.7606 | 1.7479 | 0.169 → **0.362** |
| 512 | 2712 | 1.0030 | 5.2315 | 2.7702 | 0.192 → **0.350** |
| 32 | 512 | 0.3960 | 0.6876 | 0.6702 | 0.576 → **0.608** |
| 128 | 512 | 0.3955 | 1.6374 | 0.7646 | 0.242 → **0.534** |
| 256 | 512 | 0.5380 | 2.9862 | 1.4020 | 0.180 → **0.378** |
| 512 | 512 | 0.9703 | 4.9260 | 2.7662 | 0.197 → **0.349** |
| **平均（14 shape）** | — | **0.5225** | **2.0178** | **1.1679** | **0.382 → 0.511** |

operator 模式的两个要点：

1. `rows <= 64` 时仍停在 **0.66~0.72 ms**（基线也是 0.67~0.76 ms）。此时 device 时间只有
   0.03~0.38 ms，剩下的 ~0.6 ms 是 **host 侧 Triton launch 开销**（每次调用要发
   score + Top-K 的 3~5 个 kernel，单次 launch ~0.13 ms）。CANN 基线是单个 aclnn 调用
   （~0.2 ms），所以小 batch 的端到端差距主要在这里，属于“减少 kernel 数量 / 预热 graph”
   范畴，与本次 device 优化正交。
2. 因此 **operator 平均（0.362 / 0.511）低于 kernel 平均（0.498 / 0.552）**：device 优化被
   固定的 host 开销“稀释”了。要把 operator 平均也拉起来，必须同时做“减 kernel 数/graph 化”。

---

## 8. 后续建议（按预期收益 / 成本排序）

> 本节是第 2~4 轮迭代结束时的初步建议；**最终的方向清单、估算和行动计划见 §14**（§12/§13
> 的实测已把其中两条判为无效/受阻）。保留本节以记录当时判断。

1. **score 的显式 MIX（AIV 取数 + AIC dot）**：唯一能把 score 从 2.05 ms 推到 ~1.0 ms 的路径
   （§5 已给出两个可行切入点）。预期 rows=512 总时间 2.73 → 1.7 ms。
2. **`decode_query_len > 1` 按 request 打包（文档 §10.6）**：把 `DQL×HEADS` 塞进 M=16，
   K 只读一次，dql>1 时 2~4x；对生产 dql=1 无影响，但对 MTP/spec decode 收益最大。
3. **Top-K 减少 task 数**：段排序的耗时是“每 task 固定开销”，所以按 `max(visible)` 缩小 `segs`
   （需要 device 侧规约 + 动态 grid）或换更粗的 SEG 才有意义，而不是继续在段内做剪枝。
4. **host launch 开销**：小 batch 端到端 0.67 ms，可考虑 CUDA/NPU graph 或减少小 kernel 数量
   （例如把 `_radix_hist_trivial_all` 合并进段排序 kernel）。
5. **`_get_logits` / Top-K workspace 缓存（文档 §10.9）**：当前按 `(rows, columns)` 精确缓存，
   生产 149 个 shape 时会各占一份；对 device 时间无影响，但影响显存与稳定性。
6. 文档 §10.5 的“按 `(columns, block_topk, rows)` 建 Top-K 路由表”：本轮只补了 `rows=64` 的边界，
   列宽维度的 crossover 未扫（columns=512/1280/4352/8448 没有跑），留待补测。

---

## 9. 复现命令与实验脚本

### 9.1 官方验证命令（本轮每次都跑）

```bash
# 正确性（强制重新编译，避免缓存掩盖问题）
TRITON_ALWAYS_COMPILE=1 pytest tests/test_qsa_select_paged_decode.py -sv

# 性能：kernel（纯 device 时间，mspti）
python -m pytest -v -s benchmark/test_qsa_select_paged_decode.py --mode=kernel

# 性能：operator（端到端 wall time）
python -m pytest -v -s benchmark/test_qsa_select_paged_decode.py --mode=operator

# 只跑新增/边界用例
TRITON_ALWAYS_COMPILE=1 pytest tests/test_qsa_select_paged_decode.py -sv \
  -k "all_columns_selected or underfilled or mixed_fill or unsupported or bad_output"
```

统计 §7 的“全 shape 算术平均”时，把两次 run 的日志保存下来再解析即可（`agg.py`/`agg2.py` 在 `/tmp/opencode`）：

```bash
python -m pytest -v -s benchmark/test_qsa_select_paged_decode.py --mode=kernel \
  | tee /tmp/opencode/base_bench_kernel.log      # 基线（git stash 后）
python -m pytest -v -s benchmark/test_qsa_select_paged_decode.py --mode=kernel \
  | tee /tmp/opencode/final_bench_kernel.log     # 改动后

# 逐 shape 打印 base/final 的 SpeedUp，并给出 14 个 shape 的算术平均
python /tmp/opencode/agg2.py /tmp/opencode/base_bench_kernel.log \
                             /tmp/opencode/final_bench_kernel.log
# -> ('torch.bfloat16','kernel'): n=14 ... speedup_base=0.3427 speedup_final=0.4978
```

也可以直接对上面的表格手工平均（每张表最后一行就是 `SpeedUp` 列 14 项的算术平均）。

### 9.2 剖析 / 实验脚本（都在 `/tmp/opencode`，不进入仓库）

| 脚本 | 作用 |
| --- | --- |
| `prof.py` | 造生产 shape 输入；`bench()` 事件计时；`full/score/topk` 三段拆分 |
| `prof_kernels.py` / `prof3.py` | `torch_npu.profiler` 抓 op_summary，看每个 kernel 的 device 时间 |
| `exp_score.py` | 旧 kernel 扫 `BLOCK_N` × grid × num_warps |
| `exp_v2.py` / `exp_v4.py` / `exp_v6.py` | 新结构（row/page 循环）扫 `BLOCK_N`、grid、编译选项、block_ptr |
| `exp_v3.py` / `exp_v9.py` | 向量化 score（axis=1 / 转置 axis=0）探针 |
| `exp_v10.py` / `exp_v11.py` | 每页多 tile 并发 load 的尝试 |
| `exp_v12.py` / `exp_v13.py` | 手动 prefetch / 每迭代 2 页（触发编译器崩溃） |
| `exp_read.py` / `exp_read2.py` | 纯读带宽探针（含 unroll 并发 load） |
| `exp_topk.py` / `exp_topk2.py` / `exp_topk3.py` / `exp_topk4.py` | Top-K 阶段：visible 扫描、按 kernel 名计时、TLE vs persistent、GRID 扫描 |
| `agg.py` / `agg2.py` | 解析 benchmark 日志，逐 shape 打印 torch/gems 延迟与 SpeedUp，并算 14-shape 算术平均 |

常用片段：

```bash
# 三段拆分（rows 可换 1/8/32/128/512）
python /tmp/opencode/prof.py 512

# 抓 kernel 级 device 时间
python /tmp/opencode/prof3.py 512
# 结果在 ./bm-ctyun-*_ascend_pt/**/mindstudio_profiler_output/op_summary_*.csv
# （跑完记得删除，避免污染 git 状态）

# 纯读带宽 / Top-K 后端对比
python /tmp/opencode/exp_read.py 512 128 40 4
python /tmp/opencode/exp_topk3.py
```

> 注意：`exp_*.py` 里的 kernel 是**实验副本**，只有结论落地到了仓库代码；
> 复现时以仓库代码 + 本文表格为准。

---

## 10. 变更清单

| 文件 | 变更 |
| --- | --- |
| `src/flaggems_vllm/runtime/backend/_ascend/ops/qsa_select_paged_decode.py` | score kernel 重写为 row/page 两级 persistent 循环 + 页对齐 `BLOCK_N` + 小 batch 页维切分 + `safe_page` 上界 clamp；新增 `_fill_visible_indices` 全选快路；行级 `visible > block_topk` 跳过；TLE 路由 `rows <= 64`；模块/函数文档同步 |
| `src/flaggems_vllm/runtime/backend/_ascend/ops/persistent_topk.py` | `_psegmerge_seg_sort` 跳过 `seg*SEG >= n_eff` 的纯空段（本环境无实测收益，保留） |
| `tests/test_qsa_select_paged_decode.py` | 新增 `test_qsa_select_paged_decode_all_columns_selected`（`columns <= block_topk` 快路） |
| `docs/qsa_select_paged_decode_optimization_log.md` | 本文件 |

---

## 11. 与人工分析的对照（Top-K 替换 / fixpipe / TLE 手工 MIX）

三条人工分析都指向“prefill 目标”，本节用本轮实测逐条核对，并给出对 decode / prefill 的推论。

### 11.1 结论：`topk` 替换 `persistent_topk` 大部分 shape 衰退 —— **对**

实测（`columns=16896`, `k=512`, logits 已就绪，`do_bench_npu`；脚本 `/tmp/opencode/exp_prtopk.py`）：

| rows | `persistent_topk` | PR #6354 `topk` | 判定 |
| --- | --- | --- | --- |
| 1 | 16.4 us | **10.7 us** | topk 更好（微批） |
| 8 | 20.4 us | **10.7 us** | topk 更好 |
| 32 | 48.1 us | 52.9 us | 持平/略差 |
| 64 | **78.8 us** | 93.1 us | persistent 好 15% |
| 128 | 199.6 us | 195.3 us | 持平 |
| 256 | **349.2 us** | 378.4 us | persistent 好 8% |
| 512 | **658.1 us** | 753.8 us | persistent 好 13% |

`topk` 是“整行全排序 + 归并”，代价随行宽和行数增长；`persistent_topk` 的
segmerge 只对每个 4096 段排 `2*K` 个 proposal。所以 `topk` 只在 `rows <= 8`
（排序量小、kernel 少）时赢 —— 与 `qsa_select_paged_decode_dev.py` 里
`rows <= 8 → PR topk` 的路由一致。**结论：保持按 shape 路由，不要全局替换。**

### 11.2 CANN 用 fixpipe 做 L0C→L1 随路 relu/反量化/格式转换 —— **机制对，但对 decode 不是主因**

实测（`/tmp/opencode/exp_v14.py`，rows=512）：

| 变体 | 时间 |
| --- | --- |
| 现状（dot→fp32，Vector 上 relu+head-sum） | 2029 us |
| `tl.dot(..., out_dtype=tl.float16)`（把 L0C→UB 的输出减半） | 2042 us（无变化） |
| 去掉 relu（`sum(prod)` vs `sum(relu(prod))`，见 §5 v7 mode0/mode1） | 2064 → 2015 us（≈2%） |

说明 decode 的 score kernel **既不缺 Vector 算力，也不缺 L0C→UB 带宽**：它就是等 K 的 DMA。
CANN 的 fixpipe 融合真正带来的是“**能把 score 和排序塞进同一个 kernel**”（分数不出片上），
而不是让单条 dot 更快。这一点对 decode 只值 62 us（logits 写+读 50 MB），
对 prefill 才是数量级差别（见 §11.4）。

### 11.3 `tle.dsa.to_buffer(L1)` / `tile_cube_launch` 撞 `ConvertLinalgIRToBinary` —— **对，本轮也撞到了**

本轮的等价实验（§5）全部死在同一个阶段：

- 手动 prefetch（循环携带 `k_cur/k_nxt`）→ `bishengir-compile` **SIGABRT**；
- 每迭代 2 页 / 2 个 dot（同一循环体两路 mmad 输入）→ **SIGSEGV**；
- 仓库自带的 `lightning_indexer` TLE bytecode 路径在本机也编译失败
  （`[BytecodeToLinalgIRByBishengirOpt]`，即同一类 lowering 问题）。

**结论：当前 CANN 9.2.1 + bishengir 下，“手工 MIX / 手工 L1 流水”这条路不可用**，
不要把它当作近期方案；能编译的“片上复用”只有 `persistent_topk` 已经在用的那种
“TLE sort op 放在 `tl.range` 循环体里”的模式。

### 11.4 由此得到的真正优化方向（prefill 目标）

把三条合起来看，decode 与 prefill 的最优结构是**不同**的，而当前 benchmark 只有 decode 形状：

1. **decode（dql=1）已接近工具链上限。** score 2.05 ms 对“20 个 AIC、单 DMA 在飞”的
   纯读上限（1.82 ms）只差 12%；平均 SpeedUp 0.5 的天花板由此决定（§7.1）。
   本 benchmark 下剩下的招只有：
   - 把 stage-1（每 4096 列一段的 proposal 排序）融进 score kernel：省 62 us 流量 +
     有机会把 658 us 的段排序藏在 DMA 空隙里（风险：UB 预算、TLE 在循环体内只能用一次）；
   - page-major 反转索引复用 K（benchmark 的 2712 页池有 ~12 次/页复用；
     **生产不一定有这种复用，慎用**）。
2. **prefill（真正的目标）必须换成 GEMM 形状。** 现在这个 kernel 对 prefill 是结构性错的：
   M 维只放 4 个 head（dot 的 16 行里 12 行是零），且每个 query 行都重读一遍同一份 K。
   GEMM 形状是：**M = BM×heads（BM=16/32/64 个 query 行），K tile 只读一次**：
   - K 流量 /BM：rows=8192、BM=64 时 35 GB → 0.55 GB；
   - M 利用率 4/16 → 接近 1；
   - 每次 page 迭代从“喂 4 个 head”变成“喂 BM×4 个 head”——这同时把
     §2.5 那个“1.2 us/页/核”的 DMA 停顿摊薄掉。
   仓库里 `runtime/backend/_ascend/ops/indexer_gemm_score.py` 已经有同思路的实测记录
   （GLM indexer：14063 → 777 us，18.1x），可以直接借鉴其 tiling（`BM=64, BN=64,
   pool 分块 2048`）。
3. **prefill 下 logits 的 GM 往返是致命项，这正是 §11.2 的价值所在**：
   prefill 的 rows 远大于 decode，logits 是 `rows × columns × 4 B`。
   rows=2048 时就是 138 MB 写 + 138 MB 读（≈0.35 ms@800GB/s）；rows=8192 时约 1.1 GB。
   CANN 之所以一个 kernel 就够，就是因为它把“score → 分段排序 → 归并”留在片上。
   所以 prefill 版本必须**把 stage-1 proposal 生成融进 score kernel**，
   只输出 `2*K` 个 proposal / 段，而不是整行 logits。
4. **可先做的最小验证（不改 benchmark，改测试 shape 即可）**：
   `dql` 打包 = GEMM 形状的最小版（`M = DQL×heads = 4×4 = 16`，正好填满 dot 的 M）。
   现有测试已有 `(16, 2, 4, 128)`、`(8, 4, 4, 128)` 两组 shape，可用同一 harness
   对比 device time，验证“K 只读一次 + M 填满”的收益（预期 2~4x），再推到 BM=32/64。

> 建议：如果最终验收目标是 prefill，**benchmark 里必须补 prefill 形状**
> （`rows = 每 request 的 query 长度 × requests`，`dql > 1`，columns 保持 16896）。
> 当前 `QSA_DECODE_SCENARIOS_FP8` 全是 `decode_query_len=1`，无法测量 §11.4 的收益，
> 会持续把优化引向 decode 的天花板。

---

## 12. Ascend agent-skills 实践（`https://github.com/Ascend/agent-skills`）

按要求安装了官方 skills 并把其中的 API/方法论逐条试在本算子上，结论如下。

### 12.1 安装

仓库 61 个 skill，按本算子需要挑了 6 个（全局装，避免污染仓库）：

```bash
cd /tmp/opencode && git clone --depth 1 https://github.com/Ascend/agent-skills.git
mkdir -p ~/.config/opencode/skills
cp -r ascend-agent-skills/skills/{triton-operator-performance-optim,vector-triton-ascend-ops-optimizer,
      triton-operator-performance-eval,ascend-profiling-anomaly,triton-operator-code-review,
      triton-operator-shared,ascendc-operator-performance-optim} ~/.config/opencode/skills/
```

- 发现路径：`~/.config/opencode/skills/<id>/SKILL.md`（本项目也可以用 `.opencode/skills/`）。
- `triton-operator-shared` 没有 `SKILL.md`（只有 `references/`），但另外两个 skill 用
  `../triton-operator-shared/references/...` 引用它，必须作为**同级目录**一起装。
- 装完无需重启，`skill` 工具可直接 `skill("triton-operator-performance-optim")` 载入。

### 12.2 skill 里与本次相关的“新东西”

| 类别 | 内容 |
| --- | --- |
| 双缓冲 | `tl.multibuffer(t, size=2)` / `tl.compile_hint(t, "multi_buffer", 2)`（技能文档写成 `t = tl.multibuffer(t,2)`，实际 API 无返回值，必须当语句用） |
| 多 Vector Core | `tl.parallel(0, 2, bind_sub_block=True)` 把 post-dot 的激活/cast/store 分到 2 个 AIV |
| 加载提示 | `tl.load(..., care_padding=False)`（声称 5~10%）、`compile_hint(acc, "dot_pad_only_k")` |
| 编译选项 | `NPUOptions` 15+ 个：`enable_dynamic_cv_pipeline`、`enable_mixed_cv`、`tile_mix_cube_loop/vector_loop`、`set_workspace_multibuffer`、`enable_hivm_auto_cv_balance`、`optimize_epilogue`、`enable_reduce_sum_strength` … |
| 方法论 | “只相信 msprof”：`msprof op --kernel-name=K --aic-metrics=Default` 拿 `PipeUtilization/Memory/L2Cache` 计数器 |
| 反模式 | “循环内 if 分支 → 编译成 masked 操作”、“2D broadcast offset → addptr 多用户 assertion”、“连续访存才能触发大块 DMA”、“UB 预算要算上 offset/mask 数组” |
| prefill/大矩阵 | 对角线 grid 调度提升 L2、`BLOCK_M=128/256, BLOCK_N=256/128, BLOCK_K=256`、512B 对齐 |

### 12.3 逐项实测（rows=512，bf16，score kernel）

| 尝试 | 结果 | 结论 |
| --- | --- | --- |
| `tl.multibuffer(keys, 2)` | 编译失败：`BytecodeToLinalgIRByBishengirOpt: attempting to parse a byte at the end of the bytecode` | 与人工分析的第 3 条同源，**当前工具链不可用** |
| 同上 + `use_bytecode=False` | `ConvertLinalgIRToBinary: Dialect '' not found for custom op 'to'` | 另一条路也坏 |
| `care_padding=False` | 2029 → 2107 us（-4%） | 反而更慢 |
| 1D 全连续 load（`arange(0,192*128)`+reshape，无 mask） | 2060 us（2D 版 2065） | 当前 2D load 已被合并成大块 DMA，**不是 MTE2 粒度问题** |
| `make_block_ptr` 替代手工地址 | 2087 us | 无收益（且地址数组不是主因） |
| 15 个 `NPUOptions` 开关（`enable_dynamic_cv_pipeline` / `enable_mixed_cv` / `tile_mix_cube_loop=2,4` / `tile_mix_vector_loop=2` / `set_workspace_multibuffer=2` / `optimize_epilogue` / `enable_preload` / `enable_reduce_sum_strength` / `enable_nd2nz_on_vector` / `auto_tile_and_bind_subblock=False` / …） | 全部 2068~2080 us（基线 2072） | 编译器侧**没有任何开关**能改变这个 loop 的调度 |
| 每迭代 2 页、2 个 dot（`make_block_ptr` 版，规避 addptr 限制） | bishengir **SIGSEGV** | 一个循环体两路 mmad 输入编译器仍会崩 |
| 全页无 mask 快路（`BLOCK_N == PAGE_SIZE`，尾页单独处理） | **4477 us（2.2x 慢）** | `tl.arange(0,192)` 非 2 次幂 + 尾部 `if` 让代码生成退化，反向优化 |

### 12.4 真正的收获：msprof 硬件计数器（skill 的核心方法论）

```bash
msprof op --kernel-name=_qsa_mqa_paged_score_page_kernel \
          --output=/tmp/opencode/msprof_out python /tmp/opencode/drive.py 512
# -> OPPROF_*/PipeUtilization.csv / Memory.csv / L2Cache.csv / ArithmeticUtilization.csv
```

单 block、rows=512（kernel 2032 us）：

| 引擎 | 利用率 | 备注 |
| --- | --- | --- |
| AIC cube | **11%** | 算力完全不是瓶颈 |
| AIC MTE2（GM→L1） | **55%** | 主 DMA，活跃带宽 40 GB/s/core（×20 ≈ 800 GB/s） |
| AIC MTE1（L1→L0） | 41% | |
| AIC fixpipe（L0C→L1/GM） | 21% | 63.8 GB/s |
| AIC scalar | **78%** | 指令/地址/循环控制 |
| AIV vec | 24~26% | relu + head-sum |
| AIV MTE2 / MTE3 | 16% / 13% | |
| AIV scalar | **65~75%**，其中 wait ≈ 25% | |

其它：AIC 侧 `mte2_instructions=5398`、`mte1_instructions=12438`（每页约 3 条 MTE2 + 7.5 条 MTE1）、
L2 读命中率 79%、`GM_to_L1_datas` 每 block 199 MB（≈ 逻辑 K 82 MB 的 2.4 倍，值得单独复核）。

**解读**：没有任何一个引擎接近饱和（最高 scalar 78%、MTE2 55%），这是**流水线没有重叠、
每次迭代串行 load→MTE1→cube→fixpipe→vector→store** 的典型画像。它一次性解释了：

- 为什么带宽、grid、`BLOCK_N`、编译选项都不动（DMA 只占 55%，等的是别的）；
- 为什么“纯读探针”能到 1743 GB/s（无 dot 时 40 个 AIV 各自独立发 DMA，互不依赖）；
- 为什么所有软件流水/双缓冲尝试都失败（工具链无法表达，见 §12.3）。

### 12.5 由 skill 得到的三条可执行结论

1. **给工具链提 issue（带最小复现）**：`tl.multibuffer` 在 CANN 9.2.1 + triton-ascend 3.5.1
   两条 codegen 路径上都编不过；证据是本 kernel MTE2 仅 55%、AIV 有 25% 的 wait。
   这是 decode 侧唯一还有 1.5~2x 空间的地方（DMA 55%→90% 即可）。
2. **Triton 侧不再投入 decode 的流水优化**：15 个编译开关 + 5 种写法（multibuffer / 手动 prefetch /
   2 dot/迭代 / block_ptr / 无 mask 快路）全部无效或编译崩溃，当前 2.03 ms 就是这套代码生成的上限。
3. **prefill 直接按 skill 的 tiling 指南写 GEMM 形态**（与 §11.4 一致，且可以直接抄参数）：
   `BLOCK_M` 取 query 行数×heads（16 的倍数）、`BLOCK_N=256/128`、`BLOCK_K=256`、512B 对齐、
   大矩阵用对角线 grid 提 L2、post-dot 用 `tl.parallel(bind_sub_block=True)` 分到 2 个 AIV、
   以及 `compile_hint(acc, "dot_pad_only_k")`。这些在 decode 上都是噪声（epilogue 只占 2%），
   在 prefill 的 GEMM 形态里才会变成主要收益。

---

## 13. FlagTree PR #1156 / #1159 的 custom_op 评估

### 13.1 PR 提供了什么

`https://github.com/flagos-ai/FlagTree/pull/1156`（已合入 `triton_v3.5.x`）新增两个 Ascend custom op：

- `compare_scalar(src, scalar, cmpMode, count, out)`：把 UB 里的 FP16/FP32 与**标量**比较，
  输出**打包位掩码**（FP32 → `uint32[N/32]`），`cmpMode` 0..5 = LT/GT/EQ/LE/GE/NE，
  直接调 `vcmpvs_*`；不插流水屏障，顺序由调用方负责。
- `cast_int4_to_fp16`：int4→fp16 解包（与本算子无关）。

同系列 #1159（也已合入）提供 `GatherMask` / `Sort32` / `MrgSort`。

**本机 FlagTree 构建里这些 op 已经全部可用**（直接列 `custom_ops` 得到）：

```
compare_scalar, cast_int4_to_fp16,
gather_mask_builtin_pattern, gather_mask_custom_pattern,
sort32, mrgsort, sort_1d_pack, merge_exhaust_sort4, unpack_sort,
duplicate_bitwise_mask, pair_reduce_sum_continuous_mask,
gather_gm_to_l1, gather_gm_to_ub
```

而且**本仓库已经在用它们**，不是“待接入”状态：

| 文件 | 用到的 op | 用途 |
| --- | --- | --- |
| `ops/grouped_topk.py` | `sort32` / `gather_mask_custom_pattern` / `pair_reduce_sum_continuous_mask` / `duplicate_bitwise_mask` / `gather_mask_builtin_pattern` | MoE grouped top-k（每行 sort32 分组 → gathermask 取组内前 2 → 成对求和 → 注入 -inf → 再 sort32 → 取索引） |
| `ops/top_k_per_row_prefill.py` | `gather_mask_custom_pattern` / `sort_1d_pack` / `unpack_sort` | threshold pipeline 的 K2~K6：**按阈值打包位掩码 → GatherMask 压缩候选 → 只对候选做一次 sort** |
| `ops/sparse_flash_attention/pipeline.py` | `gather_gm_to_ub`（+ `gather_gm_to_l1`） | 按索引把分页 KV 行 gather 到 UB（AIV 侧），供后面的 dot 用 |

### 13.2 逐项对照到 QSA decode

| 候选用法 | 现状 / 实测 | 结论 |
| --- | --- | --- |
| **Top-K 用 `compare_scalar` + GatherMask 做“阈值过滤 + 压缩 + 只排候选”** | 这正是 `top_k_per_row_prefill` 的 threshold pipeline（K2~K6），已实现。rows=512、columns=16896、k=512 实测：**TLE(threhold) 812 us vs segmerge 658 us** | 对我们这个 shape **更慢 23%**；不是没实现，而是已经实现且输给了分段排序 |
| **`gather_gm_to_ub`（AIV 侧分页 gather）替代手工地址的 K load** | 试了：在 row/page 动态循环里 `make_block_ptr(idx=arange*PAGE_SIZE)` + `raw("gather_gm_to_ub", …)` + `tl.dot` → bishengir **SIGABRT**（`ConvertLinalgIRToBinary`） | 想法正确（这正是突破 800 GB/s 的关键），但当前 lowering 不支持“动态循环 + 非 2 次幂 block(192) + gather+dot”，与人工分析第 3 条同源 |
| **`pair_reduce_sum_continuous_mask` 做 head 求和（relu 后 4 头相加）** | decode 里 epilogue 只占 kernel 时间 ~2%（§12.3 实测） | decode 无收益；**prefill 的 GEMM 形态里值得用**（那时 epilogue 占比会显著上升） |
| **`sort32`/`mrgsort` 重写 Top-K** | 我们的 `_psegmerge_*` 已经通过 `sort_1d_pack` / `merge_exhaust_sort4`（底层就是 sort32/mrgsort4）在跑 | 无新增收益 |
| **`compare_scalar` 替换 score kernel 的 `live` 掩码** | 每页 4 个向量比较 + 3 个 AND，约 7 条指令/页；去掉掩码的变体反而慢 2.2x（§12.3） | 无收益 |
| **`cast_int4_to_fp16`** | 我们只有 bf16 / int8 | 无关 |

### 13.3 从 PR 里真正能拿走的三条

1. **“custom op = 直接调 CANN intrinsic + 不插屏障 + 调用方管顺序”** 是这个项目公认的“绕过 Triton
   codegen 短板”的机制。我们的两个硬约束（无法双缓冲、无法 fixpipe 融合）恰好都在 Triton 表达不了、
   而 CANN C 里很容易的范围内，所以**最终形态应该是给 score 内层写一个 custom op**
   （`qsa_page_score`：MTE2 双缓冲 GM→L1、MMAD、fixpipe 上做 relu/scale、AIV 做 head 求和），
   而不是继续在 Triton 里试开关。
2. **PR 最新版把 `cube_begin/cube_end` 删掉了（perf-neutral）**，说明“Cube 边界/顺序”要靠
   `sync_block_set/wait` 或 op 内部约定来表达 —— 而 `sync_block_*` 在我们的手动流水里正是编不过的那部分
   （§12.3）。所以短期不要指望“Triton 里手工排流水”。
3. **prefill 的 Top-K 已经吃到这波红利**（threshold + GatherMask + 一次 sort），QSA decode 没有；
   如果要为 prefill 做 QSA，应该直接把 `top_k_per_row_prefill` 的 threshold pipeline 复用到
   我们的 `block_indices` 输出上，而不是用 `persistent_topk` 的 segmerge。

### 13.4 优先级建议（在 §8 基础上更新）

| 优先级 | 事项 | 预期 |
| --- | --- | --- |
| P0（唯一能突破 decode 天花板） | 提 issue + 写 `qsa_page_score` custom op（或修复 `multibuffer` / `tile_cube_launch` lowering）；复现材料：§12.3 的 `tl.multibuffer` 失败 + §12.4 的 MTE2 仅 55% + §13.2 的 `gather_gm_to_ub` SIGABRT | score 2.03 → 0.9~1.1 ms，rows=512 总时间 2.7 → 1.6~1.8 ms（SpeedUp 0.42 → 0.63~0.70） |
| P1 | prefill 形态：GEMM（M=行数×heads）+ threshold-pipeline Top-K + `pair_reduce_sum` 做 head 归约 | 见 §11.4 |
| P2 | decode Top-K 换 threshold+compact 路线 | 实测更慢（812 vs 658 us），**不建议** |

---

## 14. decode 优化方向清单与行动计划

前提（本轮实测，rows=512 / columns=16896 / bf16，`--mode=kernel`）：

| 项 | 数值 | 出处 |
| --- | --- | --- |
| score kernel | **2.03 ms**（≈800 GB/s 有效带宽） | §2.4 / §12.4 |
| Top-K（persistent segmerge） | **0.66 ms** | §3.2 |
| 合计 | **2.71 ms**（CANN 1.13 ms，SpeedUp 0.42） | §7.1 |
| 纯读上限 | 904 GB/s @20 block；**1743 GB/s @40 block（40 AIV）** | §1.4 |
| score 的单元利用率 | cube 11% / MTE2 55% / MTE1 41% / fixpipe 21% / scalar 78%（含等待） | §12.4 |
| 页复用 | 2712 页池：45056 引用 → **~12 引用/页**（512-pool 场景 ~65） | 由 `page_table` 构造方式推算 |

三类方向：**少读 K（算法重排，不需要工具链）**、**跨 kernel 重叠/融合**、**突破单 block 单 DMA（必须动 FlagTree）**，
外加两类小额项（host 开销、Top-K 参数）。

### 14.1 Tier 1：少读 K —— 算法重排，不需要工具链

#### ① page-major 分组（把 K tile 在 M 维复用）

现在每个 `(row, page)` 都重读一次 K。同一物理页被多行引用（benchmark ~12 行/页）时，
可以“一页只 load 一次，M = 引用行数×4 heads（每 4 行凑一个 M=16 的 dot）”。

- 设计：小 kernel 建反向索引（`count[page]` 直方图 → 前缀和 → scatter `(row, lpage)` 到 `refs[base[p]..]`，
  33k 条）→ score kernel 按页遍历 `refs`，q 按引用行分散读（q 总量仅 2 MB，应常驻 L2）。
  **索引三段式的配方见 §15（PR #963 的 histogram→meta→scatter 与 keyed-scan 写法）**；
  注意桶数不能取 `next_pow2(num_pages)=4096`（实测 588us），要用原子版或两级直方图，
  **目标 ≤100us**。
- 估算：每页 1 次 load(≈1.1 us) + 3 个 dot(≈0.14 us) ≈ 1.5 us/页 → **score 2.03 ms → 0.25~0.4 ms**；
  rows=512 总时间 2.7 → **~1.0~1.3 ms**（SpeedUp 0.42 → 0.85~1.0）。
- 成本/风险：中高（新 kernel + 索引构建 + 索引 buffer 缓存）；每页多 12 次 q load / 12 次 store。
- ⚠️ **收益 ∝ 真实业务的页复用率**：benchmark 的 2712-block 池对 512 request 只有 5.3 页/请求，
  物理上必须共享；生产 vLLM 若页独占（无 prefix cache）则无收益 → **必须先测 §14.5 的 M0 门禁**。
- 兜底：`refs/page == 1` 时自动退回当前 kernel。

#### ② score 与 topk 多流重叠

score 用 AIC（cube 11%、MTE2 55%），topk 用 AIV（sort），现在是**串行两个 kernel**。按行分块：

```
score(c0) -> [ score(c1) || topk(c0) ] -> topk(c1)
```

- 估算：2 分块 ≈ **-12%**；4 分块 ≈ **-18%**（共享 AIV 会争抢，取低值）。
- **实现骨架已经现成**（来自 prefill，§20）：prefill 的 `_score(q, ..., offset=first, count)`
  就是"只给 `[offset, offset+count)` 行打分、写进 `logits[:count]` 视图"的窗口式入口，
  外层 `for first in range(0, rows, chunk_rows)` 串起 `score(chunk) → topk(chunk)`。
  decode 只要给 score kernel 加 `row_start/row_count`（现在只能全量），就能按块交错发射；
  顺带把 logits 缓冲从 `[rows, columns]`（512 行 ≈ 34MB）降到 `[chunk, columns]`（128 行 ≈ 8.6MB）。
- 成本：低（2 个 stream + 3 个 event，logits 用同一 buffer 的不同 row 切片）；风险：vLLM graph capture 的流语义、
  与 serving 侧 stream 的交互，需要在 `torch_device_fn` 里显式切换 stream 并在返回前同步。

#### ③ 把 stage-1 proposal 融进 score kernel

score 现在写满 25 MB logits，topk 再读回并做 2560 次段排序。让 score 按 4096 列（21.3 页）在 UB
攒分，直接调一次 `sort_1d_pack` 出 `2*K` proposal，省掉 logits 往返和整段 segsort。

- 估算：省 62 us 流量 + 把 470 us 段排序的一部分藏进 DMA 空档 → **-8~15%**。
- 约束：UB 峰值 16 KB(分数) + 16 KB(sort in) + 32 KB(提案) + 48 KB(K tile) ≈ 112 KB（可行）；
  一个循环体只能有 1 次 raw sort 调用（`_psegmerge_half_seg_sort` 的既有结论）；
  实现上要把“页循环”改成“段循环 + 段内页循环”。

### 14.2 Tier 2：突破“单 block 单 DMA”（必须动 FlagTree）

#### ④ `qsa_page_score` custom op（或修好 lowering）

按 §13.3 的模式，把 score 内层做成一个 custom op：MTE2 双缓冲 GM→L1、MMAD、fixpipe 上做 relu/scale、
AIV 做 head 求和。等价替代是修好 `tl.multibuffer` / `tile_cube_launch` / `sync_block_*` 的 lowering。

- 估算：score → **0.9~1.1 ms**（接近 1.7 TB/s），rows=512 总时间 2.7 → **1.6~1.8 ms**，SpeedUp **0.63~0.70**。
- 证据链（可直接用于提 issue）：`tl.multibuffer` 两条 codegen 路径都编不过（§12.3）、
  `gather_gm_to_ub` 在动态循环里 SIGABRT（§13.2）、15 个 `NPUOptions` 全 0 收益（§12.3）、
  msprof 显示 MTE2 仅 55% 且 scalar 侧 78% 是等待（§12.4）。

#### ⑤ `gather_gm_to_ub` 静态化重试（低成本探路）

把 score 改成**无动态外层循环**的“一 program 一 `(row,page)`”（`grid=(rows*max_pages)`，越界 early return，
block 形状恒定），再试 `gather_gm_to_ub + tl.dot`。SFA 能跑通正是因为它没有动态页循环（§13.2）。
- 成本：半天以内；成功等价于拿到 ④ 的一半收益，失败则把结论并入 ④ 的 issue 材料。

### 14.3 Tier 3：小额但确定

| # | 方向 | 预期 | 说明 / 风险 |
| --- | --- | --- | --- |
| ⑥ | ~~`@libentry()` 包 score / `_fill_visible_indices`~~ | **实测负优化（+30us），已回退** | §17.1 |
| ⑥' | 跳过 TLE ranges kernel（`visible_blocks` 当 row_ends） | operator rows≤64 **-18%**，平均 +6% | 已落地，§17.4 |
| ⑦ | `_PSEGMERGE_GRID` 40 → 80 | topk -3%（总量 -0.8%） | 实测 643 vs 664 us（§3.2） |
| ⑧ | 按 `max(visible)` 动态选 `segs` | 仅短上下文有效 | 生产 trace visible≥8192 仍是 5 段，无收益 |
| ⑨ | ~~host 侧清理~~ | **关闭**：每次 launch ≈137us 是地板，Python 侧只能省 5~10us | §17.2 |
| ⑩ | `decode_query_len > 1` 按 request 打包（文档 §10.6） | dql>1 时 2~4x | 对 decode 生产 dql=1 无影响，但 prefill/MTP 必需 |
| ⑪ | score kernel 改 **int32 寻址**（去掉 `safe_page` 的 `.to(tl.int64)`） | 1~3%，低风险 | 见 §15.3；`k_cache` 66.6M 元素 < 2^31 |
| ⑫ | `BLOCK_N` 加**设备/宽度包络回退**（借 prefill 的 `_score_block_n`：`_is_910b` + width 区间命中才用 256，否则退小 tile） | 910B 上无变化，换硬件/非常规 page_size 时不回退 | 见 §20；decode 现在只按 page_size 决定块宽，没有兜底 |
| ⑬ | rows ≤ 8 走 **PR #6354 sort topk** + `FILL_TAIL` 变体（可见列之外写 `-inf`，pr topk 会扫整行） | 设备 -6~8us、operator 少一次 launch（-137us）；rows=1/8 的 SpeedUp 1.20→~1.6、0.66→~0.74；**14-shape 平均仅 +0.015** | 来自 `qsa_select_paged_decode_dev.py`，见 §20；必须只在 rows≤8 启用该变体（大 batch 用全 tile 结构会退回 3.9ms 量级），并给测试加 `"pr"` 路径 |

### 14.4 已验证无效，不要再试

向量化 score（83 GB/s）、`care_padding=False`（更慢）、1D 全连续 load（无变化）、
`make_block_ptr`（无变化）、15 个 `NPUOptions` 开关（全 0）、手工 prefetch（SIGABRT）、
每迭代 2 页 2 dot（SIGSEGV）、全页无 mask 快路（2.2x 慢）、
`compare_scalar`+GatherMask 的 threshold Top-K（812 vs 658 us，且已在 `top_k_per_row_prefill` 实现）、
Top-K 空段剪枝（task 固定开销主导，无变化）。详见 §5 / §12.3 / §13.2。

### 14.5 行动计划（含门禁与验收）

> **状态（2026-11-25）**：M0、M1 已执行（§16）：复用率 rows≥128 达标、rows≤64 不达标；
> 索引构建 536us（未达 100us，但相对收益仍为正）；M1 失败（`gather_gm_to_ub` 只能在 SFA 的
> 手写 MIX 流水里用），⑤ 关闭。
> **顺序 1（⑥⑦⑨）也已执行（§17）**：⑥ 实测负优化已回退，⑨ 关闭（launch 地板 137us），
> ⑦ 保留；替代项「跳过 TLE ranges kernel」落地，operator 小 batch -18%、14-shape 平均 +6%。
> **①-a / ①-b 也已执行（§18）**：索引压到 461us（未达 150us：launch 地板 + rank 成本），
> grouped score kernel 的两版原型比现 kernel 慢 24~104x → **① 暂停**。
> **2026-11-26 交叉分析（§20）新增两项**：⑫ `BLOCK_N` 设备/宽度包络回退（来自 prefill）、
> ⑬ rows≤8 的 PR topk + `FILL_TAIL` 变体（来自 `qsa_select_paged_decode_dev.py`，平均 +0.015，排 P2）；
> 并把 ② 的实现骨架定为 prefill 的"窗口式 `_score(offset, count)` + chunk 循环"。
> 因此接下来的顺序是 **② → ③ → ⑫/⑬**，④ 依赖 FlagTree 的 lowering 修复（issue 材料已齐）。
> **2026-11-26 更新（§21）**：② 实测不可行（这套 runtime 不并发不同 stream 的 kernel，
> 连 torch 逐元素算子也一样）；⑪ 中性已回退；⑬ 实现并验证过，但 kernel +2% / operator -12%，
> 不采纳并已回退。**剩下只有 ③（先做 1 天可行性探针）和 ④。**

**M0（决策门，0.5 天）：测真实负载的页复用率**

```python
# debug 脚本（不进生产路径）：平均每个物理页被多少 (row, page) 引用
# refs_per_page = sum(ceil(visible_i / PAGE_SIZE)) / len(unique(physical pages used))
refs, used = 0, set()
for r in range(rows):
    n = int(visible_blocks[r])                     # dql == 1
    pages = (n + PAGE_SIZE - 1) // PAGE_SIZE
    refs += pages
    used.update(int(p) for p in page_table[r][:pages])
print("refs_per_page =", refs / max(len(used), 1))
```

- `refs_per_page >= 4` → ① 立项（最高收益）；
- `refs_per_page <= 1.2` → 跳过 ①，直接 ④/⑤；
- 顺带确认 benchmark 与生产是否一致（当前 benchmark ~12，512-pool ~65）。
- **同时验证索引构建 ≤100us**（§15.1 的 588us 是桶数过大导致的反例）；不达标则先按 §15.2 换原子版/两级直方图。

**M1（1 天，与 M0 并行）：⑤ 静态化 `gather_gm_to_ub` 探针**

成功 → 用 gather 版 score kernel 替换（预计 1.4~1.6 ms 级）；失败 → 结论并入 ④ 的 issue。

**M2（2~3 天，确定性收益）：② + ③ + ⑥ + ⑦ + ⑨**

预期：2.71 → **2.2~2.35 ms**（SpeedUp 0.42 → 0.48~0.51），operator 模式小 batch 明显改善。
每一步都独立可回退，按 ②→③→⑥ 的顺序做（② 最简单、③ 收益最大、⑥ 无风险）。

**M3（1~2 周）：按 M0 结果二选一**

- ① page-major：score 降到 0.25~0.4 ms，总计 **1.0~1.3 ms**（SpeedUp 0.85~1.0）；
- ④ custom op：总计 **1.6~1.8 ms**（SpeedUp 0.63~0.70），且对页复用率不敏感。

**每一步的验收口径（与 §6/§7 一致）**

```bash
TRITON_ALWAYS_COMPILE=1 pytest tests/test_qsa_select_paged_decode.py -sv   # 3 个 vs_vllm 失败为预存在
python -m pytest -v -s benchmark/test_qsa_select_paged_decode.py --mode=kernel
python -m pytest -v -s benchmark/test_qsa_select_paged_decode.py --mode=operator
python /tmp/opencode/agg2.py <base_log> <new_log>   # 14-shape 算术平均
```

> 口径提醒：即使 ①②③④ 全部落地，**“14-shape 算术平均 0.95”仍要求 rows 32~512 的 12 个 shape
> 全部 ≈ CANN 打平**（§7.1 的预算分析）。现实可达区间：②③⑥ 之后 0.48~0.51，① 或 ④ 之后 0.63~1.0（大 batch）。
> 建议把验收改成“关键档位（rows ≥ 128）逐个 ≥0.9”或“大 batch 平均”，并与 §11.4 的 prefill 目标分开考核。

---

## 15. FlagGems-vllm PR #963（fused_experts_impl 性能优化）的启发

`https://github.com/flagos-ai/FlagGems-vllm/pull/963`（open，`liuxiao0909c:fused_moe_opt`）是
MoE `fused_experts_impl` 的性能重构，主优化点是：

1. **gather 同一 expert 的行到连续 buffer，再做 gemm**；
2. 用 `grouped_matmul` 替 gemm；
3. 用 **`tl.histogram`** 统计每个 expert 的计数；
4. persistent kernel；
5. **用 int32 比较/寻址，不用 int64**；
6. 附带的工程细节：`SUPPORT_ATOMIC_MASK`（本 build 上带 mask 的 `atomic_add(value=1)` 不可用，
   要写成 `atomic_add(ptr + idx, mask.to(tl.int32))`）。

它的 `_moe_align_parallel` 正是一套**在真实硬件上跑通的“按 key 分组 + 建反向索引”配方**，
和我们 §14 的 ① page-major 是同一个问题（expert id ↔ physical page id）：

| PR #963 阶段 | 作用 | 我们的对应物 |
| --- | --- | --- |
| `_moe_align_chunkcount_kernel`（`tl.histogram` per chunk） | 统计每个 expert 的命中数 | 每个物理页被多少 `(row, lpage)` 引用 |
| `_moe_align_chunkmeta_kernel`（单 program：totals + exclusive cumsum + 每 chunk 偏移） | 前缀和 / 分组起始 | `page_start[p]` + 每 chunk 偏移 |
| `_moe_align_chunkscatter_kernel`（chunk 内 `al.sort` + **keyed run-length scan**） | 无原子 scatter，得到 `sorted_token_ids` | refs 列表（按物理页排序的 `(row, lpage)`） |
| `_moe_side_tables_kernel` / `_moe_gather_a_kernel` | 反排列 + **gather 行数据**成 `a1_sorted` | gather 每个页引用行的 q → 连续 (refs×4, 128) |
| `grouped_matmul`（`group_list` = 每组边界） | 按组 GEMM | 每页一次 dot（M = refs×heads） |

**所以 ① 不再需要“自己发明索引构建”：PR 已经把三段式（histogram → meta → scatter）写好了，
包括在 Ascend 上可用的 `tl.histogram`（无 mask 支持，用 `other=PAD` + 修正 bin0 的写法）和
无原子的 keyed-scan 排序。**

### 15.1 原型实测（把该配方套到 page 索引上）

按 PR 的三段式写了 page-ref 索引（`/tmp/opencode/exp_pageidx.py`，BLOCK_C=256）：

```
rows=512 refs=34196 pages_used=2712 bad_pages=0  refs/page=12.6
index build -> 587.7 us      # 太慢
```

- **正确性没问题**（随机抽 25 个页，集合完全一致；refs/page=12.6 与 §14 的推算吻合）。
- **太慢的原因**：PR 的 histogram 桶数是 `next_pow2(num_experts)`（8/32/256），
  搬到我们这里是 `next_pow2(num_pages)=4096`，`tl.histogram` 的开销随桶数爆炸
  （176 个 chunk × 4096 桶 = 72 万次桶更新），而 PR 的环境里桶数最多 256。
- **教训：抄配方，不要抄常数。** page 索引必须用「少桶」或「原子」版本。

### 15.2 修正方案（待测）

`_count_kernel` + `_prefix_kernel` + `_scatter_kernel` 的原子版（与仓库现有
`moe_align_block_size` 的 4-stage 非 TLE 路径同构），3~4 个小 kernel、2 遍 45k int32：

- 预期 30~100 us（可接受；① 的收益是 ~1.6 ms）；
- 必须用 PR 的 `SUPPORT_ATOMIC_MASK` 写法（`atomic_add(ptr+idx, mask.to(int32))`），
  笔者第一次按 `atomic_add(..., 1, mask=valid)` 写，直接 **vector core timeout**（该 build 的已知坑）；
- 备选：两级直方图（page>>6 与 page&63），把桶数压到 64。

> 环境说明：验证原子版时机器上另有用户的作业长期占用 device 0（`npu-smi` 显示 28min/99% CPU），
> 之后复跑多次触发 `rtDeviceSynchronizeWithTimeout` 与 `device retain error`，
> 换到 device 6 仍复现，因此**原子版的时延这次没有拿到**，留作 M0/M3 的第一步。

### 15.3 顺带可用的三个小技巧

1. **int32 寻址（PR 的第 5 条）**：我们的 score kernel 对 `safe_page` 做了 `.to(tl.int64)`，
   且所有 stride 都是 int64 参与乘加。`k_cache` 只有 `2712×192×128 = 66.6M` 元素（< 2^31），
   完全可以 int32 寻址，把内层循环里的 int64 比较/加法去掉。**1~3%，低风险，可随时试。**
   （PR 的做法是“只在可能溢出处 cast int64”，并留注释。）
2. **`SUPPORT_ATOMIC_MASK`**：本 build 上 `atomic_add(value=1, mask=...)` 不可用，
   用 `atomic_add(ptr+idx, mask.to(tl.int32))` 代替（§15.2 已实测踩到）。
3. **per-core 分块网格**：PR 用 `PER_CORE_ROWS` / `LAST_CORE_ROWS` + `grid = ceil(EM/per_core_rows)`
   做均衡的一维网格（没有 persistent 循环）。我们的 `_fill_visible_indices` /
   `_radix_hist_trivial_all` 这类“每行做一点”的 kernel 可以套用，减少尾块空转。

### 15.4 对 §14 计划的修订

- ① 的索引构建**从“预计 30~60us”改为“必须做到 <100us，否则吃掉收益”**，并把 M0 门禁扩展为：
  `refs_per_page ≥ 4` **且** 索引构建 ≤100us 才立项；
- 把“int32 寻址”加入 §14.3 的小额项（与 ⑥⑦⑨ 同批做，低风险）；
- 原子 scatter 的写法（`mask.to(tl.int32)`）写进实现注意事项，避免重复踩 `vector core timeout`。

---

## 16. M0 / M1 执行记录（2026-11-25）

按 §14.5 的计划执行两个前置项。脚本：`tools/dbg_qsa_page_reuse.py`（M0）；
M1 的探针是临时脚本（`/tmp/opencode/exp_v21.py`、`m1_min.py`），结论已并入本节。

### 16.1 M0-1：页复用率（决策门）

```bash
python tools/dbg_qsa_page_reuse.py --mode stats
# 真实 trace：加 --page-table pt.npy --visible vis.npy
```

输入按 benchmark 的构造方式生成（`randperm(num_blocks)` + `visible ~ U[8192, 16896]`），
每行 `refs = cdiv(visible, 192)`；pool=2712 / 512 两种布局，共 14 个 shape：

| rows | pool | refs | 用到的页 | refs/页 | refs≥4 的覆盖率 | 页分布(1 / 2-3 / 4-7 / 8+) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2712 | 72 | 72 | 1.0 | 0% | 72 / 0 / 0 / 0 |
| 8 | 2712 | 522 | 522 | 1.0 | 0% | 522 / 0 / 0 / 0 |
| 32 | 2712 | 2076 | 2036 | 1.0 | 0% | 1996 / 40 / 0 / 0 |
| 53 | 2712 | 3573 | 2362 | 1.5 | 0% | 1151 / 1211 / 0 / 0 |
| 56 | 2712 | 3673 | 2447 | 1.5 | 0% | 1221 / 1226 / 0 / 0 |
| 64 | 2712 | 4135 | 2450 | 1.7 | 0% | 833 / 1617 / 0 / 0 |
| 128 | 2712 | 8405 | 2712 | **3.1** | 41% | 73 / 1777 / 862 / 0 |
| 256 | 2712 | 17082 | 2712 | **6.3** | 99.7% | 0 / 18 / 2375 / 319 |
| 320 | 2712 | 21281 | 2712 | **7.8** | 100% | 0 / 0 / 1013 / 1699 |
| 512 | 2712 | 33615 | 2712 | **12.4** | 100% | 0 / 0 / 0 / 2712 |
| 32 | 512 | 2133 | 512 | **4.2** | 84% | 0 / 114 / 398 / 0 |
| 128 | 512 | 8557 | 512 | **16.7** | 100% | 0 / 0 / 0 / 512 |
| 256 | 512 | 16970 | 512 | **33.1** | 100% | 0 / 0 / 0 / 512 |
| 512 | 512 | 34141 | 512 | **66.7** | 100% | 0 / 0 / 0 / 512 |

**门禁结论**：

- `rows >= 128`（2712 pool）3.1~12.4 refs/页、覆盖率 41%~100%；`rows >= 256` 已经 6.3 以上；
  512-pool 更极端（32 行就 4.2，512 行 66.7）。
- `rows <= 64`（2712 pool）只有 1.0~1.7，**没有收益**，这部分应继续用现在的 kernel。
- 也就是说 ① 恰好只对“拉低平均值的大 batch 档”有效，对已经接近/超过 CANN 的小 batch 无影响。
- 前提仍然成立：这是 benchmark 的合成数据（2712 个块要服务 512 个 request，物理上必须共享），
  生产要看 prefix cache 的实际共享率，脚本已支持 `--page-table/--visible` 直接喂真实 trace。

### 16.2 M0-2：索引构建成本（≤100us 门禁）

```bash
ASCEND_RT_VISIBLE_DEVICES=3 python tools/dbg_qsa_page_reuse.py \
    --mode bench-index --rows 512 --num-pages 2712 --page-size 192 --block-c 512
```

两种实现，都通过正确性校验（2712 个页、bad=0、count_delta=0）：

| 实现 | 4 段耗时 | 合计 | 结论 |
| --- | --- | --- | --- |
| chunked（PR #963 配方，histogram+sort+keyed scan），BLOCK_C=512 | ref_ids 111 / chunk_count 74 / chunk_meta 142 / chunk_scatter 258 | **536 us** | 正确、可重复，但超门禁 5x |
| 同上 BLOCK_C=1024 / 2048 | — | 595 / 567 us | 与 BLOCK_C 基本无关（总元素数固定） |
| atomic（zero+count+prefix+scatter） | zero/prefix 受 host 限制测不准，count **906 us** | >1 ms | 更慢，且**连续入队会 fault** |

关键发现：

1. **单遍枚举本身就要 110 us**：`ref_ids`（45k lane，取 `page_table[r, lp]` 这种跨步 gather + 整数除法）
   已经超过 100us，说明“先物化所有 ref 再处理”这条路线的下限就在百 us 级。
2. **原子版慢在无效 lane 全打到 0 号桶**：`atomic_add` 在带 mask 的 `value=1` 形式下不可用
   （§15.3），改成 `atomic_add(ptr+idx, mask.to(int32))` 后，12k 个无效 lane 全部累加 0 号桶，
   单地址串行化 → count 就要 906us。
3. **原子版连续入队不稳定**：`build_index_atomic` 连续跑两轮（中间不 sync）会触发
   `fixp 0x30020bb` + vector core timeout；单轮 + 显式 sync 跑 3 次正常。
   vLLM 是异步入队的，这个问题必须先弄清楚才能上生产。
4. **chunked 的热点是 scatter（258us，45k 元素的 `al.sort` + keyed scan，约 5.7ns/元素）**，
   其次是 meta（142us，单 program 循环 `num_chunks×4096` 桶，可以并行化到 ~15us）。
5. 方法论备注：小于 ~60us 的 kernel 用 event 计时会被 host launch 开销淹没
   （实测 3-block 的 zero kernel “62us”，10 个连发是 62us/个），所以这里用分段求和而不是整链计时。

**门禁结论**：`≤100us` 没达到（536us / >1ms）。但按 §14.1 ① 的收益（score 2.03ms → ~0.35ms），
536us 仍然能净赚 ~1.1ms（rows=512 总时间 2.7 → ~1.5ms，约 1.8x），所以**门禁阈值应改成
“索引成本 << score 收益”，而不是硬性 100us**。要继续压，优先做两件事：
meta 并行化（142 → ~15us）、scatter 换更便宜的 rank（例如把“rank within page”交给
per-chunk 直方图 + 段内前缀，或恢复原子但先把无效 lane 分散到 N 个 dummy 桶）。

### 16.3 M1：静态化 `gather_gm_to_ub` 探针（结论：不可用）

三种写法都试过：

| 写法 | 结果 |
| --- | --- |
| 动态 row/page 循环 + block 192/256 + `gather_gm_to_ub` + `tl.dot` | bishengir **SIGABRT**（`ConvertLinalgIRToBinary`） |
| 同上但去掉 dot（只 gather → sum → store），block 256 | 仍然 **SIGABRT** |
| 最小内核（单 program，N=16/32/64/256，索引 = `arange`，无循环） | **编译通过，运行报 aivec/MTE 错误**：`error code 507035`，`mte error info 0x70030020bb`（和 §16.2 原子 scatter 的 fault 同一个签名） |

对照 SFA（`sparse_flash_attention/pipeline.py`）为什么能用：它是在**整段手写 MIX 流水**里调的
（`GATHER_BLOCK_ROWS=16`、pipeline slot 预取、`al.sync_block_set/wait`、workspace 中转、
`ASCEND_PIPE` 常量），不是“普通 Triton kernel 里插一个 gather”。我们的页循环是 192 行/页，
即使复用也只能 16 行一次（12 次/页），正好落进 §5 里“小而多的 op 更慢”的坑。

**门禁结论**：⑤ 关闭。结论并入 ④ 的 issue 材料（`gather_gm_to_ub` 在普通 kernel 中不可用、
`tl.multibuffer` 两条路径都编不过、`sync_block_*` 手排流水编不过、msprof 显示 MTE2 只有 55%），
即“要么修 lowering / 要么按 SFA 那套写完整 MIX 流水 / 要么写 custom op”。

### 16.4 对 §14.5 的更新

| 里程碑 | 状态 | 结论 |
| --- | --- | --- |
| M0 门禁 | **完成** | 复用率：rows≥128 达标（3.1~12.4），rows≤64 不达标；索引构建 536us（chunked）/ >1ms（atomic），未达 100us 但相对收益仍为正 |
| M1 探针 | **完成（失败）** | `gather_gm_to_ub` 只能在 SFA 那种手写 MIX 流水里用；⑤ 关闭 |
| M2（②+③+⑥+⑦+⑨） | 待做 | 与 M0/M1 结论无关，仍是确定性收益 |
| M3（①/④） | 待决策 | ① 建议按 rows≥128 做（512-pool 收益更大），但必须先解决索引构建与原子稳定性；④ 的证据链已齐 |

---

## 17. 顺序 1（小额项）执行记录（2026-11-25）

计划里的 ⑥⑦⑨ 逐项做下来，结论是：**⑥ 和 ⑨ 都是死的，⑦ 有效，另外从“测 host 开销”里
挖到一个真正有效的替代项（跳过 TLE 的 ranges kernel）**。

### 17.1 ⑥ `@libentry()`：实测是负优化，已回退

给 `_qsa_mqa_paged_score_page_kernel` 和 `_fill_visible_indices` 加了 `@libentry()` 后，
端到端 wall time 反而变长。A/B 在同一进程内把 kernel 换回裸 JITFunction（`kernel.fn`）对比：

| rows | with libentry | without | delta |
| --- | --- | --- | --- |
| 1 | 696.1 us | 664.4 us | **+31.7 us** |
| 8 | 709.4 us | 679.0 us | **+30.4 us** |
| 512 | 2713.7 us | 2710.5 us | +3.1 us |

原因：`LibEntry.run()` 每次调用要做 `OrderedDict` 组装、`key()` 哈希（我们这个 kernel 有
7 个 stride + 5 个标量 + 9 个 constexpr）、`_launch_options_key()`，比 Triton 原生 binder 更重。
`LibEntry` 适合参数少的 kernel（仓库里别的算子那样），不适合这个 20+ 参数的。
**已回退**，结论：⑥ 不作为优化项。

### 17.2 ⑨ host 清理：被“每次 launch ≈137us”的地板卡住，放弃

先量清 host 开销的构成（rows=8，device 时间只有 ~65us）：

| 项 | wall time |
| --- | --- |
| 单次 score kernel launch（裸调 `kernel[grid](...)`） | **137.1 us** |
| 整个 op（score + TLE topk 4 个 kernel） | 689.2 us |

即 ~137us/launch × 5 次 ≈ 690us，**小 batch 的 wall time 90% 是 launch 开销**，
而其中 Python 侧的参数组装只占几个 us —— `os.environ.get`、dict 查找、stride 获取这些清理
最多省 5~10us/次，收益可以忽略。真正的解法只有“减少 kernel 数量”或“入图”
（生产 vLLM 本来就用 NPU graph 捕获，这一步会被摊掉）。**⑨ 关闭**。

顺带否掉一个看起来更便宜的想法：**rows<=8 复用 PR #6354 的 sort-based topk**
（device 更快、kernel 更少）。原因：那条 topk **不认长度**，会扫整行；而我们的 score kernel
故意不写 `visible` 之后的列，PR topk 会读到上一次的脏分数。只有 `visible == columns` 时才安全，
benchmark 里几乎不成立。dev 文件里能这么用是因为它的 score kernel 会把尾部写成 `-inf`。

### 17.3 ⑦ `_PSEGMERGE_GRID` 40 → 80：有效，保留

| rows | GRID=40 | GRID=80 |
| --- | --- | --- |
| 128 | 517.7 us | 517.7 us |
| 512 | 674.7 us | **654.7 us**（-3%） |

### 17.4 替代项（真正的收益）：跳过 TLE 的 ranges kernel

量到“每次 launch 137us”之后，最直接的动作是**少发一个 kernel**。
`top_k_per_row_decode` 原本先跑一个 `_ascend_topk_decode_ranges_kernel` 生成
`row_starts/row_ends`（还顺带分配两个临时张量），再进 prefill 流水；而 QSA decode 的
每行范围就是 `[0, visible_blocks[row])`，`row_starts` 恒为 0 —— 这个 kernel 完全多余
（深度解析文档 §10.7 也是这个建议）。

改动：

- `top_k_per_row_decode.py` 新增 `top_k_per_row_with_ranges(...)`：直接转发给
  `_top_k_per_row_prefill`，不再生成 ranges；
- `qsa_select_paged_decode.py` 缓存一个全 0 的 `row_starts`（`torch.zeros`，创建类算子，允许）
  并把 `visible_blocks` 当 `row_ends` 传进去；TLE 不可用时仍回退到原入口。

效果（operator 模式，rows<=64 全部是 launch-bound）：

| rows | 改前 | 改后 | 变化 |
| --- | --- | --- | --- |
| 1 | 0.717 ms | **0.597 ms** | -17% |
| 8 | 0.662 | **0.545** | -18% |
| 32 | 0.664 | **0.543** | -18% |
| 56 | 0.665 | **0.527** | -21% |
| 64 | 0.662 | **0.533** | -20% |
| 512 | 2.680 | 2.734 | 持平（device-bound） |

### 17.5 汇总（14-shape 算术平均）

| 口径 | 改前 | 改后 | 说明 |
| --- | --- | --- | --- |
| kernel bf16 | 0.501 | **0.504** | device 时间基本不变（0.9171→0.9163 ms 均值），差异来自 Torch 侧抖动 |
| kernel int8 | 0.538 | **0.566** | ⑦ 的 topk -3% + Torch 抖动 |
| operator bf16 | 0.353 | **0.374** | 17.4 的 -18%（rows≤64）+ 抖动 |
| operator int8 | 0.519 | **0.536** | 同上 |

正确性：`106 passed, 9 skipped`，仍是 3 个预存在的 `vs_vllm` 失败（vLLM 参考 kernel 自身编译错）。
`check_no_torch_fallback` 对 3 个改动文件 0 violation。

### 17.6 结论

- **顺序 1 的净收益 = 17.4 的那一项**（operator 小 batch -18%，平均 +6%）；⑥⑨ 关闭，⑦ 保留。
- kernel 模式的平均加速比仍在 0.50（bf16）/ 0.57（int8），说明**小改已经到顶**，
  0.95 只能靠 ①（page-major）或 ④（custom op）。
- 下一步按计划是 **①-a：把索引构建从 537us 压到 ~150us**（meta 并行化 + scatter 换便宜 rank），
  这部分不依赖任何外部输入，可以马上做。

---

## 18. ①-a / ①-b 执行记录：索引压不下去、page-major score kernel 也写不快（2026-11-25）

### 18.1 ①-a：索引构建优化（537 → 461us，没到 150us）

改了三处（`tools/dbg_qsa_page_reuse.py --variant fast`）：

1. **ref 枚举改成 2D 连续**（`_ref_ids2_kernel`，8 行/program，128 宽）
   —— 去掉每 lane 的 `idx // 88` 与跨步 gather：111 → **89.5us**（降幅远小于预期）；
2. **meta 三 kernel 并行**（`_meta_totals` / `_meta_block_prefix` / `_meta_offsets`，按 256 bin 切块）
   —— 替代单 program 循环 88×4096：142 → 三段合计 **~240us**（见下）；
3. **scatter 仍用 `al.sort` + keyed run-length scan**（258 → 264us）。

分段实测（rows=512, pages=2712, BLOCK_C=512）：

| 阶段 | 耗时 | 说明 |
| --- | --- | --- |
| ref_ids2 | 89.5 us | 已连续化，但 ~62us 是 launch 地板 |
| chunk_count（`tl.histogram`） | 73.7 us | 45k 元素 × 4096 bin，≈1.6ns/el |
| meta_totals / block_prefix / offsets | 75.3 / 83.2 / 80.8 us | **都贴着 launch 地板**，实际 device 只有几~十几 us |
| scatter（sort + keyed scan） | 264.7 us | 5.7ns/el，是唯一“真贵”的一段 |
| **合计（6 个 kernel）** | **461 us** | 比 chunked 的 536us 好 14%，但远未到 100~150us |

另外试了“比较矩阵求 rank”（`rank[i] = Σ_j< i (page_j == page_i)`），想替掉 sort+scan：
64 lane 一块时约 **9ns/el**，比 sort 的 5.7ns/el 还慢（`tl.sum(axis=1)` 在 Ascend 上很贵，和
§5 的 v3 结论一致）。原子版仍然是 >1ms 且连续入队会 fault。

**结论**：≤150us 达不到，原因有两个结构性的：
(a) 每个 kernel 有 ~62~137us 的 launch 地板，6 个 kernel 就是 ~400us；
(b) 精确 rank 只能靠 sort+scan（5.7ns/el）或原子（更慢），没有更便宜的写法。
461us 相对收益仍为正（见下），但**这条线的成本已经压不动**。

### 18.2 ①-b：page-major score kernel 原型（关键否证）

用上面的索引写了两版 grouped score kernel（`/tmp/opencode/exp_pagemajor.py`）：
一页只读一次 K，M = 4 refs × 4 heads = 16，`for c0 in range(0, n, 4)` 分块。

| 版本 | head 求和写法 | 耗时（rows=512） | 对比现 kernel |
| --- | --- | --- | --- |
| v1 | `tl.reshape(4,4,256)` + `tl.sum(axis=1)` | **48.8 ms** | 24x 慢 |
| v2 | `al.extract_slice` 四次切片相加（避开 reduce） | **212.2 ms** | 104x 慢 |

两个版本都正确性不过（`max_abs_diff=inf`，另有写侧覆盖问题），而且慢到没法用。拆开看，慢的不是
K 的读取：按 §1.4 的纯读数据，2712 次页 load 应该是 ~0.15ms；真正炸掉的是每次迭代里的三件事：

1. **每 ref 的 q gather**：16 行 q 每行 `(row, head)` 地址都不同，是 16 段独立 DMA；
2. **4 行 scatter store**：`logits[row4[:,None]*stride + cols]`，4 个不同基地址；
3. **head 求和**：沿最后一个轴 reduce 慢，换 `extract_slice` 后切片本身又变成大拷贝。

这三件正是 §5 里反复撞到的“gather/scatter/小 op”墙（v3 83GB/s、v11 3 个小 dot、v20 gather SIGABRT）。

**结论**：①（page-major）的收益上限是有的（理论上 0.36ms = 0.15 读 + 0.21 原有向量开销），
但在当前 codegen 下**写不出能利用它的 kernel**。① 的立项前提从“索引太贵”变成了“kernel 写不快”，
而且这个瓶颈和 ④ 是同一个（多行 gather/store + 片上复用），只能靠 custom op 解决。

### 18.3 对计划的最终影响

| 项 | 状态 | 结论 |
| --- | --- | --- |
| ① page-major | **暂停** | 索引 461us（可接受）+ score kernel 24~104x 慢（不可接受）；理论收益 1.8x 但 Triton 表达不出来 |
| ⑤ gather 探针 | 关闭 | §16.3 |
| ⑥ libentry / ⑨ host 清理 | 关闭 | §17.1 / §17.2 |
| ⑥' 跳过 TLE ranges kernel | **已落地** | §17.4，operator 小 batch -18% |
| ⑦ GRID 80 | 已落地 | §17.3 |
| ② 多流重叠 | **仍未做，且现在是最高性价比** | 不依赖 ①，-12~18% |
| ③ stage-1 融合 | 仍未做 | 需要先有 ② 之后的 profile |
| ④ custom op / 修 lowering | **唯一能突破 decode 天花板的路** | §12.3/§13.2/§16.3/§17.1 的证据链已齐（multibuffer、sync_block、gather_gm_to_ub、launch/rank 成本、msprof MTE2 55%） |

保留的产出：`tools/dbg_qsa_page_reuse.py`（复用率统计 + 两种索引实现 + 正确性校验，可复用于
真实 trace 和未来的 AscendC 版本）。


---

## 20. 与 prefill / decode_dev 的交叉分析（2026-11-26）

### 20.1 prefill → decode：两条可搬的东西

1. **窗口式 score 入口**（prefill 的 `_score(q, ..., offset=first, count)`）：只给
   `[offset, offset+count)` 的行打分、写进 `logits[:count]` 视图，外层按 chunk 循环串起
   `score(chunk) → topk(chunk)`。这正是 ② 多流重叠缺的骨架，decode 只要给 score kernel
   加 `row_start/row_count` 就能按块交错发射，顺带把 logits 缓冲从 34MB 降到 8.6MB（128 行/块）。
2. **设备/宽度包络回退**（prefill 的 `_score_block_n`：`_is_910b` + `4096<=width<=25600`
   命中才用宽 tile，否则退小 tile）。decode 现在只按 `page_size` 决定 `BLOCK_N`，
   换硬件或非常规 page_size 没有兜底 → 记为 ⑫。

### 20.2 `qsa_select_paged_decode_dev.py`：只多两件事、少一堆事

| dev 独有 | 说明 | 值不值得搬 |
| --- | --- | --- |
| rows ≤ 8 走 PR #6354 sort topk（`_pr_topk` + `_pr_topk_fixup_kernel` 把 `-inf` 改 `-1`） | 设备时间 PR **10.7us** vs TLE **20.4us**（rows=1/8）；launch：PR 2 个 + fixup 1 个 = 3，TLE 4 个 | 值得，但与下一项绑死 |
| score kernel 把 `[visible, columns)`（含整页在 visible 之外的 else 分支）写 `-inf` | PR topk 不认长度、会扫整行；主实现只写 live 列，尾部是脏数据 | 必须配套 |
| `mode = os.environ.get(...)` 提前取一次 | 主实现在条件里取 | 可忽略 |

dev **缺**主实现后来加的全部优化（页有界循环、`BLOCK_N=256` 页对齐、q/元数据每行一次、
小 batch 页维切分、`safe_page` 上界 clamp、`columns<=block_topk` 全选快路、行级欠填跳过、
TLE `<=64`、跳过 ranges kernel），仍是 `(row, tile)` 全 176 tile/行 → **不能整体替换**。

量化 ⑬（rows=8、columns=16896）：PR topk 省 ~8~10us，尾部 `-inf` 约 141KB（≈0.2us）
+ 888 个空 tile 的循环（≈2us）→ 净 -6~8us；rows=8 总时间 0.0656 → ~0.058ms
（SpeedUp 0.66 → ~0.74），rows=1 0.0309 → ~0.023（1.20 → ~1.6）；operator 模式少一次
launch（-137us），rows≤8 0.545 → ~0.41ms。**14-shape 算术平均只 +0.015**，所以排 P2。

落地约束：只在 `rows <= 8` 启用 `FILL_TAIL` 变体（大 batch 用全 tile 结构会退回 3.9ms 量级），
并且测试要加 `"pr"` 这条 `topk_path`。

### 20.3 decode → prefill（供 prefill 那边立项）

- 页对齐 tiling、row 外层/tile 内层、`width <= k` 全选快路、欠填行跳过打分（四件都已在
  decode 上验证，prefill 目前都没有）。
- int8 的 per-head `q_scale` / per-column `k_scale` 写法可以直接作为 prefill int8 的模板。

---

## 21. 2026-11-26 实验记录：② 多流重叠 / ⑪ int32 寻址 / ⑬ PR topk

按 §14.5 的顺序做 ②+⑪。结论：**② 在这套 runtime 上不可行、⑪ 中性、⑬ 实测是"kernel +2% / operator -12%"故不采纳**。
三处代码改动均已回退（工作树回到 `b3db45f` + `tools/dbg_qsa_page_reuse.py`）。

### 21.1 ② score/topk 多流重叠：不可行（runtime 不并发 kernel）

用两个独立探针确认（`/tmp/opencode/probe_streams.py`、`probe_streams2.py`）：

| 探针 | 串行 | 两 stream | 结论 |
| --- | --- | --- | --- |
| score(A) → topk(A) ‖ score(B)（真实的分块依赖形态） | 4.834 ms | 4.747 ms | 1.02x，无重叠 |
| 两个纯 torch 逐元素算子（128MB `mul`）分两个 stream | 0.455 ms | 0.455 ms | 1.00x，无重叠 |

Triton 侧不是问题：`triton/spec/ascend/runtime/jit.py` 用
`driver.active.get_current_stream(device)`，它委托给 torch_npu 的当前 stream，所以
`with torch.npu.stream(side)` 是生效的。**是这套 CANN 9.2.1 + torch_npu 2.10 在同一个
context 内不并发执行不同 stream 的 kernel**（连 torch 自己的逐元素算子也不并发）。

因此 ② 关闭。若将来 CANN 侧打开并发（或部署侧用多 process/多设备并行），可以复用
prefill 的"窗口式 `_score(offset, count)` + chunk 循环"骨架（§20.1）。

### 21.2 ⑪ int32 寻址：中性，已回退

在 score kernel 里把 `safe_page` 的 `.to(tl.int64)` 去掉（host 用
`k_cache.numel() < 2**31` 做 constexpr 守卫），直接 A/B：

| rows | int64 | int32 | 差 |
| --- | --- | --- | --- |
| 512 | 2080.9 us | 2083.7 us | +0.1% |
| 128 | 572.4 us | 571.2 us | -0.2% |

符合预期：kernel 由 DMA/同步主导，§12.4 的 msprof 显示 scalar 的 78% 是在等事件，
int64 那几个指令不在关键路径上。改动只多出一个编译变体，**回退**。

### 21.3 ⑬ rows≤8 的 PR topk + `FILL_TAIL`：实现并验证，但不采纳（已回退）

实现（约 40 行，参照 `qsa_select_paged_decode_dev.py`）：

1. score kernel 加 `FILL_TAIL` / `NUM_TILES` 两个 constexpr：可见页内写
   `where(live, score/div, -inf)`（mask 到本页末尾），`visible` 之外的页只写 `-inf`
   （一个独立的 `if FILL_TAIL:` 尾循环，不影响 `FILL_TAIL=False` 的代码生成）；
2. 把行级跳过改成 `visible > min_visible`，host 在 `use_pr` 时传 **-1**（见下面踩坑）；
3. `_select_topk(..., use_pr=True)` 走 PR #6354 的 `topk()` + `_pr_topk_fixup_kernel`
   （把 `-inf` 改写成 `-1`）；
4. 路由：`mode == "pr" or (mode == "auto" and rows <= 8)`；测试加 `"pr"` 这条 `topk_path`
   （同时 monkeypatch `_PR_TOPK_OK`，保证 `tle`/`persistent` 两条路径仍然测的是原后端）。

**踩坑（值得记）**：第一版没有关掉行级 `visible > block_topk` 跳过，`underfilled` 用例直接失败——
欠填行被跳过，logits 行里是 `_get_logits` 缓存下来的旧数据，PR topk 扫整行就选到了脏分数。
修法就是上面第 2 条：`FILL_TAIL` 打开时把跳过阈值设为 -1（所有行都写满，`visible=0` 的行整行 -inf）。

**正确性**：127 passed / 9 skipped，仍是 3 个预存在的 `vs_vllm` 失败（比 §17 多 21 个用例，
就是新增的 `pr` 路径；`underfilled`、`mixed_fill`、`all_columns_selected` 全部通过）。

**kernel 模式**（device 6，干净的 run）：

| rows | 改前 | 改后 | SpeedUp |
| --- | --- | --- | --- |
| 1 | 0.0309 ms | **0.0287** | 1.22 → **1.35** |
| 8 | 0.0639 | **0.0537** | 0.69 → **0.80** |
| 14-shape 平均 bf16 | 0.5041 | **0.5136** | +1.9% |
| 14-shape 平均 int8 | 0.5661 | **0.5801** | +2.5% |

**operator 模式 A/B**（同进程、rows=1/8/16，`FLAGGEMS_ASCEND_QSA_TOPK=tle` vs `pr`）：

| rows | TLE | PR | 差 |
| --- | --- | --- | --- |
| 1 | 524.8 us | 588.3 us | **+12.1%** |
| 8 | 531.6 us | 594.8 us | **+11.9%** |
| 16 | 543.8 us | 591.5 us | +8.8% |

原因：`topk()` 每次要分配 `vals` / `idx` 两个临时张量、并走一套 Python 分派
（`_sort_impl` / `_use_tiny_s_small_batch_path`），再叠加 fixup kernel，
比 TLE 少的那一次 launch 还贵 ~60us。

**结论：不采纳。** kernel 模式 +2%、operator 模式 -12%，而且 PR 路线在 vLLM graph capture
下有 per-call 分配的隐患。若将来确认 capture 能容忍临时分配、且只考核 kernel 时间，
可以按本节描述重新启用。`FILL_TAIL` 本身是"任何扫整行的 topk"的前置条件，保留在本文档里备查。

### 21.4 对计划的最终影响

到此为止，decode 在 **Triton 层已经没有任何"低风险 + 两位数收益"的项**：

- score kernel：贴着"单 block 单 DMA"上限（2.03ms vs 纯读 1.82ms），所有重叠手段被工具链挡死；
- Top-K：耗时由 task 数决定（0.66ms），换后端/换阈值路线都更慢；
- 多流、融合进 score、page-major、int32、libentry、host 清理：全部实测为不可行/中性/负收益。

剩下的只有 ③（stage-1 融进 score kernel）和 ④（custom op / 修 FlagTree lowering）。
③ 的可行性取决于 `sort_1d_pack` 能否放进 score kernel 的嵌套动态循环（此前所有"手工 TLE +
动态循环"的组合都编译失败），所以**先做 1 天的可行性探针**再决定是否投入。

---

## 22. ③ 可行性探针：`sort_1d_pack` 与 `tl.dot` 不能共存（③ 关闭）

按 §21.4 的计划先做 1 天探针（`/tmp/opencode/probe_fuse_stage1.py`）：把
`sort_1d_pack` 放进 score kernel 的嵌套动态循环（row → 4096 列段 → 页），看能否编译、能否与 dot 共存。

四个变体（rows=8，910B4，device 6）：

| 变体 | 结构 | 结果 |
| --- | --- | --- |
| MODE 0 | 嵌套动态循环 + 每段 1 次 `sort_1d_pack`，**无 dot**（段分数用便宜函数造） | **编译通过并跑通**，106.5us，提案正常写出 |
| MODE 2 | 嵌套动态循环 + 每页 `tl.dot` + `to_buffer`，**无 sort** | **编译通过并跑通**，114.2us |
| MODE 1 | 两者都要：页循环 dot + 每段 sort | **bishengir SIGABRT**（无任何诊断信息） |
| MODE 1 缩小版 | 同上，SEG/TOPK 分别降到 2048/256、1024/256、2048/128 | **仍然 SIGABRT** |

关键点：缩小 UB 占用（68KB → 36KB → 20KB）不能解决，说明**不是 UB 超限，而是
"TLE custom op（sort_1d_pack）+ tl.dot 在同一个 kernel 里"这个组合本身让编译器崩**。
两个变体各自都能编、都能跑，单独拆开就是我们现在"score kernel + 独立 segsort kernel"的结构。

**结论：③ 关闭。** 把 stage-1 排序融进 score kernel 在当前工具链上不可行；
省 logits 往返这条路只能靠"改 topk 后端"或"改编译器"，而 topk 后端我们已经试过
（threshold+GatherMask 更慢、PR topk 是 kernel/operator 反向）。

同时这也解释了为什么 §12.3/§13.2 里所有"手工 TLE + 计算 kernel 融合"的尝试都失败：
这个组合在 bishengir 里就是个崩溃点。

### 22.1 于是 decode 只剩 ④

| 层 | 状态 |
| --- | --- |
| score kernel | 贴单 block 单 DMA 上限（2.03ms vs 纯读 1.82ms）；双缓冲/重叠/融合全部被工具链挡住 |
| Top-K | task 数决定耗时（0.66ms）；换后端全部更慢；融合进 score 被 SIGABRT 挡住 |
| 跨 kernel / 跨 stream | 这套 runtime 不并发 kernel（§21.1） |
| 页复用（page-major） | 索引 461us + grouped kernel 24~104x 慢（§16/§18） |

剩下的可执行项只有：④（FlagTree 修 lowering / 写 custom op，材料见
`docs/flagtree_ascend_codegen_issues.md`）、⑫（稳健性，0 收益）、⑩（dql>1，测不到）、
以及 prefill 侧的工作（`docs/qsa_select_paged_prefill_review.md`）。

---

## 23. prefill 优化回流到 decode（2026-11-26）

prefill 的 P2/P3 里有几项是从 decode 借过去的（页对齐 `BLOCK_N=256`、行外 hoist、
行内页数有界、全选快路、欠填行跳过、int8），这次反过来有两项能回流：

| prefill 项 | decode 能否用 | 处理 |
| --- | --- | --- |
| page 循环 `loop_unroll_factor=4` | ✅ | 采用（§23.2） |
| 两波 program（`programs=40`） | ❌ | 不采用：rows=1 只有 0.84x，decode 的 grid1 在 rows<cores 时切页，40 blocks 反而摊薄 |
| P2.5 的 segsort 窗口（rows ≤ 2048） | ✅ | 采用：`_TLE_TOPK_MAX_ROWS` 64 → `SEGSORT_MAX_ROWS`（§23.3） |
| P1 chunk 放大 | ❌ | 不适用：decode 本来就是一次调用；多流分块已在 §21.1 关闭 |
| `BLOCK_N=256` / hoist / 行内页数有界 / 全选快路 / 欠填跳过 / int8 | — | 这些原本就是 decode 先做的 |
| `TILE_R` 行打包 | ⏳ | 只对 `dql > 1`（MTP/spec decode）有效，仍开放 |
| ④ custom op | ⏳ | 两边共用，仍开放 |

### 23.2 unroll A/B（`do_bench_npu`，整 op；rows × columns=16896）

| rows | bf16 基线 | u4/p20 | u4/p40 | u8/p40 |
| --- | --- | --- | --- | --- |
| 1 | 0.0306 ms | 1.00x | **0.84x** | 0.83x |
| 8 | 0.0616 ms | 0.99x | 1.04x | 0.93x |
| 32 | 0.1982 ms | 1.07x | 1.05x | 0.83x |
| 128 | 0.7277 ms | 1.17x | 1.13x | 0.97x |
| 512 | 2.6713 ms | 1.22x | **1.25x** | 1.07x |

| rows | int8 基线 | u4/p20 | u4/p40 | u8/p40 |
| --- | --- | --- | --- | --- |
| 1 | 0.0354 ms | 0.99x | 0.92x | 0.86x |
| 8 | 0.0657 ms | 0.94x | 1.05x | 0.91x |
| 32 | 0.1929 ms | 1.00x | 1.01x | 1.02x |
| 128 | 0.7371 ms | 1.12x | 1.10x | 1.15x |
| 512 | 2.7210 ms | 1.15x | 1.17x | **1.21x** |

结论：**unroll=4 + 保持 programs=20**。`programs=40` 在 rows=1 明显回退，不采用；
unroll=8 只在 int8 的大 batch 略好，但 bf16 明显变差，且 rows≤8 更差，统一用 4。
`unroll=16` 编译失败（`MLIRCompilationError`），与 prefill 一致。

### 23.3 TopK 窗口：`with_ranges` + segsort 全面优于 persistent_topk

旧注释（`_TLE_TOPK_MAX_ROWS = 64`）的依据是：65~255 行时 TLE decode 会掉进
sampled threshold 管线（~1534us vs persistent ~400us @128 行）。但那时 prefill 的
segsort 窗口只有 64 行，所以 `with_ranges` 在 rows>64 也走 threshold。P2.5 把窗口抬到
2048 行之后，这个前提没了：

| rows（k=512, columns=16896） | `persistent_topk` | `top_k_per_row_with_ranges` | 加速 |
| --- | --- | --- | --- |
| 64 | 0.113 ms | **0.076 ms** | 1.49x |
| 128 | 0.193 ms | **0.127 ms** | 1.52x |
| 256 | 0.345 ms | **0.236 ms** | 1.46x |
| 512 | 0.642 ms | **0.453 ms** | 1.42x |

集合完全一致（`equal_sets=True`），capture 1.000000。于是把 `_TLE_TOPK_MAX_ROWS`
改成 `SEGSORT_MAX_ROWS`（2048），并重写了两处注释（模块 docstring + 常量处），
说明"65~255 行掉 threshold"是老前提。

### 23.4 结果（14 shape，同卡）

| dtype | mode | 指标 | 改前 | 改后 |
| --- | --- | --- | --- | --- |
| bf16 | kernel | 平均 | 0.509 | **0.605** |
| bf16 | kernel | rows≥128 | 0.425 | **0.569** |
| bf16 | operator | 平均 | 0.386 | **0.463** |
| bf16 | operator | rows≥128 | 0.417 | **0.566** |
| int8 | kernel | 平均 | 0.541 | **0.593** |
| int8 | kernel | rows≥128 | 0.371 | **0.463** |
| int8 | operator | 平均 | 0.590 | **0.662** |
| int8 | operator | rows≥128 | 0.413 | **0.539** |

关键 shape（kernel bf16）：128 行 0.741→0.538 ms（0.433→0.570）、256 行 1.382→1.031（0.434→0.561）、
512 行 2.675→1.958（0.409→0.573）、512-pool 512 行 2.666→1.789（0.381→0.571）；
int8 512 行 2.726→2.087（0.355→0.461）。

两项可分离：512 行 bf16 的 -0.72ms 里，score unroll 约 -0.59ms（2.02→1.43 的 device
单测），topk 窗口约 -0.19ms（0.642→0.453）。

### 23.5 复现

```bash
ASCEND_RT_VISIBLE_DEVICES=6 pytest tests/test_qsa_select_paged_decode.py -q     # 106 passed, 12 skipped
ASCEND_RT_VISIBLE_DEVICES=6 pytest benchmark/test_qsa_select_paged_decode.py --mode=kernel   -s -q
ASCEND_RT_VISIBLE_DEVICES=6 pytest benchmark/test_qsa_select_paged_decode.py --mode=operator -s -q
```

A/B 方法：`do_bench_npu(lambda: op(*args))`；unroll 用模块常量 `_SCORE_UNROLL` 控制，
programs 用 `mod._score_programs = lambda idx: N` 替换；每个变体先 `torch.equal` 对齐
`block_indices` 再计时；score-only 时间用 `mod._select_topk = lambda *a, **k: None` 剥离 topk。

---

## 24. 省掉 segsort 的 pad launch（zero-starts 别名）（2026-11-26）

decode 的小 batch（rows≤64，6/14 个 shape）在 operator 模式下 ~0.57ms，其中
topk 占 ~0.33ms = 3 次 launch（pad + seg_sort + merge）。pad kernel 的作用是把最后
1~2 行的 logits 窗口复制到一块 `padw` 宽的 scratch，因为 seg-sort 的 load 是
"unmasked affine + masked value"，尾行的地址会越过 storage。

### 24.1 做法：尾行直接别名，不复制

前提：调用方的 `row_starts` 全 0（decode/prefill 都是），并且 logits 的 storage
在最后一行之后留了 `padw - stride0` 的 slack。此时尾行窗口本来就在 storage 里，
`pad` 可以直接指向 `logits[num_rows-pad_rows:]`，把 sort kernel 的 `pad_stride`
设成 `stride0`（原来是 constexpr `PADW=segs*seg_len`，改成 runtime 参数，避免按
stride 重编译）。

- `top_k_per_row_prefill` / `top_k_per_row_with_ranges` 新增 `zero_starts=False` 关键字；
- `_run_segsort_route` 里判断 `_logits_tail_fits(logits, stride0, rows, padw)`
  （`storage 元素数 - storage_offset >= (rows-1)*stride0 + padw`）：
  - 满足 → 别名，**不启动 pad kernel**；
  - 不满足（无 slack / row_starts 非 0 / 不是 segsort 路由）→ 原 pad kernel 兜底；
- 新增 `segsort_pad_slack(vocab, stride0, top_k, rows)`，调用方按它分配尾部 slack：
  - decode：`_get_logits(rows, columns, device, slack=...)`（新增可选 `slack`，缓存键含它；
    返回的 view 仍是 `[rows, columns]`，row stride 不变，storage 保留 slack）；
  - prefill：`torch.empty(chunk_rows*width + slack)[:chunk_rows*width].view(...)`；
  - 两边调用 topk 时传 `zero_starts=True`。
- 唯一语义差别：别名路径不再做 `_nan_as_inf`（pad kernel 在拷贝时做）。我们的 score
  kernel 只写有限值 / -inf，不会产生 NaN，已在注释里写明这一前提。

### 24.2 结果（14 shape）

| dtype | mode | 指标 | 改前 | 改后 |
| --- | --- | --- | --- | --- |
| bf16 | kernel | 平均 | 0.605 | 0.609 |
| bf16 | kernel | rows≥128 | 0.569 | 0.561（噪声 ±2%） |
| bf16 | operator | 平均 | 0.463 | **0.515** |
| bf16 | operator | rows≥128 | 0.566 | 0.571 |
| int8 | kernel | 平均 | 0.593 | **0.609** |
| int8 | kernel | rows≥128 | 0.463 | 0.460 |
| int8 | operator | 平均 | 0.662 | **0.699** |
| int8 | operator | rows≥128 | 0.539 | 0.525（噪声） |

rows=1 operator bf16 0.615 → **0.579 ms**，rows=8 0.560 → **0.517 ms**（约 -6~8%）。

> prefill 侧同一改动（它的 logits 是自己分配的）：operator 平均 bf16 0.613 → **0.699**、
> int8 0.868 → **0.952**；kernel 平均 0.993 → **1.042** / 1.143 → **1.203**（pad kernel
> 本身也有少量 device 时间）。见 prefill review §16。

### 24.3 安全性与测试

- 兜底完全保留：`zero_starts=False`（默认，public API 的任何旧调用）、storage 没有
  slack（例如 stride1!=1 的 densify 临时缓冲）、非 segsort 路由，都走原 pad kernel；
- `tests/test_top_k_per_row_prefill.py::test_segsort_pad_alias_matches_pad_kernel`
  断言别名路径、pad 路径、public 入口三条路径的输出**逐元素相等**；
- 全套：`test_top_k_per_row_prefill` 28 passed / 4 skipped，decode 106 / 12，
  prefill 37 / 140。

### 24.4 复现

```bash
ASCEND_RT_VISIBLE_DEVICES=6 pytest tests/test_top_k_per_row_prefill.py -q
ASCEND_RT_VISIBLE_DEVICES=6 pytest tests/test_qsa_select_paged_decode.py -q
ASCEND_RT_VISIBLE_DEVICES=6 pytest benchmark/test_qsa_select_paged_decode.py --mode=operator -s -q
```

---

## 25. 分析 commit `fe1c02e`（persistent_topk scratch 缓存）并采纳其模式（2026-11-26）

`fe1c02e` 是 `decode` 分支上的一个 "temp" 提交，包含两类东西：

1. **`persistent_topk.py`（+137/−36）**：把 `_persistent_topk_segmerge_persistent` /
   `..._half` 里每次调用现分配的 7（half 路线 9）个 GM buffer 做成**可复用 scratch**：
   - 键 `(device, pow2(rows), segs, groups, k)`，行数向上取 2 的幂，避免 batch 每步变化就重分配；
   - 双上限：`_PSEGMERGE_SCRATCH_MAX = 8` 项 + `_PSEGMERGE_SCRATCH_BYTES = 512MB`；
   - 依据："每个被读的 slot 都由同一个 kernel 写，nv buffer 携带有效长度"，所以复用是安全的；
   - 动机：rows=1 时 host ~690us vs device ~28us，7 次 allocator 往返是可观的一块。
2. **两个 debug 工具**：`tools/dbg_ascend_qsa_decode_profile.py`（把一次调用拆成
   score / topk 两段，按 route 列打印 host/device、可关 CANN 基线）、
   `tools/dbg_ascend_qsa_decode_check.py`（跑一遍分阶段/路由检查）。文件头都写明
   "诊断用，决定定下来后删掉"。

### 25.1 对 decode/prefill 的直接帮助

- **默认路径（TLE + segsort）不经过 `persistent_topk`**：P2.5 之后 decode rows≤2048 走
  `top_k_per_row_with_ranges`，prefill 也是；只有 TLE 不可用、`dql>1`、或 k/rows 超出
  segsort 窗口时才回落到 `persistent_topk`。所以这个提交不会改变我们现在的 SpeedUp 数字。
- **回落到 `persistent_topk` 的路径仍然值得合并**：patch 相对我们分支的
  `persistent_topk.py` **可以干净应用**（`git apply --check` 通过，hunk 只有 6 行偏移）。
  它是严格正收益（少 7~9 次分配），建议直接 cherry-pick / 合并 `decode` 分支，而不是重写。

### 25.2 我们采纳的两个模式

`fe1c02e` 的缓存设计（pow2 行键 + 项数/字节双上限 + "读者自己写"的安全论证）被搬到
我们当前热路径的两个 scratch 上：

| 位置 | 改动 | 之前的问题 |
| --- | --- | --- |
| `flaggems_vllm/ops/qsa_select_paged_decode._get_logits` | 行数取 pow2 桶 + 512MB 字节预算，缓存 flat buffer、每次返回 `flat[:rows*cols].view(...)` | 按精确 rows 键、上限只有 64 项：serving 每步 batch 变化 → 反复分配；149 个 shape 会撑到 ~2.2GB 再整体清空 |
| `top_k_per_row_prefill._run_segsort_route` 的 `props` / 兜底 `pad` | 同样 pow2 行键 + 256MB 预算的 scratch 缓存 | 每次调用 `torch.empty`（实测 props/pad 各 ~12.7us） |

### 25.3 实测（隔离 allocator 开销：每轮清空缓存 vs 复用）

| 调用 | warm（复用） | cold（每轮清空重分配） | 差 |
| --- | --- | --- | --- |
| decode rows=1 | 0.494 ms | 0.557 ms | **−63 us（−11%）** |
| decode rows=8 | 0.507 ms | 0.562 ms | −55 us |
| decode rows=512 | 1.999 ms | 1.993 ms | 噪声 |
| prefill rows=1 | 0.591 ms | 0.629 ms | **−38 us** |
| prefill rows=8 | 0.591 ms | 0.625 ms | −34 us |
| prefill rows=512 | 2.161 ms | 2.143 ms | 噪声 |

注意：固定 shape 的 operator benchmark 本身有 ±5~8% 的 run-to-run 波动（同一份代码
三次跑出 0.515/0.503/0.477），所以这 -30~60us 在 benchmark 均值上**看不出来**；
上面的隔离 A/B 才是这项改动的正确口径。

### 25.4 没有采纳的部分

- `tools/dbg_ascend_qsa_decode_profile.py` / `..._check.py`：按它们自己的说明是临时诊断脚本，
  不进 PR；其中"按 route 列打印 + host/device 分阶段"的方法值得保留（我们的
  `tools/dbg_qsa_page_reuse.py` 只做页复用统计）。
- `persistent_topk` 的 scratch 改动本身：不在本分支重复实现，建议合并 `decode` 分支
  （patch 已验证可干净应用）。

### 25.5 复现

```bash
git show --stat fe1c02e7cd6a9ed3db42ddacb18fc505775d8487
git show fe1c02e7cd6a9ed3db42ddacb18fc505775d8487 -- src/flaggems_vllm/runtime/backend/_ascend/ops/persistent_topk.py
ASCEND_RT_VISIBLE_DEVICES=6 pytest tests/test_qsa_select_paged_decode.py -q    # 106 / 12
ASCEND_RT_VISIBLE_DEVICES=6 pytest tests/test_qsa_select_paged_prefill.py -q   # 37 / 140
ASCEND_RT_VISIBLE_DEVICES=6 pytest tests/test_top_k_per_row_prefill.py -q      # 28 / 4
```

## 26. int8 score 尾巴：int32 relu + k_scale 外提（2026-12-01，`594e547`）

decode 的 int8 加分为 `dot(int32) -> fp32 -> ×q_scale -> ×k_scale -> relu -> sum -> ÷√d`。
由于两个 dequant scale 都是正数，`relu(qs·ks·dot) = qs·ks·relu(dot)`，于是改成：

- `relu` 直接作用在 int32 的 dot 上（16 行里有 12 行是 padding 的零，int32 更便宜）；
- `q_scale` 按头乘一次，`k_scale` 在“头求和”之后按列乘一次（每页少一次 `[16,256]` fp32 乘法）；
- 逐元素除法改成乘标量倒数（kernel 里只算一次），bf16 也一起去掉了除法。

实测（int8，kernel 模式，14 shape）：均值 SpeedUp **0.582→0.703**，逐档 −15~24%；
rows=512/2712 2.361→1.892ms，320 行 1.596→1.214ms。operator 模式均值 0.588→0.620
（大档 −16~−24%，小档 host 为主、噪声内）。bf16 中性（0.566→0.567）。

同一轮还试了 decode 的 K 载入 `make_block_ptr`（prefill 上 −8~9%）：decode 上
0.566→0.561，无收益——decode 的载入 mask 是常量 `offs_p < PAGE_SIZE`，逐元素地址
本来就便宜，描述符构造反而多了一点开销；已回退。

## 27. TLE 流水化探测（步骤 0/1，2026-12-01）

**背景**：PR #1114（TLE paged FlashAttention）用 `tle.scope` + `tle.dsa.copy` +
`sync_block_set/wait` 做了 cube/vector 双缓冲，decode 场景相对 CANN FIA 4.95×。
我们的 decode score kernel 的 msprof 瓶颈正好是“搬运没重叠”（MTE2 65%、GM→L1 45%、
Scalar 82%、Cube 15%），所以先探测这套 API 在本机工具链上能不能用。

**环境**：910B4 / CANN 9.2.1 / triton 3.5.1 / FlagTree 0.7.2a1+ascend3.5
（PR 的环境是 CANN 9.0 + FlagTree 0.7.0）。

**探测脚本**：`docs/qsa_tutorials/assets/tle_scope_probe.py`（同一个 64 页打分循环的
五个变体）；两个失败的最小复现和完整报错见 `docs/qsa_tle_sync_block_repro.md`。实测：

| 变体 | 结果 |
| --- | --- |
| baseline（单 scope） | 15.5 us |
| 只把尾巴（relu/sum/store）包进 `al.scope("vector")` | **11.5 us（0.74×），逐位一致** |
| 把 load+dot 包进 `al.scope("cube")` | **编译失败**（lowering 阶段） |
| 任意 `sync_block_set/wait`（al/tle、各种 PIPE、循环内外） | **编译失败**：`[BytecodeToLinalgIRByBishengirOpt] attempting to parse a byte at the end of the bytecode ... version 6 produced by MLIR22.0.0git` |
| cube 写 GM + vector 重读（无 sync） | 能编但**结果错**（maxdiff≈85，读写竞态） |

**步骤 1（只加 vector scope，不做双缓冲）落到真实 kernel**：

- 正确性：`tests/test_qsa_select_paged_decode.py` 106 passed / 12 skipped；
- 整 kernel **没有收益**：14 shape 均值 SpeedUp **0.567→0.555**（逐档 −7.8%~+13.2%，
  在噪声内或略降），score-only 512 行 1.513ms vs 改前 1.487ms。已回退。
- 原因：合成循环里“尾巴”占比大（无 mask、无 page_table、无 k_scale），把尾巴钉到
  vector 核就有 26% 收益；真实 kernel 是 DMA/mask 主导，scope 边界与 GM 往返抵消。

**结论**：**本版工具链上 TLE 流水化不可行**——`sync_block_set/wait` 无法 lower
（bytecode 版本不兼容），cube scope 单独包 dot 也编不过，所以步骤 2 的双缓冲被工具链
卡住。可选路径：等 FlagTree/CANN 修复 sync 的 bytecode 兼容；或直接走 custom op
（AscendC 手写双缓冲），后者本来也是我们给 decode 的最终建议。

---

## N. 内页 K tile 去 mask（2026-12-01）

**改了什么**：score kernel 里 K tile 的 load，对“非最后一个物理页”走**无 mask**
的单描述符 DMA；只有最后一页保留 `mask=offs_p < PAGE_SIZE, other=0.0`。
`page_size=192 < BLOCK_N=256` 时多读的 64 行落在下一页（或本页后面的合法内存），
其分数列被 `live` 里的 `offs_p < PAGE_SIZE` 丢弃，所以结果逐位不变。

```python
if INTERIOR_UNMASKED:
    if physical_page < num_pages - 1:
        keys = tl.load(k_ptrs)                     # 单描述符，无 mask
    else:
        keys = tl.load(k_ptrs, mask=..., other=0.0)
else:
    keys = tl.load(k_ptrs, mask=..., other=0.0)
```

**为什么只给 bf16**：int8 上同一个改动反而 **+5.6%~+7.0%**（1 字节数据下多搬
64 行的代价 > 省下的描述符/mask 开销），所以 `INTERIOR_UNMASKED=(num_pages>=2) and not is_int8`。

**结果**（A/B，min-of-3，整算子）：

| rows | bf16 改前 | bf16 改后 | 变化 |
| ---: | ---: | ---: | ---: |
| 256 | 1138.3 us | 1096.8 us | −3.6% |
| 512 | 2227.4 us | 2123.1 us | −4.7% |
| 64 | 586.1 us | 597.3 us | +1.9%（噪声内） |

14 shape bf16 kernel 算术平均 SpeedUp：**0.58 → 0.61**（512@2712 复测 0.555，
512@512 0.560）。正确性：`tests/test_qsa_select_paged_decode.py` 106 passed，
logits 与改前逐位一致（bf16/int8，rows=1/8/64/512）。

**同批试过但无效/更差**：

| 尝试 | 结果 |
| --- | --- |
| 只去掉 K load 的 `other=0.0` | ±0.1%（无变化） |
| 简化 `live` 的 mask 链（5 项 → 3 项） | 0% |
| `tl.range(num_stages=2)` | 0% |
| `_SCORE_UNROLL = 8` | **+21%** |
| `_SCORE_MAX_BLOCK_N = 128 / 64`（页内 2/3 个 tile） | **+22% / +53%** |
| `_score_programs` 20 → 40（两波） | 256 行 −2.5%，512 行 −1.0%，小 batch 持平 |

## O. 宽 batch 分页 lane（2026-12-01）

**改了什么**：`rows >= cores` 且 bf16 时，把 page 循环再按 `grid[1] = 4` 切成
4 条 lane（20 行组 × 4 lane = 80 个 block），每个 block 只跑自己那条 lane 的
page（`lane_page = pid1`，`page_stride = num_programs(1)`）。int8 保持 `grid1 = 1`。

**动机**：每行 `visible` 在 8192~16896 之间（1~2 倍差异），`grid1=1` 时一行由
一个 block 独占，整体尾部就由“visible 最大的那一行”决定；分 4 条 lane 后同一行的
page 流被 4 个 block 均摊，且 80 个 block 在 20 个 cube 核上形成两波，DMA 启动/
收尾也能互相盖住。

**结果**（A/B，min-of-3，整算子，bf16）：

| rows | 改前 | split2 | split4 | split8 |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 1100.5 us | −9.2% | **−9.6%** | −1.4% |
| 320 | 1350.0 us | −6.5% | **−7.7%** | — |
| 512 | 2071.4 us | −6.0% | **−8.2%** | −0.2% |
| 128 | 769.3 us | −0.1% | +0.5% | — |
| 32/64 | — | −1.8%/−0.2% | −1.8%/−0.2% | — |

int8 上 split4 为 −1.7%~+2.1%（噪声内），所以 int8 不开。

14 shape bf16 kernel 算术平均 SpeedUp：**0.61 → 0.63**
（512@2712 单独复测 0.594，512@512 0.567；bench 长序列里 512@2712 偶发 2.6 ms 的
profiler 毛刺，需单独复测）。

**同批验证无效的项**：

| 尝试 | 结果 |
| --- | --- |
| K load 换 `tl.make_block_ptr`（保留内页无 mask 快路） | −0.1%（无变化） |
| `TILES_PER_PAGE==1` 时省掉 `//`/`%` | 0% |
| `tl.max_contiguous/multiple_of` 提示 | ±1%（噪声） |
| `_score_programs` 20→40（两波） | 256 行 −1.5%，512 行 −2.5%，但不如 split4 |
| 40 行组 + split2 组合 | 比单独 split4 差 1~2% |
| int8 `page=192` 精确双 tile（128+64，无 padding） | **+24~31%**（2 个 dot/fixpipe/reduce 的开销 > 省下的 64 行） |

**结论**：宽 batch 的收益来自“把 page 流摊到更多 block”，而不是行分组；页内精确
切分在 int8 上得不偿失；K load 的单个描述符形式编译器已经会生成，block_ptr 没有
额外收益。

## P. TLE 宽度规则的数据补充（2026-12-02）

decode 的 TLE 安全窗口改为与 prefill 相同的段数规则
（`seg_len = 2048 if columns <= 16384 else 4096; cdiv(columns, seg_len) <= 7`）
后，用 capture ratio 复核了几组宽度（rows=8，k=512，随机分数）：

| columns | 段数（2048/4096） | TLE capture ratio | TLE vs persistent 时间 |
| ---: | ---: | ---: | --- |
| 15360 | 8 × 2048 | **0.9826**（丢分） | 慢 +40.5%（8 行）/ +2.0%（32 行） |
| 20480 | 5 × 4096 | 1.0000 | — |
| 24576 | 6 × 4096 | 1.0000 | 快 −22.3%（8 行）/ −37.4%（64 行） |
| 28672 | 7 × 4096 | 1.0000 | — |

结论：

- 8 段宽度（14337–16384、28673–32768）确实会丢分（15360 上 capture 0.9826），
  拒绝它们既修正确性、也不亏速度；
- 5–7 段的 4096 倍数（20480/24576/28672）在 TLE 上是**正确**的（capture 1.0000）；
  其中 24576 实测比 persistent 快 22.3%（8 行）/ 37.4%（64 行），20480/28672
  只验证了正确性、未测时间，不能把 20%–37% 外推到所有 5–7 段宽度。
- capture ratio 是"选中分数总量 / 参考 top-k 总量"，不等于"错误下标占比"：
  边界附近的错误下标可以很多而分数总量只差一点（15360 上两者不能互相换算）。

## Q. 未定位的间歇性失败（2026-12-02）

`tests/test_qsa_select_paged_prefill.py::test_ascend_prefill_narrow_width[contexts0]`
在一次混合子集运行中失败过，随后同一子集重跑、单测重跑、全量运行均通过。目前无法
归因（不是确定性复现），**暂记为未定位的间歇性失败**。

如果再次出现，需要同时保存：随机 seed、pytest 运行顺序（前序用例）、当时的
TopK 路由（`_TLE_TOPK_BAD_VOCAB` / `FLAGGEMS_ASCEND_QSA_TOPK` / `VLLM_QSA_NO_GROUP`
等环境变量）、以及 logits/workspace 缓存状态，否则无法区分是用例间的状态泄漏还是
设备/编译器抖动。

## R. 负载分布与调度实验（2026-12-02，负结果）

> 适用形状：910B4，page_size=192，BLOCK_N=256，H=4，D=128，DQL=1，
> columns=16896（物理池 2712/512），bf16/int8。其它形状需要重新测，结论不自动迁移。

### R.1 分布敏感性（间接测量，未隔离调度长尾）

固定 512 行、总页数相近（相差 0.6%~0.7%），只改 visible 在行间的分布
（score-only，device 时间，"页数"为 Σceil(visible/192)）：

| 分布 | 页数 | 时间 | 每页 |
| --- | ---: | ---: | ---: |
| 生产型随机 U[8192,16896] | 33507 | 1185.5 us | 35.38 ns |
| 同总页数的均匀分布 | 33280 | 1124.9 us | 33.80 ns |
| 对抗型（每 20 行一个长行） | 23186 | 1027.1 us | 44.30 ns |
| 对抗型同总页数的均匀分布 | 23040 | 855.3 us | 37.12 ns |

**可以说的**：相近总页数下，visible 的行间分布会显著影响性能——生产型每页 +4.7%、
总时间 +5.4%；对抗型每页 +19.3%、总时间 +20.1%。结果与"静态 row 分配造成负载
不均衡"的假设一致。

**不能说的**：不能把差异全部归因于核间长尾。改变 visible 分布同时会改变：

- 实际访问的物理页集合与 cache 命中；
- 每个 lane 的有效迭代数与尾部展开行为；
- 同时在途的 DMA 数量和请求分布；
- program 之间的执行重叠。

另外两组页数并不完全相同（0.6%~0.7%），kernel 时间也未必与页数严格线性。
所以这组数据支持"分布敏感性"，**尚未隔离出纯粹的调度长尾成本**。
本轮也没有拿到逐核结束时间，属于同工作量、不同分布的间接测量。

### R.2 连续 page-chunk 静态重映射——否决

把"固定 row + 交错 page lane"换成扁平 `(row, chunk)` 任务（每任务连续 CHUNK 页，
80 个 program 轮转领取；Q/元数据每任务重读一次）：

| CHUNK | 生产型随机 | 对抗型偏斜 |
| ---: | ---: | ---: |
| 8 | **+28.9%** | −1.9% |
| 16 | **+15.5%** | −2.6% |
| 32 | **+13.9%** | −9.8% |

正确性与现有实现逐行一致（rows=8/512 选择集完全相同）。

**结论**：生产分布下退化 14%~29%，足以否决这个实现。退化可能来自"连续页分配、
每任务重读 Q、任务粒度变化"的共同作用，**没有分别量化**；鉴于整体明确为负，
不再拆分实验。

结论只限定到：**已测的连续 page-chunk 版本没有收益**；不据此否定所有静态映射。

### R.3 scalar 敏感度与简化实验

- 每页插入 32 条依赖型标量运算：1192.5 → 2022.5 us（+70%）。这说明新增的依赖链
  能显著拖慢执行；它**不等于**测出了单条 scalar 指令的成本，也**不证明**原有的
  scalar busy 全部是算术执行（更可能是打乱了 4 路展开/调度）。
- 已测的源码简化均无稳定收益：live mask 5→3 项、`TILES_PER_PAGE==1` 的 div/mod 特化、
  关多缓冲去掉 `remui+select`。
- 注意：这三项没有逐一核对差异 IR，不能排除"源码改了、生成代码没变"。
  因此结论限定为：**这三类简化不再投入**，而不是"所有可删标量都排除了"。
- "scalar 是执行还是等待"仍未分离；需要 flag 等待是否计入 scalar busy 的底层口径，
  或逐核时间线。

### R.4 动态调度的实际模型（未实现）

现状是"一行由 4 个 page lane 共同评分"，每个处理该行的 program 各准备一次 Q
（不是全设备每行只准备一次）。所以动态调度不是简单的"atomic 领取 row"：

| 任务单位 | 代价 |
| --- | --- |
| `(row, lane)` | 每行约 4 次领取；保留各 lane 的交错页面集合，最接近现状 |
| row（4 个 lane 组共同领取） | 需要组内共享 row ID、协调与同步 |
| row（单 program 完成整行） | 调度更简单，但失去现有 page split 的效果 |

即便选 `(row, lane)`，仍需新增计数器初始化、原子领取、以及缓存/并发管理。
考虑到生产分布只有几个百分点的差距，暂缓是合理的。

### R.5 结论

1. 当前生产分布下，继续 Triton 微调的预期收益已经很低；
2. 已测的连续 page-chunk 映射明确退化，保留 row + 交错 lane；
3. 已测的三类 scalar 简化无收益，停止同类实验；
4. 动态调度保留为**条件性备选**：只有真实线上分布显示更严重的失衡时再评估；
5. 若要明显超过当前 score 性能，应评估能减少实际命令、数据交接或同步次数的
   结构性实现；AscendC 是候选，不是自动带来加速的保证。

## S. 与 CANN `npu_lightning_indexer` 的归因对照（2026-12-03）

完整数据、口径与复现见独立文档 `docs/qsa_decode_vs_cann_indexer_analysis.md`。
这里只记录结论，避免下次再从“score kernel 的 scalar 占比”推错方向。

### S.1 分解（rows=512，bf16，kernel 模式）

| 组件 | µs |
| --- | ---: |
| 我们 score | 1198.9 |
| 我们 top-k | 585.1 |
| 我们总算子 | 1784.0 |
| CANN 总算子（k=512） | 1099.2 |
| CANN 总算子（k=8） | 1100.7 |

`sparse_count` 8→2048 只 +3.3 µs（+0.3%），输出宽度确实变化；同一算子
`aiv_vec_time` 在三个 k 下都是 431.0 µs → **它的选择阶段与打分重叠，边际成本为 0**。

### S.2 管线形态（per-core 平均，rows=512）

| | 我们 score | CANN |
| --- | ---: | ---: |
| Block / Mix | 80 / 160 | 20 / 40 |
| aic_time | 1188.2 | 1061.4 |
| aic_mac_ratio | 0.185 | 0.155 |
| aic_scalar_ratio | 0.899 | 0.928 |
| aic_fixpipe_ratio | 0.335 | 0.830 |
| aiv_vec_ratio | 0.150 | 0.367 |

两边都是“AIC scalar 90% 左右 + MAC 15~19%”，所以 scalar 占比是形态，不是差距。
我们的 AIV vec 只有 15%（约 178 µs），CANN 在同样的 AIC 窗口里塞了约 426 µs
向量工作——差距在**重叠**，不在单侧效率。

### S.3 已否决的“藏 top-k”办法

- 两流并发（score ∥ topk，同一 logits buffer）：1797.3 vs 单流 1820.9，
  只省 1.3%。score kernel 的 80 block 已占满 20 AIC / 40 AIV。
- 按行切块 + 跨流事件流水：2 块 3.3 ms、4 块 6.6 ms、8 块 10.2 ms，远差于不切。
- 换 `radix_hist` 选择路线（O(n) 直方图）：同形状 71.5 ms，比 segmerge 慢 125×，
  因为 `tl.histogram` 在这个后端不可用。**“换个选择算法”不是免费的。**

### S.4 结论

1. 差距的 33% 是串行的 top-k；把 top-k 变成 0 成本后，rows=128/256/512 从
   落后 1.74/1.62/1.62× 变成 1.12/1.07/1.09×，rows=1/8 反超 3×/1.27×。
2. 真正的结构性手段只有“同一 kernel 内 AIC 打分与 AIV 选择接力”（CANN 形态）；
   它需要 TLE `sync_block_*`（CANN 9.2.1 上编不过，见 §27）与
   144 KB UB（与 64 KB K tile 抢 192 KB），短期不可行。
3. 可以立刻做的两件事：①int8 score 尾巴（1239 vs CANN 986，最多 250 µs，
   只影响 int8）；②自研“阈值预筛 + 小窗口排序”的精确选择（585→~200 µs，
   整个 decode 约 1.25~1.3×），注意不能用 `tl.histogram`。

## T. 自研 top-k + 融合的可行性探测（2026-12-03）

背景见 §S：差距的 33% 是串行的 top-k（585 µs @ rows=512），CANN 把它盖在打分里。
这里记录“自己实现选择并融进 score kernel”这条路的四组探测（数据同
`docs/qsa_decode_vs_cann_indexer_analysis.md` §11）。

### T.1 选择原语（rows=512、16896 列、fp32、每行一个 block）

| 原语 | µs | 备注 |
| --- | ---: | --- |
| `count(x>thr)` 一遍（BLOCK=4096） | 31.4 | 带宽 1.1 TB/s；8 遍 243、16 遍 528 |
| 行内 `max` | 35.1 | 同上 |
| rank 压缩写索引（scatter） | **8276** | 每个 lane 一次标量写 |

→ 计数便宜、**压缩落盘不可用**。输出 `[rows,k]` 连续结果只能靠排序网络
（TLE `sort_1d_pack`）。这也解释了 `radix_hist` 同形状 71.5 ms 的来源。

### T.2 跨 kernel 并发（含给 AIV 留空闲）

| 组合 | µs |
| --- | ---: |
| score 20×4 → topk（单流，真实算子） | 1766.6 |
| score 限 grid=(20,1) | 1362.5 |
| topk 单独 | 570.0 |
| score(20,1) ∥ topk（两流） | 1844.8 |

→ 仍然 `≈ sum`；少开块还让 score 慢 164 µs。**本栈不做 grid 级共调度。**

### T.3 同 kernel 内 AIC/AIV 重叠（探针）

| 变体 | µs |
| --- | ---: |
| 只 dot（238.2） | 238.2 |
| 只向量（541.2） | 541.2 |
| 两者（无依赖） | **613.3** |

`sum`=779.4、`max`=541.2 → 盖住 dot 的 70%。**“向量部分太小藏不住”不成立**
（select 570 µs AIV vs score 1199 µs AIC，比例 0.48）。

### T.4 把 sort 注入真实 score kernel：编译器拒绝

- 注入前（同一份源码拷贝）1201.5 µs，与生产 1189 一致；
- 注入后 `ConvertLinalgIRToBinary` → `LLVM ERROR: Unknown PIPE!`（bishengir abort）；
- 另试 `auto_tile_and_bind_subblock=False`、`enable_auto_bind_sub_block=False`：同样崩溃。
- UB 不是障碍：k=512 的 sort tmp = `4*512*2 + 1024*4 + 4*512*2` = 12288 floats
  = 48 KB，加 src 16 KB + props 4 KB ≈ 68 KB，可与 64 KB K tile 共存
  （144 KB 是 k=2048 的 `S4096_K1_128_K2048`）。

### T.5 最小复现与结论（决定性）

把问题缩到最小（20 block、无循环/页表/mask）：

| 最小 kernel | 结果 |
| --- | --- |
| 只 `dot` | ✅ |
| 只 `sort_1d_pack` | ✅ |
| `dot` + `sort` | ❌ `Unknown PIPE` |
| `dot` + `sort` + 显式 `sync_block_set/wait` | ❌ 同一处 |

→ **TLE 向量自定义算子与 `tl.dot` 不能共存于同一 kernel**（CANN 9.2.1 +
FlagTree 3.5.1）。`run_pipe` 只是就地内联角色函数 + 补事件，生成的 kernel
仍同时含两类算子，因此不改变结论。融合方向在本版工具链上终止。

剩余可做：①两级归并收紧（把 `merge_level` + `merge_final` 合成一次，
预期 50~100 µs，约 3~6%）；②int8 打分尾巴（只影响 int8，最多 250 µs）；
③等编译器/AscendC。

## U. int8 score 尾巴与 dot M 收窄（2026-12-03）

§S 里 int8 的账是 score 1239 + topk 594 = 1833 µs，而 CANN quant 只要 987。
按“只改 int8 尾巴”的目标查下去，最后落在一个和 dtype 无关的点上：**dot 的 M 补多了**。

### U.1 int8 的逐管线对照（rows=512）

| | 我们 score | CANN quant |
| --- | ---: | ---: |
| task | 1213.8 | 901.7 |
| Block / Mix | 20 / 40 | 20 / 40 |
| aic mac | **9.6%** | **41.8%** |
| aic scalar | 56.3% | 72.2% |
| aiv vec | **52.9%** | 44.4% |
| aiv scalar | **47.8%** | 19.9% |

两点：①CANN 把 q 补到 64 head，MAC 工作量是我们的 3.3 倍，仍然快 253 µs；
②`Mix = 40` 说明 int8 的 20 个 block 已经占满 40 个向量核，所以
**加页 lane 无效**（实测 lanes=1/2/4/5 → 1206.6 / 1216.4 / 1238.4 / 1253.1 µs），
`INTERIOR_UNMASKED` 对 int8 也是负收益（+105 µs，32 KiB tile 读 256 行多 33% 流量）。

### U.2 epilogue 消融（rows=512，int8，同一份源码注入）

| 变体 | µs |
| --- | ---: |
| 现状：`max(int32,0) → fp32 → *qs[:,None] → sum → *ks` | 1190.0 |
| 改成 fp32 `libdevice.relu` | 1195.1（无差别，说明 relu 不是成本） |
| 去掉 `*qs[:,None]`（错结果，仅计时） | 1020.2（**−170**） |
| 再去掉 `*ks` | **902.2**（**−288**，几乎正好 = CANN 901.7） |

两个反量化乘共 288 µs，都在向量核上；CANN 的 fixpipe 占比比我们高 216 µs，
反量化在它那边走 fixpipe（`pre_quant`/`pre_relu` 只能做类型转换和 relu，
Triton 没有暴露 per-channel dequant，所以抄不了）。

试过两个语义等价的调度改法，都只在噪声内（本机同一 kernel 多次跑有 ±6% 漂移）：

- 把 `k_scale` 的 DMA 提到 dot 之前：−0.1%；
- 把 `1/sqrt(d)` 折进 `q_scale`（每行一次），省掉 store 前的那次 `*inv`：−1.6%。

### U.3 真正的收益：dot 的 M 不必补到 16

`_SCORE_PAD_HEADS = 16`（注释写的是 “tl.dot minimum M”）是个错误假设：
M 只要覆盖真实 head 数，cube 内部会补到自己的 fractal。把 4 个 head 补到 16，
只是把每页的 epilogue（relu / int32→fp32 / `*qs` / 头归约）和 fixpipe 流量放大 4 倍。

生产 grid 下的实测（**logits 逐位一致**，maxdiff = 0.0）：

| 配置 | M=16 | M=8 | M=4 |
| --- | ---: | ---: | ---: |
| int8，grid 20×1 | 1276.0 | 1139.1（−10.7%） | **1123.4（−12.0%）** |
| bf16，grid 20×4 | 1198.5 | 1172.1（−2.2%） | **1157.3（−3.4%）** |

落地：`_score_pad_heads(device_index, heads) = max(4, next_pow2(heads))`，
且**只在 910B 上启用**（判据与 prefill 的 `_is_910b` 相同），其它芯片保持 M=16
（M<16 未在 A5 上验证）。`_SCORE_MAX_HEADS=16` 仍然作为支持的 head 数上限。

### U.4 验证

- 14 个 shape 交替 A/B（旧 M=16 vs 新 M=max(4,pow2)），全部 ≥1.01×：

| | 最小 | 最大 | 算术平均 |
| --- | ---: | ---: | ---: |
| bf16 | 1.010×（rows=1） | 1.105×（rows=32） | **1.038×** |
| int8 | 1.020×（rows=1） | 1.172×（rows=32） | **1.105×** |

- 对 CANN 基线的 14-shape 算术平均（kernel 模式）：bf16 **0.638 → 0.676**，
  int8 **0.716 → 0.756**（CANN 侧绝对时间本身有 ~2% 漂移，以交替 A/B 为准）。
- `tests/test_qsa_select_paged_decode.py` + `tests/test_qsa_select_paged_prefill.py`：
  181 passed / 152 skipped（与改动前一致）。
- 提交 `d9f294e`。

### U.5 后续（同一手法，未做）

prefill 的逐行 kernel 也是 `block_h = max(16, next_pow2(heads))`（4 head → 16），
同样把 M 补大 4 倍；prefill 在 512×16896 上是 2.7 ms 量级，值得单独 A/B。

## V. prefill 的同类 M 收窄（2026-12-03）

§U 的手法在 prefill 上还有一份：`block_h = max(16, next_pow2(heads))`。
4 head 补到 16 同样把每页 epilogue 与 fixpipe 放大 4 倍。改成和 decode 相同的
`_score_pad_heads()`（910B 才收窄，其它芯片 M=16），提交 `8f82f85`。

18 个 prefill case、交替 3 轮 A/B、`block_indices` 全部逐元素一致：

| | 平均 | dql=1 各档 | dql>=16（grouped） |
| --- | ---: | ---: | ---: |
| bf16 | **1.023×** | 1.01 ~ 1.065× | ~1.00× |
| int8 | **1.075×** | 1.03 ~ 1.13× | ~1.00× |

grouped 路径不变是预期的：它的 dot M 是 `GROUP_ROWS=16`（16 行 query），
不是 head 数，只有它的逐行尾路径会用到 `BLOCK_H`。

## W. 新分支：pad 收窄 + 两个 top-k 提交（2026-12-03）

### W.1 分支结构

`qsa_pad_plus_topk`（从 `qsa_select_paged_prefill_and_decode` 的 `d9f294e` 起）：

| 提交 | 内容 |
| --- | --- |
| `d9f294e` | decode score 的 dot M 收到真实 head 数（§U） |
| `8f82f85` | prefill 逐行 kernel 同样的 M 收窄（§V） |
| `fdc0c1d` | cherry-pick `9ea4aa0`：跳过整段落在 `n_eff` 之后的 seg-sort 任务 |
| `af28d8b` | cherry-pick `ff8c7eb`：segmerge k≤1024 路线 grid 40→200（k>1024 保持 40） |

两个 cherry-pick 无冲突，落地后的 `persistent_topk.py` 与**之前工作区里那份未提交
改动逐字节一致**——也就是说本文件里 §S 之后的所有测量（0.676/0.756 那两次）
其实都已经含这两个优化，只有“正式成为提交”这一步是新的。

### W.2 隔离 A/B：两个 top-k 提交到底值多少

用只含 pad 的 worktree（`8f82f85`）对比新分支，只测 top-k（同一 harness）：

| | 仅 pad | +两个 top-k 提交 | 差 |
| --- | ---: | ---: | ---: |
| rows=512 top-k | 664.7 µs | **568.4 µs** | **−14.5%** |
| rows=128 top-k | 198.1 µs | 171.7 µs | −13.3% |

≈ rows=512 的 decode 算子 −5.5%，与提交时的记录（topk −15.5%、decode −4.9~5.3%）一致。

### W.3 对 CANN 基线的 14/18 形状算术平均（kernel 模式，新分支）

| | 改前（会话开始） | 现在 | 说明 |
| --- | ---: | ---: | --- |
| decode bf16 | 0.638 | **0.660** | 今天的净增量来自 pad：A/B 1.038× |
| decode int8 | 0.716 | **0.778** | 今天的净增量来自 pad：A/B 1.105× |
| prefill bf16 | — | **1.072** | pad A/B 1.023× |
| prefill int8 | — | **1.298** | pad A/B 1.075× |

均值口径有 ±2% 的跑间漂移（CANN 侧绝对时间也在漂），同进程交替 A/B 的数字
（1.038/1.105/1.023/1.075）是更可靠的相对量。

## X. 原型：把 sort + topk 融进一个 kernel（2026-12-03，未达标）

思路见 §W 之后的讨论：不碰 `tl.dot`，所以 §11 的编译器 bug 不适用；把
`seg_sort` + `merge_level` + `merge_final` 三个 launch 合成「一行一个 CTA：
先排各段、再归并」的单 kernel。是否让编译器走 multibuffer 不影响结论——
每段载入只有 16 KB，相对 6.2 µs/段的排序只是零头。

### X.1 结果（4 段，cols=16384；归并部分逐字复用 `_segmerge_merge_unpack`）

| rows | 融合版 | 现状（sort+merge 三连发） | 比 |
| ---: | ---: | ---: | ---: |
| 128 | 124.0 µs | 114.2 µs | **0.92×（回退）** |
| 512 | 399.7 µs | 433.3 µs | **1.08×** |

正确性：`sorted(out) == sorted(base)` 逐行一致（128/128、512/512）。

### X.2 为什么没到 10%

1. 收益来源只有三项：少 3 次 launch、proposal 少一次 GM 往返（约 10 MB）、
   各 block 处于不同阶段时的 vec/scalar 互补。前两项合计只有 ~20–40 µs；
   第三项在「一行一个 CTA」下很弱（同一 block 内排序→归并严格串行）。
2. rows=128 时融合版反而慢 8%：现状的排序用 200 个 block（§W 的 −15% 就来自
   这个），而融合版一行一个 CTA 只有 128 个，波次更碎、尾块更差。
3. 5 段（cols=16896，生产形状）还需要一次额外的 2 路归并（把第 5 段折进第 4 段），
   而归并算子只在其原有调用形态下稳定：把 way/长度/目标槽改成动态后，
   要么 `vector core exception`（独立调用），要么只从 way 0 取数、提前停在
   ~450–510 条（融合 kernel 内）。同样的 proposals 交给生产 kernel 就完全正确，
   说明是调用的形态问题，不是数据问题。

### X.3 结论与下一步（如果还要做）

- 结论：**当前结构下融合只有 0–8% 的 top-k 收益，且有 rows=128 的回退，低于 10% 的门槛**；
  按「达标再接入」的约定，不并入算子。
- 如果要继续，下一步只有两条：
  1. 把 grid 改成持续化（200 块跨行），需要把归并 body 里的 `if N <= TOPK: return`
     改成 `if N > TOPK:` 包裹（Triton 不允许循环内 return），预期能修掉 rows=128 的回退；
  2. 用「先把第 5 段 2 路折进第 4 段、再跑标准 4 路」的形状，避免动态 way/长度。
- 两条都做完之前，不建议把它当作「融合可行」的证据。

## Y. 融合选择原型的落盘与 TensorView 复查（2026-12-03）

- 原型已固化为仓库内独立文件 `tools/qsa_fused_select_proto.py`（不接入 dispatch）：
  4 段形状逐行精确、可扫描 grid；cols=16384 时 rows=128 0.90×、rows=512 1.07×
  （grid 从 rows 改到 200/40 都不改变结论，所以 128 行的回退来自融合结构本身）。
- TensorView 复查（`docs/qsa_select_paged_decode_tensorview_opportunities.md` §9）：
  gather view + `tl.dot` **能编译且数值正确**（maxdiff 3.8e-06），和
  `tle.dsa.alloc`+dot 的崩溃不同；但 4 页/16 KB 的 gather 比连续 load 贵约
  4.6 µs，说明瓶颈从「编译」变成了「每次 gather 的固定开销」，
  需要更大 tile（64~128 KB/次）才可能摊薄。
- 融合选择 kernel 本身没有 gather，TensorView 在它里面没有落点；
  于是 tensorview 只能回到 score kernel 的路线，与本轮融合正交。

### Y.1 TensorView 大 tile A/B：被编译器挡住（2026-12-03）

按要求做了「score kernel 一次 gather 2 页」的原型并尝试 A/B，结论是**无法形成
有效对比**：2 页对齐（N=384）因非 2 的幂在 `ConvertLinalgIRToBinary` 失败；
补到 512 的 2D 形态因 gather 落 UB、dot 要 CBUF 而失败
（`expected 'cbuf', but provided 'ub'`）；能编过的只有 N=128，比现状的 256 更小。
详见 `docs/qsa_select_paged_decode_tensorview_opportunities.md` §9.1。

## Z. score 的 AIC scalar：M 收窄后重新调流水（2026-12-03）

问题：score 的 `AIC scalar` 占该阶段 90%（1038/1150 µs），能否在「让别的部分慢一点」
的前提下换回来？——**能，而且最便宜的一刀不在算法，而在把 M 收窄后失效的旧调参重扫**。

### Z.1 为什么旧调参失效

`_SCORE_UNROLL=4` / `num_stages=默认2` / bf16 页 lane=4、int8 页 lane=1，都是在
**M=16、每页 epilogue 大 4 倍**时定的。M 收到真实 head 数后，每页的 relu/转换/
加权归约小 4 倍，循环体的平衡变了：scalar 更主导，能挂的 descriptor 更多。

### Z.2 两个旋钮（score kernel 单测，3 轮交替中位数）

| dtype | rows | 旧 | 新 | 差 |
| --- | ---: | --- | --- | ---: |
| bf16 | 128 / 512 | unroll4 / ns2 | **unroll4 / ns1** | −4.7% / −3.6% |
| int8 | 128 / 512 | unroll4 / ns2 | **unroll8 / ns1** | −5.6% / −5.7% |
| bf16 | 128 / 512 | lanes=4 | **lanes=2** | −4.7% / −1.8% |
| int8 | 128 / 512 | lanes=1 | **lanes=2** | −6.6% / −3.9% |

注意 unroll 与 num_stages 必须一起动：bf16 的 `unroll=8 + ns2` 是 **+25%**；
`unroll=16` 两种 dtype 都退化。页 lane=8 也是 +20%。

这就是「让别的部分慢一点」的具体形态：`num_stages=1` 减少流水缓冲，
换来每页更少的簿记；int8 因为 tile 只有 32 KiB 且 epilogue 更重，用更深的 unroll
（8）把更多 descriptor 挂在飞行中才划算。

### Z.3 落地与整体效果

提交 `d026419`（unroll/ns）+ `69ef21c`（lanes）。op 级 4 轮交替 A/B（对比调参前）：

| dtype | rows=128 | rows=512/2712 | rows=512/512 | 均值 |
| --- | ---: | ---: | ---: | ---: |
| bf16 | 1.019 | 1.032 | 1.041 | **1.031** |
| int8 | 1.028 | 1.036 | 1.032 | **1.032** |

小 batch 无回退（rows=1/8 在噪声内，rows=32~64 也更快）；测试 181 passed / 152 skipped。

### Z.4 再往下还卡在哪

- **每页 scalar 的大头是「每页一条链」**（页表标量读 + 描述符构造 + ~5-6 个 flag +
  1 个 C2V sync）。要实质减少只能让「一次 dot 吃更多列」，即 2 页/tile：
  bf16 下 [512,128] tile 就是 128 KB，而把两个非相邻物理页拼成一个 tile 还需要
  另一个 128 KB 临时区 → 超 192 KB UB；走 L1 拼装（AscendC 的 `KeyNd2NzForPA`）
  则需要 `tle.dsa.alloc(L1)`，与 `tl.dot` 同 kernel 会触发 `Unknown PIPE`。
- 页表预取：Triton 没有「动态索引一个张量」的能力，TLE buffer 又被上面那条挡住。
- 逐页 flag/scope 精简、mask 5→3 项、block_ptr、自动多缓冲开关：均已实测中性或负收益。

## AA. 两项负结果 + 优化手册（2026-12-03）

### AA.1 `num_warps` 重扫（M=4 后）

1/2/4/8 四档，score kernel 单测：bf16 rows=128 是 318.0/317.8/317.4/317.0 µs；
int8 rows=512 是 1005.8/—/1004.5/1004.9 µs。**噪声级，不动**。

### AA.2 int8 的 `k_scale` 读路径

profile 显示 int8 最忙的是 AIV mte2（497 µs / 0.50）。拆开算：
K tile 32 KiB/页 × 33,800 页 ≈ 1.08 GB；`k_scale` 384 B/页 ≈ 13 MB（约该管道的 2.6%）。
所以 AIV mte2 是 **K 字节主导**，`ks` 的读路径没有可优化空间；
此前"提前发 ks DMA"（−0.1%）与"interior-unmasked 给 int8"（+105 µs）也都验证过。

### AA.3 文档整理

新增 `docs/qsa_optimization_handbook/`（13 篇，**已于 2026-12-08 被 `docs/qsa_guide/` 取代并删除**）：总览/术语/索引 + 9 篇"每种已落地优化"
（工作项与页 tile、并行形状、流水参数、dot M、K 载入、int8 尾巴、选择 segmerge、
prefill 分组、host/workspace）+ 2 篇"没落地的实验"与"厂商 AscendC 对照" +
1 篇"工具链缺陷与最小复现"。每篇统一结构：机会 → 优化前源码（就地注释）→
优化后源码 → 机制 → 参考实现 → 可泛化思想 → 数据/复现 → 边界与坑。
早期过程性文档在 README §6 里标注为"历史"，结论冲突时以手册为准。

## 28. “只搬 visible 的 KV”到底能省多少？（2026-12-05 复测）

分两层看：

**按页**：已经是 visible-only。page 循环上界是 `cdiv(visible, PAGE_SIZE)`，行内看不见的页
根本不进循环；`visible <= block_topk` 的行整行跳过。这层没有浪费。

**页内**：`BLOCK_N=256 > PAGE_SIZE=192`，每个 interior page 多搬 64 列。代码里有
`INTERIOR_UNMASKED` 开关和按池大小切换的阈值（`_INTERIOR_UNMASKED_MAX_PAGES=8192`）：
小池用 unmasked 256（单描述符 DMA 更快），大池用 masked 192（少搬字节）。

复测（910B4、bf16、rows=512、2712 页、`do_bench_npu` + `msprof op`）：

| 变体 | score device | 读取字节 | MTE2 | GM→L1 | 等效带宽 |
| --- | --- | --- | --- | --- | --- |
| unmasked 256（默认，小池） | **1100.6 us** | 2245 MB | 33.5% | 17.8% | 2139 GB/s |
| masked 192（只搬页内） | 1297.2 us | **1720 MB（−23%）** | 33.9% | 26.4% | 1391 GB/s |

结论：**字节少 23%，时间反而多 18%**——masked 2D 搬运的等效带宽从 2.1TB/s 掉到
1.4TB/s，“少搬”不等于“更快”。

大池（16384 页，页面不再被缓存复用）验证自适应切换：

| 变体 | score device |
| --- | --- |
| 默认（>8192 页 → masked 192） | **1748 us** |
| 强制 unmasked 256 | 1808 us |

masked 快 3.4%，与代码注释里的 crossover（8192 页持平、16384 页 −4%）一致。

**还能省的只剩“最后一页的 visible 尾巴”**（`visible % 192` 列）：长行平均浪费半页、
约 0.8%，不值得为它引入 per-row 动态 shape。

**覆盖缺口**：decode benchmark 只有 2712 / 512 两个池，8192 页以上的 masked 路径没有
case；建议加一个 16384 页的 shape 把这条切换纳入回归。

## AB. 代码巡检与两处修正（2026-12-08）

巡检当前树（decode 1619 行 / prefill 1050 行 / topk 1178 行）后发现并修掉：

1. **`interior_unmasked` 的池门控过时**（真优化）。BLOCK_N 改成页宽 192 后
   `PAGE_SPAN == 1`，无 mask 载入不再多读字节，但 host 仍按 `pages <= 8192` 才启用它。
   重测（rows=512，四个池子）：int8 无 mask **−5.0~−7.1%**（2712/8192/16384/32768 全部），
   bf16 中性（+0.2~0.5%）。改成"int8 在 tile 正好一页时无条件启用"；
   验证：pool=16384 的 int8 在 cap=8192/0/∞ 下时长一致（1452 µs），门控不再挡路。
2. **grouped 路径的编译回退有两个问题**：
   (a) 回退时 `GSPLIT=1` 但 grid 仍带 `gsplit` 条 lane → 多出来的 lane 因为
   `g % 1 == program_id(1)` 恒假而空转（静默浪费一半 CTA）；现在回退显式 lanes=1；
   (b) 回退分支把 40 行 launch 整段复制了一遍，改参数容易漂移；抽成内部
   `_launch(ws, manual_sync, lanes, ws_slots)` 后只重建三元组。
3. 顺带清理：
   - `_GROUPED_UNROLL` 之前是死常量（grouped 实际用 `_SCORE_UNROLL`），现在真正生效；
   - 删除未使用的 `SEGSORT_MAX_VOCAB` 导入，合并同模块的两条 import；
   - decode 的 `_score_pad_heads` 对齐 prefill 的 wide/narrow 写法，删掉
     `_SCORE_FALLBACK_M`（旧写法对 heads>16 会错误压回 16，prefill 已被测试抓过）；
   - 修正 4 处过时注释：kernel docstring 里"bf16 加四条页 lane（grid[1]=4）"、
     `_SCORE_PAGE_LANES` 说"两种 dtype 都是 2"（int8 在 rows>=256 会降到 1）、
     `_SCORE_UNROLL` 的"unroll 8 在 512 回退"（只对 bf16/默认 num_stages 成立）。

## AC. 文档重写（2026-12-08）

旧手册（`docs/qsa_optimization_handbook/`，15 篇）被认为"看不懂、要点散、缺数学"。
重写为 `docs/qsa_guide/`（11 篇、约 2000 行），按"从零讲起"组织：

- `00` 硬件与成本模型（三条账：乘加/字节/每页固定开销），术语与路由；
- `01` 数学定义 + 规模账 + 朴素实现 + 优化路线图；
- `02`~`06` 每个优化一篇：**优化前源码 → 数学推导 → 优化后源码（就地注释）→ 数据 → 边界**；
- `07` 没落地的主意（完全融合、TensorView、手写流水、sub_vec_id、fixpipe 反量化、
  radix、两页 tile、融合 merge），每条都讲"希望/做了什么/结果/为什么"；
- `08` 与 CANN AscendC 对照（源码位置、常量、k 扫平的推导、M=4 澄清、可搬/不可搬）；
- `09` 工具链缺陷（每条带最小复现）+ 测量口径的坑；
- `10` 附录：全部公式、术语表、代码地图、复现命令、当前状态。

写作约定：所有"快 x%"来自同进程交替 A/B；源码片段保留真实变量名并加中文就地注释；
每章末尾的"教训"是可泛化的部分。旧目录已删除（`git rm`），历史过程性
文档（reports.txt / optimization_log / qsa_decode_vs_cann_* 等）保留。
