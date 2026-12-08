# QSA 优化点详解（decode / prefill 分册）

`docs/qsa_guide/00`–`10` 讲的是**这套算子为什么长这样**：硬件怎么算账、形状上有哪些浪费、
两条流水线（page 流水、grouped 融合）怎么排。这一套 `optimizations/` 是它的**施工记录**：
把两个 PR 分支里的每一个性能提交拆开，配上改动前后的真实代码、当时的 A/B 数据和边界条件，
目标是让第一次接手的人能回答三个问题：

1. 这段代码改之前是什么样？为什么慢？
2. 改之后为什么快？快的那个"账"怎么算？
3. 有哪些前提和坑？换个形状/换块卡还成立吗？

> 阅读建议：先读 `00`–`06` 建立模型，再按需翻对应优化点。每篇都能独立看，但会大量引用
> `02`/`03`/`04`/`06` 章的结论。

---

## 1. 两条分支、每个优化点对应哪次提交

两个分支都从 `248d413` 出发，互不依赖（prefill 分支对 decode 模块的依赖用 `try/except`
做了保护，见 `prefill/06`）。

### decode 分支 `pr/qsa-decode`

| # | 文档 | 分支提交 | 主题 |
| --- | --- | --- | --- |
| 0 | — | `c69d588` | 基线实现（未优化，PR 的第一个提交） |
| 1 | [decode/01](decode/01_k_load_and_page_lanes.md) | `0f4c9b4` | 页内 K 去 mask、宽 batch 分页 lane、便宜 epilogue |
| 2 | [decode/02](decode/02_dot_m_and_pipeline.md) | `5edcaa2` | dot 的 M 收到真实 head 数、页循环重调、lane=2 |
| 3 | [decode/03](decode/03_int8_lanes_segsort.md) | `a02d439` | int8 也走无 mask 载入、int8 单 lane、宽 batch 直连 segsort |
| 4 | [decode/04](decode/04_grouped_score_select.md) | `dcf4f33` | grouped：把 top-k 藏进打分（手工同步 + 融合归并） |
| 5 | [decode/05](decode/05_small_batch_group_lanes.md) | `645f05f` | 小 batch 的组 lane、8 组归并 bug、阈值下探到 8 行 |
| 6 | [decode/06](decode/06_page192_and_int8_unmasked.md) | `3dc6ff8` | 页宽 192 做 tile、int8 重调、大 pool 的 int8 无 mask |
| 7 | [decode/07](decode/07_all_blocks_parallel.md) | `e62e907` + `b54eb00` | 把 `TRITON_ALL_BLOCKS_PARALLEL` 从编译窗口里摘掉（新 base 的 13% 回归），并重扫 grouped unroll |

### prefill 分支 `pr/qsa-prefill`

| # | 文档 | 分支提交 | 主题 |
| --- | --- | --- | --- |
| 0 | — | `8de511a` | 基线实现（未优化） |
| 1 | [prefill/01](prefill/01_chunk_packing_blockptr.md) | `f023082` | chunk 预算、16 行打包、block_ptr、unroll/两波 |
| 2 | [prefill/02](prefill/02_topk_workspace_and_skips.md) | `c15ece8` | top-k workspace/行基址修复、跳过 owners 与全选行 |
| 3 | [prefill/03](prefill/03_dot_m_narrow.md) | `224eef0` | prefill dot 的 M 收到真实 head 数 |
| 4 | [prefill/04](prefill/04_segsort_route.md) | `13ff7b6` | 宽 chunk 直连共享 segsort（3 次发射） |
| 5 | [prefill/05](prefill/05_page192.md) | `8d35533` | 页宽 192 做 tile |
| 6 | [prefill/06](prefill/06_reuse_decode_grouped.md) | `053b318` | dql=1 宽 bf16 复用 decode 的 grouped 路径 |

`#0` 是"优化前"的对照基线：想看某个优化到底加了什么，直接
`git diff <上一个提交> <当前提交>` 即可，文档里引用的就是这些 hunk。

---

## 2. 先通读代码，再看单点

如果不熟悉这两个算子，建议先读 `docs/qsa_guide/walkthrough/shapes_and_layouts.md`
（坐标/步长/分块/等价性），再读 `walkthrough/decode.md` 或
`walkthrough/prefill.md`：那两篇顺着一次调用把 host 决策、kernel、top-k
走完，并给出字节/MAC/workspace 的完整推导。本篇的每一节都可以当作那两篇某一处的
"展开细节"。

---

> **坐标速记（每篇都会就地重复）**
>
> `columns = pages × page_size`（16896 = 88×192）；列 `c → page = c // 192, token = c % 192`；
> `physical = page_table[request, page]`；`visible` 与 `block_indices` 的单位都是**列**。
> dot 是 `[M, 128] × [128, N]`：decode 的 M 是 head，prefill 打包的 M 是 16 行 q。
> 完整推导见 `walkthrough/shapes_and_layouts.md`。

## 3. 每篇的结构

- **一句话结论**：这个改动赚的是什么（延迟、字节、发射次数、critical path）。
- **先补概念**：把用到的术语（页、work item、lane、M/N/K、UB、fixpipe）讲清楚再进代码。
- **改动前 / 改动后**：真实代码，尽量保留原注释；`...` 表示省略。
- **为什么快**：能把收益算成字节数、MAC 数、发射次数或流水图的地方都给账。
- **实测**：只引用**同进程交替 A/B** 的数字，并标明形状；跨进程数字只用于趋势。
- **边界与坑**：什么形状不成立、换 SKU 要注意什么、当时的错误结论是怎么来的。
- **自己验证**：对应的测试名与 benchmark 命令。

---

## 4. 怎么跑

```bash
cd /workspace/FlagGems-vllm

# 正确性（PATCH_V4 包装器负责给 sync_block 打字节码补丁）
PATCH_V4=1 ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=src \
  python docs/qsa_guide/assets/run_with_bytecode_patch.py /tmp/opencode/run_pytest_patch.py \
  -q tests/test_qsa_select_paged_decode.py
PATCH_V4=1 ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=src \
  python docs/qsa_guide/assets/run_with_bytecode_patch.py /tmp/opencode/run_pytest_patch.py \
  -q tests/test_qsa_select_paged_prefill.py

# 对 CANN lightning indexer 的端到端 A/B（kernel 模式）
# 本机脚本在 /tmp/opencode/bench_decode_vs_cann_*.py、bench_prefill_vs_cann.py；
# 仓库内的等价入口是 benchmark/test_qsa_select_paged_decode.py /
# benchmark/test_qsa_select_paged_prefill.py，以及 benchmark/qsa_cann_ascend_baseline.py。
ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=src PATCH_V4=1 \
  python docs/qsa_guide/assets/run_with_bytecode_patch.py /tmp/opencode/bench_prefill_vs_cann.py
```

口径：所有"−x%"都是**同一进程内交替调用**两个版本的比值（`do_bench_npu` 取 3 次中位数）；
共享机器跨进程漂移有 ±5–12%，所以不要把不同时间跑的两个绝对值直接相除。

---

## 5. 两条分支与完整工作分支的关系

- `pr/qsa-decode`：可提交的代码（不含文档），并额外包含 `persistent_topk` 的修复，
  内容与上游 `fix/ascend-persistent-topk-correctness` 分支逐字节一致，便于和 topk
  自己的 PR 合入时避免冲突。
- `pr/qsa-prefill`：可提交的代码（不含文档，也不含 `persistent_topk` 改动）。
- `qsa_pad_plus_topk`：完整工作分支，包含这两套代码、共享 top-k、以及这套文档。
- 两个分支的最终代码与工作分支对应部分一致；唯一例外是 prefill 分支里给
  `_fill_visible_indices` 加的 `try/except` 兜底（让 prefill 不依赖 decode 模块）。


---

## 6. 审查修复记录（在 6 个优化提交之后）

初版分支完成后，代码审查又做了几轮收敛；这些提交不改变 score/top-k 的算法，
主要是缓存、并发、精度与测试：

| 轮次 | decode 分支 | prefill 分支 | 内容 |
| --- | --- | --- | --- |
| 缓存/精度/校验 | `6c01850` | `f6dacc0` | 64 行分桶 + 512 MiB 预算 + LRU；grouped workspace 默认 fp32；日志/注释；prefill scale 同 device 校验 |
| 并发隔离 | `a7ae6e9` | `32d8204` | scratch key 带 stream、只淘汰同 stream、预算满时返回未缓存 buffer；logits 改为 Ascend 本地、按 stream 缓存；双 stream 测试 |
| 锁与测试加固 | `8683e75` | `dcd149b` | prefill logits 缓存加锁；双 stream 测试的 fill 顺序；36 MiB 预算分支；near-tie 端到端反例；black/isort/flake8 |
| 路由断言 | `3b23180`、`aa83063` | — | grouped 双 stream 用例显式 page=192、从实际张量推导几何、并发阶段断言 grouped 调用数 |
| 注释刷新 | `7ff4eaa` | `4a48aa7` | 实现注释与最终行为对齐（fused merge、GROUPED_SYNC 语义、预算/stream、offset==0 分组限制） |

当前分支 HEAD 以 `git log -1` 为准；优化正文里的“实测”数字仍是各提交当时的同进程 A/B。
