# QSA 文档路线图（ROADMAP）

> 这套文档回答三个问题：**QSA 选择算子在算什么**、**两个实现（decode / prefill）为什么长这样**、
> **每一刀优化改了什么、赚在哪、边界在哪**。本页是入口：先看地图，再按角色选路线。
>
> 位置：`docs/qsa_guide/`；代码分支见文末"状态"。文档、优化记录、代码导读三者互相引用，
> 形状/内存的内容会**刻意重复**出现在需要的地方。

---

## 1. 一页纸地图

```
docs/qsa_guide/
├── ROADMAP.md                ← 本页
├── 00 … 10                   ← 概念篇：从硬件成本模型到工具链
├── optimizations/            ← 施工记录：每个性能提交一篇（decode 7 + prefill 6）
│   ├── README.md             ← 提交 ↔ 文档 ↔ 分支 对照表
│   ├── decode/01 … 07
│   └── prefill/01 … 06
├── walkthrough/              ← 代码导读：顺着一次调用通读
│   ├── shapes_and_layouts.md ← 坐标/步长/分块/等价性（共同底座）
│   ├── decode.md
│   └── prefill.md
├── skill/                    ← 可复用的技能包（与 ~/.config/opencode 下的同名 skill 一致）
│   └── ascend-qsa-block-selection/{SKILL.md, references/*}
├── talk/                     ← 45 分钟分享：PPT 生成说明 + 口播稿（逐页对应）
└── assets/                   ← 复现脚本（PATCH_V4 runner、dot+TLE 复现、fixpipe 探测）
```

规模：**约 7,600 行 / 42 个文件**（39 篇 Markdown + 3 个复现脚本）。

| 层 | 文件数 | 行数 | 读它是为了 |
| --- | ---: | ---: | --- |
| 概念篇 `00`–`10` | 11 | 2,098 | 建立硬件、成本、形状、流水、选择算法的模型 |
| 优化记录 `optimizations/` | 14 | 约 2,050 | 看每一刀改动前后的代码、实测、边界 |
| 代码导读 `walkthrough/` | 3 | 1,480 | 跟着一次调用把两个算子从头读到尾 |
| 技能包 `skill/` | 8 | 1,021 | 下次做同类算子时直接复用的 playbook 与坑表 |
| 分享 `talk/` | 2 | 约 300 | 45 分钟分享：交给 agent 生成 PPT + 配套口播稿 |

---

## 2. 概念篇（00–10）各章在讲什么

| 章 | 一句话 | 读完能回答 |
| --- | --- | --- |
| `00` 导读与硬件模型 | cube/vector/UB/fixpipe 怎么算账，当前路由与成绩 | 这台机器的时间花在哪 |
| `01` 算子在算什么 | 公式、规模账、朴素实现 | 一次 decode/prefill 要做多少 MAC、搬多少字节 |
| `02` 形状上的两笔浪费 | N 补到 256、M 补到 16 | 为什么 192 和 M=4 能直接变快 |
| `03` K 的搬运 | mask/无 mask、block_ptr、页 lane、unroll/stages | 一页 K 怎么进来、一行怎么分给多个核 |
| `04` 把选择藏进打分 | grouped：存乘积、组内排序、手工同步、归并 | top-k 怎么从 critical path 上消失 |
| `05` 选择算法本身 | segmerge、候选格式、路由与精度边界 | 为什么是排序、8 段为什么不能用 |
| `06` prefill 为什么快 | 16 行打包、owners、chunk、尾部 | 一页 K 怎么服务 16 行 |
| `07` 没落地的主意 | 全融合、TensorView、手写流水、fixpipe 反量化… | 哪些路别再走 |
| `08` 和 CANN 比差在哪 | AscendC 源码对照、定宽、M=4 澄清 | 差距是结构还是实现 |
| `09` 工具链的坑 | dot+TLE、PATCH_V4、8 段、UB… | 编译/运行报错怎么定位 |
| `10` 附录 | 公式、术语、代码地图、复现命令、形状速查 | 查数、查符号、查命令 |

---

## 3. 三条阅读路线

### A. 入门（第一次接触 QSA，约 2 小时）

```
00 → 01 → 02 → walkthrough/shapes_and_layouts → walkthrough/decode → 04 → 06
```

先建立"成本模型 + 坐标/步长"，再跟一遍 decode 的调用链，最后看 grouped 与 prefill 打包。

### B. 接手改代码（要动 kernel，约半天）

```
03 → 05 → 09 → walkthrough/decode + prefill → optimizations/README（按提交看） → 10.4 复现
```

重点：K 的搬运与流水参数、选择算法的精度边界、工具链限制、每个提交改了什么。

### C. 查数与汇报（答辩 / review / 复现）

```
optimizations/*（每篇的"实测"与"边界"） → 10.1 公式 → 10.4 命令 → walkthrough 的数字推导
```

每个数字都标了口径（同进程交替 A/B、形状、kernel/operator 模式）。

---

## 4. 主题 × 文档 × 代码 对照

| 主题 | 概念 | 优化记录 | 代码位置 |
| --- | --- | --- | --- |
| N 用页宽 192 | `02`、`03` | `decode/06`、`prefill/05` | `BLOCK_N` / `block_n` |
| M 收到真实 head | `02` | `decode/02`、`prefill/03` | `_score_pad_heads` |
| 无 mask 的页内 K | `03` | `decode/01`、`decode/06` | `interior_unmasked` / `INTERIOR_UNMASKED` |
| epilogue（relu/缩放） | `03` | `decode/01`、`prefill/02` | `libdevice.relu`、int8 路径 |
| 页 lane / 并行形状 | `03` | `decode/01`、`decode/02`、`decode/03` | `grid1` / `_SCORE_PAGE_LANES` |
| grouped 融合 | `04` | `decode/04`、`decode/05` | `_qsa_grouped_*` |
| 选择算法与路由 | `05` | `decode/03`、`prefill/04` | `_select_topk` / `_run_segsort_route` |
| 16 行打包 | `06` | `prefill/01` | `_paged_score_group_910b` |
| chunk 与 workspace | `06` | `prefill/01`、`prefill/02` | `chunk_rows`、`_get_*_workspace` |
| 形状 / 步长 / 等价性 | `02`、`10.6` | 每篇的就地复习框 | `shapes_and_layouts.md` |
| 工具链与复现 | `09`、`09.10`、`10.4` | `decode/07`、`skill/.../tooling.md` | `assets/run_with_bytecode_patch.py` |

---

## 5. 优化记录怎么读

`optimizations/` 与提交一一对应（`optimizations/README.md` 有完整表）：

- **decode**：`01` 无 mask/页 lane/epilogue → `02` M 与流水 → `03` int8 与宽 batch segsort →
  `04` grouped → `05` 组 lane 与 8 组修复 → `06` 192 tile/重调/大 pool →
  `07` grouped 页循环 unroll 4 → 2。
- **prefill**：`01` chunk/打包/block_ptr → `02` workspace 与跳过 → `03` M 收窄 →
  `04` 直连 segsort → `05` 192 tile → `06` 复用 decode。

每篇结构固定：结论 → 概念 → 改动前/后代码 → 为什么快 → 实测 → 边界 → 验证。
数字只引用**同进程交替 A/B**；跨进程只用于趋势。

---

## 6. 状态（写这套文档时）

| 项 | 值 |
| --- | --- |
| 工作分支 | `qsa_pad_plus_topk`（代码 + 共享 top-k + 本文档） |
| PR 分支 | `pr/qsa-decode`（含与上游一致的 `persistent_topk` 修复）、`pr/qsa-prefill`（不含），均以 `248d413` 为根，纯代码 |
| 运行环境 | torch 2.10.0+cpu / torch_npu 2.10.0.post7 / flagtree 0.7.2a1+ascend3.5 / **flag_gems 5.5.0rc1+ga39730e2b**（源码可编辑安装）/ CANN 9.2.1 |
| decode 正确性 | 三个 Ascend 测试文件合计 **202 passed / 153 skipped**（decode 单文件 148/13；flag_gems 5.5 上复跑仍 148/13，合入树 153/13） |
| prefill 正确性 | **49 passed / 140 skipped**（flag_gems 5.5 上复跑） |
| decode 性能（14 形状，`248d413` 为根） | bf16 **1.002–1.024** / int8 **0.965–0.975**，28 case 合计均值 0.98–1.00（flag_gems 5.5，同进程交替 A/B、3 轮；旧 unroll=4 时 bf16 0.988） |
| decode 性能（合入 PR #1027 新 base） | flag_gems 5.5：bf16 **1.017** / int8 **0.964**（28 case 0.991、中位 0.915）；flag_gems 5.0.2（泄漏环境变量）：bf16 0.964 / int8 **0.904** |
| prefill 性能（18 case） | 工作分支 bf16 **1.377** / int8 **1.457**；独立分支 1.305 / 1.449 |
| 已知差异 | prefill 分支不含 decode 模块，dql=1 宽 bf16 走回退（0.83–0.89）；新 base 上的 int8 融合选择被 bishengir 挡住（`07 §7.11`），int8 仍是 page+segsort；环境需 `flag_gems ≥ 5.5.0.dev1`（见 `09.10`） |

最近一次完整跑分的分布（对 CANN，kernel 模式；decode int8 因单点抖动补跑一次）。
合入 PR #1027 新 base 的那份补丁另行跑过两组（同进程交替 A/B、3 轮）。换用
`flag_gems 5.5.0rc1`（`f383bce35c` 之后）时：bf16 均值 **1.017** / 中位 0.966，
int8 均值 **0.964** / 中位 0.832，28 case 合计 **0.991**、中位 0.915；同一棵树配
`flag_gems 5.0.2` 是 0.964 / 0.904。32 行这类小形状轮间抖动可达 ±8%，看均值/中位：

| 组 | n | 均值 | 最小 | 最大 | 中位 |
| --- | ---: | ---: | ---: | ---: | ---: |
| decode bf16 | 14 | 1.005 | 0.845 | 1.523 | 0.940 |
| decode int8 | 14 | 0.993 | 0.762 | 1.873 | 0.844 |
| decode 合计 | 28 | 0.999 | 0.762 | 1.873 | 0.920 |
| prefill bf16 | 18 | 1.356 | 0.996 | 2.285 | 1.202 |
| prefill int8 | 18 | 1.456 | 0.738 | 3.145 | 1.107 |
| prefill 合计 | 36 | 1.406 | 0.738 | 3.145 | 1.160 |
| 总体 | 64 | 1.228 | 0.738 | 3.145 | 1.036 |

测试与 benchmark 的口径见 `walkthrough` 各篇末尾与 `optimizations/*` 的实测段。

---

## 7. 维护规则

1. **文档只活在 `qsa_pad_plus_topk`**；PR 分支保持纯代码，避免 review 噪音。
2. 代码改动后，至少同步三处：对应 `optimizations/*` 的"改动后"代码与数字、
   `walkthrough` 里的形状/地址、`10.6` 速查表。
3. 新增优化 = 新提交 + 新文档一篇（按现有结构），并在 `optimizations/README.md` 与
   本页的对照表登记。
4. 形状/内存的内容**允许重复**：读者在不同上下文里再看到一次，比回头翻长文有效。
5. 数字必须带口径（同进程 A/B、形状、kernel/operator）；没有口径的数字不写。

---

## 8. 离线包与恢复

`QSA-docs-<date>.zip` 内含整个 `docs/qsa_guide/`（含 skill 与 assets）。
解压后放回 `docs/qsa_guide/` 即可。

如果删除工作区里的文档：它们都在 git 里（提交见 `git log -- docs/qsa_guide`），
恢复命令：

```bash
git checkout <commit> -- docs/qsa_guide
```

注意：`docs/qsa_guide/assets/run_with_bytecode_patch.py` 被测试/benchmark 的复现命令引用，
删掉整棵文档树会让 `PATCH_V4` 复现失效；想精简就保留 `assets/`。

---

## 9. 常见问题 → 去哪看

| 我想知道… | 看 |
| --- | --- |
| `visible` 是页还是列？ | `00` §坐标速查、`walkthrough/shapes_and_layouts` §1 |
| 为什么 N=192 可以、以前说必须 pow2？ | `07` §7.4、`09`、`optimizations/decode/06` |
| grouped 为什么结果不变？ | `04`、`shapes_and_layouts` §7.8 |
| 8 段为什么不能用？ | `05`、`09` §9.3 |
| 16 行打包为什么不会串请求？ | `06`、`walkthrough/prefill` §8 |
| 某个提交改了什么？ | `optimizations/README.md` 的对照表 |
| 报错 `Unknown PIPE!` / vector core 异常 | `09`、`skill/.../tooling.md`、`pitfalls.md` |
| 换 base 之后同一份代码变慢 | `09.10`（上游 `f383bce35c`，`flag_gems ≥ 5.5.0.dev1`） |
| int8 为什么不做融合选择 | `07 §7.11`、`08 §8.5` |
| 怎么复现一次 A/B？ | `10.4`、`walkthrough` 各篇末尾 |
| 下次做同类算子怎么开始？ | `skill/ascend-qsa-block-selection/SKILL.md` |
| 要做一次 45 分钟分享 | `talk/ppt_brief.md` + `talk/script.md` |
