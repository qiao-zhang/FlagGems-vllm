# Decode 优化 4：grouped —— 把 top-k 藏进打分

> 对应提交：`pr/qsa-decode` 的 `dcf4f33`（上一步 `a02d439`）。
> 这是 decode 分支里最大的一次结构改动：新增一个 kernel、一套手工同步、两个归并 kernel。

**一句话结论**：原来的流水线是"每页 score → 写 logits → 另起一个 stage 做 top-k"。
top-k 只能等所有页都算完才能开始，**它永远在 critical path 上**。grouped 把 10 页打成一个
group：cube 把整组的乘积写进 GM workspace，vector 在**下一组 dot 还在跑的时候**就把这一组的
head 求和 + 排序做完。top-k 于是从"独立的一段延迟"变成"藏在打分后面"。

---

> **形状与内存（就地复习）**：一页的乘积是 `[4, 192]`，**不是**分数；一组 10 页拼成
> `[4, 2048]` 写进 workspace，槽地址 `((row*slots + g)*4 + head)*2048 + off`；
> 组内求和得到 `[2048]`（无效列 −inf），`sort_1d_pack` 输出 `2×512` 个候选，写到
> `(row*slots + g)*1024`。9 组时 `slots = 11`。归并的正确性靠"全局 top-512 必在各组
> top-512 内"（反证），见 `walkthrough/shapes_and_layouts.md` §7.8。

## 1. 原来的流水线长什么样

```
per-page kernel（cube）:  读K → dot → relu → 按 head 求和 → 写一页 score
per-page kernel（vector）: 每个 work item 一次 cube↔vector 握手
...
top-k stage:              logits 全部就绪 → segsort/merge → block_indices
```

两处浪费：

1. **每页一次握手**：cube 算完一页就要把结果交给 vector 做 relu/求和/写回，192 列的活
   配一次同步，固定开销占比很高；
2. **top-k 串行在后**：一个 512 行 × 16896 列的 batch，score 约 1.5 ms，top-k 还有几百 us，
   两者没有重叠。

---

## 2. 改成：一个 group 一次握手，排序与下一组 dot 重叠

```
group g（10 页 = 2048 列）:
  cube:   10 个 dot → relu → 把 [PAD_HEADS, 2048] 乘积写进 GM 的 (row, g) 槽
  vector: 读本组乘积 → 按 head 求和 → mask → 一次硬件排序（2048 → topk 候选）
           ← 这一步与 group g+1 的 dot 并行
merge:    9 个 group 的候选 → 两级归并（pair 0-3/4-7，再 3 路 final）→ 512 个 index
```

kernel 自己的 docstring 写得很清楚：

```python
def _qsa_grouped_score_select_kernel(...):
    """Score + grouped select in one kernel (bf16).

    Mirrors ``_qsa_mqa_paged_score_page_kernel``'s page body, but instead of
    reducing the heads and storing one score vector per page, the cube
    stores the relu'd ``[PAD_HEADS, BLOCK_N]`` products into the row's GM
    workspace at the page's offset inside its group.  Once a group's pages
    are in, the vector sums the heads, masks the lanes past ``visible`` and
    runs one hardware sort for the group, emitting TOPK packed proposals.
    The per-page cube/vector handshake therefore becomes per-group.
    """
```

### 为什么 group 是 10 页 / 2048 列

- 排序原语的宽度是 2 的幂，`GP * PAGE_SIZE <= SEG = 2048`；
- 16896 列 / 2048 = 9 组，正好落在"8–9 组"这个区间：归并是两级，且共享归并
  kernel 只精确到 7 路——8、9 组必须走 QSA 自己的 pair/final 归并；
- 组太小 → 握手次数回升；组太大 → 超出排序宽度、UB 装不下。

```python
_GROUPED_SEG = 2048
_GROUPED_MIN_GROUPS = 8
_GROUPED_MAX_GROUPS = 9
_GROUPED_TOPK = 512
...
gp = max(1, _GROUPED_SEG // page_size)     # 10 页
group_cols = gp * page_size                # 1920（<=2048）
groups = triton.cdiv(columns, group_cols)  # 16896 -> 9
```

### 为什么需要手工同步

编译器能自动插入的同步是**保守**的：它不知道"cube 写 group g 的同时 vector 在读 group g–1"，
于是排序依然压在 critical path 上。自动同步版本只赚到 −5%：

| bf16，整 op | 自动同步 |
| --- | --- |
| rows=512/2712 | 1588 → 1509 us（−5.0%） |
| rows=256 | 811 → 791 us（−2.5%） |

手工同步的规则只有两条：

1. **每个 (row, group) 一个 workspace 槽**：cube 永远不会覆盖 vector 还在读的槽；
2. **每组一个 "products ready" 事件**：cube `sync_block_set(1+g)`，vector `sync_block_wait(1+g)`。

```python
if MANUAL_SYNC:
    al.sync_block_set(1 + g)     # cube: 本组乘积写完
...
    al.sync_block_wait(1 + g)    # vector: 等本组乘积
```

事件 id 必须是**编译期常量**（`1 + g`，`g` 来自 `tl.static_range`）。如果 `g` 是运行时值，
事件 id 变成动态的，握手失效（capture 掉到 0.674）。

### 代价：一个 scoped 的编译补丁

`sort_1d_pack + sync_block + tl.dot` 三者同 kernel 时，CANN 9.2.1 的 `bishengir-opt`
解析不了编译器产出的 v6 字节码（见 `09` 章）。QSA 的做法是**只在这一个 kernel 编译期间**
把 `linalg_to_bc_by_triton_mlir_opt` 换成 `--emit-bytecode-version=4`，失败就退回自动同步版本。
环境变量 `FLAGGEMS_ASCEND_QSA_GROUPED_SYNC=0` 只关手工同步（rows≥256 仍走自动同步版）。

### 实测

| bf16，整 op，16896 列 | 自动同步 | 手工同步 |
| --- | --- | --- |
| rows=512（2712 页） | 1607 us | **1317 us（−18.0%）** |
| rows=512（512 页） | 1523 us | **1179 us（−22.6%）** |
| rows=320 | 1010 us | **879 us（−13.0%）** |
| rows=256（512 页） | 800 us | **623 us（−22.1%）** |
| rows=128（512 页） | 416 us | **346 us（−16.7%）** |
| rows=56 | 220 us | **208 us（−5.6%）** |

32/8/1 行回退，所以初始阈值是 56 行（`05` 篇把它降到 8）。kernel 模式 bf16 均值 0.716 → **0.777**。
top-k 单独看：512 行时"score+segsort 3229 us"变成"grouped 2361 + merge 110 = 2514 us"（−22%），
capture 0.99999。

### 归并也合成了一个 kernel

两级归并（pair + final）原本是两个 launch，还多一次 `got` 往返；`_qsa_grouped_merge_kernel`
把两级写进一个 kernel，选择结果逐位相同，整 op **−0.4%（512 行）… −4.0%（64 行）**。

---

## 3. 边界与坑

- **只支持 bf16、`block_topk == 512`、连续 cache、`tiles_per_page == 1`**。int8 不走
  （int8 的 epilogue 便宜，grouped 的收益不足以覆盖额外的 GM 往返）。
- **group 数必须落在 8–9**：共享归并只精确到 7 路；一个 kernel 里做三级归并在 910B 上会
  fault（`07` 章记录过这次失败的尝试）。
- **workspace 不小**：512 行时 `rows * groups * pad_heads * seg` 的 fp32 ≈ **144 MiB**（bf16 模式 72 MiB）；
  多 buffer 方案没有采用，槽位按 (row, group) 分配。
- **精度契约**：workspace 默认 fp32，并有一个端到端构造反例测试（manual/auto 两种同步形式：
  近并列输入下 fp32 保持顺序，bf16 会翻转）；bf16 模式（`FLAGGEMS_QSA_GROUPED_WS=bf16`）
  会在 head 求和前多一次舍入，近并列时可能翻转，属于显式近似。
- **别把 4 条 lane 的旧结论套过来**：grouped 的 group lane（`GSPLIT`）是另一套参数，见 `05` 篇。
- **回退路径要留着**：`_GROUPED_ENABLED`、`FLAGGEMS_ASCEND_QSA_GROUPED_SYNC=0`、
  编译失败自动降级——三条路都要能跑。

---

## 4. 自己验证

```bash
# grouped 路径必须被真的走到（不是悄悄回退）
pytest -q tests/test_qsa_select_paged_decode.py -k "grouped"
# 与参考实现比 set/bit 相等，而不是只看数值接近
pytest -q tests/test_qsa_select_paged_decode.py -k "accuracy"
```

源码位置（`pr/qsa-decode`）：

- `_qsa_grouped_score_select_kernel`、`_qsa_grouped_merge_kernel`（及 pair/final 两个备选）
- `_grouped_geometry`、`_get_grouped_ws/props/got`、`_run_grouped_score_select`
- `_linalg_to_bc_v4`、`_grouped_manual_sync`
