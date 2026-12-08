# Decode 优化 5：小 batch 的组 lane、8 组归并的 bug、阈值下探到 8 行

> 对应提交：`pr/qsa-decode` 的 `645f05f`（上一步 `dcf4f33`）。
> 主题：grouped 路径从"只有大 batch 能用"变成"8 行起就能用"，同时修掉一个只在 8 组时
> 才暴露的归并 bug。

**一句话结论**：grouped 的收益本来被两件事挡住——（1）一条 row 的所有 group 串在一个 CTA 里，
小 batch 根本铺不满机器；（2）8 组时归并把第 8 组算了两遍，结果错到 capture 0.674。
把组拆成 2 条 lane 并把 bug 修掉之后，grouped 的起点从 56 行降到 8 行。

---

## 1. 8 组归并的 bug：第 8 组被"合并了两次"

两级归并的第一级是 4 路一对：

```
pair A:  groups 0,1,2,3
pair B:  groups 4,5,6,7
final :  pairA 的 4 路 + pairB 的 4 路（"第三路"是 pairB 的尾巴）
```

9 组时会多出一个"剩余组"。代码里 `got_b` 表示 pairB 已经产出、`N_REST` 表示剩余路数。
8 组时 `got_b` **已经包含第 8 组**，但调用方又把它当作 `N_REST` 的第三路传了一次：

```python
# 改前：8 组时 got_b 已含第 8 组，再把它的长度当第三路 = 重复合并
_merge_final(..., got_b, N_REST)
# 改后：N_REST == 1 时直接用 got_a/got_b，不再走第三路
if N_REST == 1:
    ...
```

这个 bug 在阈值 56 行时是"潜伏"的：生产里 16896 列是 9 组，8 组只出现在特定宽度上，
而 grouped 又只在 ≥56 行才开。阈值一降到 8，`capture` 立刻掉到 0.674——**测试里那条
page-192 / 80 页的用例正是为了钉住它**。

---

> **形状与内存（就地复习）**：组 lane 安全的前提是"每 (row, group) 一个槽"：
> `((row*11 + g)*4 + head)*2048 + off`，两个 CTA 写不同的 `g`，不会互相覆盖。
> 9 组候选在 props 的 0..8 槽，归并写 9/10 槽；8 组时第 8 组已经在 `got_b` 里，
> 再当第三路就会重复合并。`g` 必须静态（同步事件 id = 1+g），否则形状没变、语义先坏。

## 2. 组 lane：一条 row 的 9 个 group 拆给 2 个 CTA

### 改之前

一个 CTA 负责一条 row 的全部 group（`for g in 0..GROUPS`），小 batch 时机器大量空闲：
8 行只有 8 个 CTA，而 910B 有 20 个 cube 核。

### 改之后

```python
_GROUPED_GSPLIT = 2
...
gsplit = _grouped_gsplit(rows, cores) if manual else 1
# kernel 里：
if g % GSPLIT == tl.program_id(1):     # CTA0: 0/2/4/6/8, CTA1: 1/3/5/7
    ...本组的 pages...
```

两个前提让它安全：

1. **workspace 槽是按 (row, group) 分的**（`04` 篇），两个 CTA 写不同的组，不可能覆盖；
2. **group 循环必须保持静态**（`tl.static_range`）：同步事件 id 是 `1 + g`，如果 `g` 变成
   运行时值，id 也变成动态的，手工握手失效（capture 同样掉到 0.674）。

```python
# 改前：动态起点，g 不再是编译期常量
for g in tl.range(start, GROUPS):
# 改后：静态循环，只由 GSPLIT 决定哪些 CTA 执行
if g % GSPLIT == tl.program_id(1):
    ...
```

另外，归并的 CTA 数按行数分档：48–127 行用 32 个（20 核上跑两波），更少/更多各有取值。

### 阈值：56 → 8

```python
_GROUPED_SYNC_MIN_ROWS = 8    # 原来是 56
```

1–7 行仍走旧的 per-page 路径（grouped 的固定开销盖过收益）。

### 实测（同进程 A/B，整 op）

| rows | 8 | 32 | 53 | 64 | 128 | 320 | 512 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 收益 | **−6.7%** | **−15.4%** | **−17.7%** | **−13.1%** | −5.2% | −4.2% | −0.5% |

小 pool 也一致：32 行 −10.0%、128 行 −6.9%。benchmark 的 bf16 均值 0.841 → **0.894**
（rows 32/53/56/64 分别是 0.729/0.793/0.830/0.790）。int8 不用 grouped，维持在 0.96 左右。

---

## 3. 边界与坑

- **组 lane 只能配手工同步**：自动同步版本一条 row 复用一个槽，拆 lane 会竞态，
  所以 `gsplit = 1` when `not manual`。
- **`GSPLIT` 不是越大越好**：9 组拆 2 条已经是 4/5 对 4/5；拆更多会让每个 CTA 只有 2–3 组，
  同步开销回来。
- **8 组 bug 的教训**：这类"只有某个组数才错"的 bug，数值测试很难抓（capture 0.674 是因为
  测试真的比了 set）；一定要有**覆盖所有组数**的回归用例。
- **阈值和 lane 都是形状相关参数**：换了 `page_size`（比如 128）组数会变，必须重扫。

---

## 4. 自己验证

```bash
pytest -q tests/test_qsa_select_paged_decode.py -k "grouped or page192"
```

源码位置（`pr/qsa-decode`）：

- `_GROUPED_SYNC_MIN_ROWS`、`_GROUPED_GSPLIT`、`_grouped_gsplit`
- `_qsa_grouped_score_select_kernel` 里的 `g % GSPLIT == tl.program_id(1)`
- `_qsa_grouped_merge_kernel` 里的 `N_REST == 1` 分支
