# 已知缺陷：`persistent_topk` 在 k > 512、长行（多段）时丢 proposal / 触发设备异常

> 状态：**未修复**（先记录，避免被误认为本分支引入）。
> 影响：`persistent_topk` 的 `segmerge_persistent`（k = 1024）与
> `segmerge_persistent_half`（k = 2048）两条路由。
> 结论先行：**k ≤ 512 的三条路由全部精确；k = 1024 / 2048 只有 persistent
> segmerge 两条坏，radix 路由精确**。失败是**非确定性**的（同一输入每次跑
> 填充的数量不同），最像"排序阶段的 device 端完成标志未被下游 merge 等待"。

---

## 1. 现象

`tests/test_persistent_topk.py::test_persistent_topk_k_values` 的 4 个参数
（`k ∈ {1024, 2048}` × `(lengths_list, max_seq_len) ∈ {([262144], 1048576),
([32773, 32774], 32774)}`）全部失败，两种表现：

| 参数 | 表现 |
| --- | --- |
| `k=1024, msl=1M` | 值不匹配：`assert_close` 报 `1023/1024` 元素不一致，最大绝对差 ~1.04（对数幅度 ~3），相对差 0.22 |
| `k=1024, msl=32774` | 同上（`tests/test_persistent_topk.py:289`） |
| `k=2048, msl=1M` | 设备异常：`vector core exception`，`opName: _psegmerge_merge_final`，`The VEC instruction parameter is invalid`（`fixp_error0: 0x60000a8`） |
| `k=2048, msl=32774` | 值不匹配（`tests/test_persistent_topk.py:287/289`） |

关键细节：**不是"结果偏差"，而是"输出少项"**——`indices` 行内 `>= 0` 的元素
个数少于 `min(k, row_len)`（见 §3 的计数表），说明 merge 阶段没有产出 k 个
proposal，测试再把这些"缺项"当作值错误报出来。

---

## 2. 复现

### 2.1 pytest（最小）

```bash
cd <repo>
PYTHONPATH=src ASCEND_RT_VISIBLE_DEVICES=0 TRITON_CACHE_DIR=/tmp/tc_ptk \
  python -m pytest "tests/test_persistent_topk.py::test_persistent_topk_k_values" \
  -q -k "1024 or 2048"
```

两个 1M 参数的用例还会把设备打进 `vector core exception`，之后的用例结果不可信
（同一进程里不要再继续跑其它 NPU 用例）。

### 2.2 单例脚本（推荐，能区分"路由"与"计数"）

`assets/ptk_k_case_repro.py`（仓库内副本；开发时的路径是 `/tmp/opencode/ptk_case.py`）：
造 `[2, 262144]` 的 logits（前 32773/32774 有效，
其余 `-inf`），对指定 `k` / 路由调用 `persistent_topk`，然后核对
**（a）非负索引个数是否等于 `min(k, len)`；（b）选中值集合是否与 `torch.topk`
一致**。

```bash
# <k> <route: auto|radix|segmerge> <max_seq_len>
python ptk_case.py 1024 auto 32774
```

`route` 通过环境变量 `FLAGGEMS_ASCEND_PTK_PATH` 选择（`radix` / `segmerge` /
不设=auto），每个组合**单独进程**跑，避免一次设备异常带走整轮。

### 2.3 证明"不是本次改动引入"

改动前的分支头 `4a48aa7` 与 PR 基线 `5f057a9` 上，`persistent_topk.py` **md5 相同**
（`db71a229…`），且这两个版本都能复现（本分支在该文件只加了 radix 路由的
`Bmax` 夹取与分批行偏移，不在这些用例走的 segmerge 路径上）。用改动前的分支头复现：

```bash
git -C /workspace/FlagGems-vllm worktree add /tmp/wt_pre_base 4a48aa7
# 然后 2.1 / 2.2 的命令把 PYTHONPATH 指向 /tmp/wt_pre_base/src
```

实测：`k=1024/2048` 的 4 个参数在 `4a48aa7` 与 `5f057a9` 上**同样失败**。

---

## 3. 定位：只有 k > 512 的 persistent segmerge 路由坏

同一形状（`lengths=[32773, 32774]`, `msl=32774`），按 `k` × 路由扫描
（`ptk_case.py`，每次单独进程）：

| k | auto | radix | segmerge |
| --- | --- | --- | --- |
| 512 | ✅ 0 错行，max_diff 0 | ✅ | ✅ |
| 1024 | ❌ 行 0 只有 **962** 个索引 | ✅ 精确 | ❌ 行 0 只有 **1000** 个 |
| 2048 | ❌ 设备异常（`_psegmerge_merge_final`） | ✅ 精确 | ❌ 行 0 只有 **1893** 个 |

对 k=1024 重复跑 3 轮 × 2 条路由，**填充数量每次不同**：

```
auto      1015 / 990 / 1024(偶尔正确)
segmerge  1000 / 1005 / 1008
k=2048 segmerge: 1893
```

即同一份代码、同一份输入，结果在"缺几项"和"恰好正确"之间抖动 → 不是算术
精度问题，而是**时序/可见性**问题（下游读到了尚未写完的计数或被截断的流）。

路由判定（`persistent_topk.py`）：

```python
_SEGMERGE_SEG      = 4096        # 每段宽度
_SEGMERGE_MAX_SEGS = 4           # ≤4 段走老的 segmerge，>4 段才进 persistent 路由
_SEGMERGE_K        = 512         # 老 segmerge / segsort 的 k 上限
_PSEGMERGE_KS      = (512, 1024) # segmerge_persistent 支持的 k
_PSEGMERGE_SORT_MAX_K = 2048     # segmerge_persistent_half 的 k 上限
```

所以：

- `k ≤ 512` → 走 segsort/老 segmerge，**正确**；
- `k = 1024`（`∈ _PSEGMERGE_KS`）→ `_persistent_topk_segmerge_persistent`；
- `k = 2048`（`> _SEGMERGE_K`）→ `_persistent_topk_segmerge_persistent_half`；
- 两个失败用例的 `segs = ceil(32774/4096) = 9 > 4`（或 `ceil(262144/4096) = 64`），
  正好落在 persistent 路由区间——这与"≤4 段（msl ≤ 16384）的用例全绿"吻合。

---

## 4. 分析（假设 + 依据）

两个 persistent 路由的结构是**多级 kernel 链**：

```
sort(每段) → merge_level ×N（fan-out=4，ping-pong 缓冲）→ merge_final → 输出
```

每一级都消费上一级写出的 **proposal 缓冲**和**每路计数 `nv_*`**（int32）。
`nv_*` 由排序/归并 kernel 在 device 端写入，而 `k` 越大，单行 proposal 越多、
级数越多（`k=2048` 时 fan-out 级数 +1）。

观察到的事实：

1. **只有数量少、值对不齐**——`indices` 里 `-1` 之外的元素个数 < k，且缺的位置
   分布在不同行/不同轮次；
2. **重跑结果不同**——说明存在"读到未提交的计数/缓冲"的窗口；
3. **k=2048 还可能直接把设备打挂**——`_psegmerge_merge_final` 里
   `The VEC instruction parameter is invalid`，与"merge tile 尺寸随 k 增大"
   一致（`merge_final` 的 tile 是 `2*k` 个 float，k=2048 即 4096）；
4. 同一形状走 `radix` 路由（直方图 select）**完全正确**，说明输入/参考没问题。

因此最可能的两条根因（按嫌疑排序）：

- **(A) 级间可见性**：`sort_1d_pack` / `merge_level` 的计数是 device 端写出的
  完成标志（flag）语义，下游 kernel 没有等这个 flag（或等在了错误的层级），
  于是 `nsrc` 偶发读到旧值/部分值 → 合并提前结束 → 输出少于 k 项。
  这与"缺 1%~6% 且每次不同"完全吻合（尾部若干项丢失）。
- **(B) k 相关的 tile/UB 尺寸**：`k=2048` 时 `merge_final` 的 `2*k` 向量 op 超出
  该后端的合法 tile/UB 尺寸，触发 `VEC instruction parameter is invalid`。
  这解释了为什么 k=2048 的 auto 直接异常，而 k=1024 只是丢项。

两条并不互斥：k=1024 先暴露 (A)，k=2048 同时踩 (A)+(B)。

---

## 5. 影响面

- **只影响 `k > 512` 且行被切成 > 4 段（`max_seq_len > 16384`）的
  `persistent_topk` 调用**；
- decode / prefill 的实际部署配置是 `k = 512`（`ROWSORT_K` / `SEGSSORT`），
  走的是 segsort 路由，**不受影响**（本文档的 k=512 行三路由全绿）；
- 若将来有人用 `k=1024/2048` 的 indexer（或把 `top_k` 调大），会拿到**少项**
  的选择结果——静默错误，比崩溃更危险，建议至少在选路处加保护。

---

## 6. 建议的后续（按代价从低到高）

1. **临时护栏（1 行级别）**：`k > _SEGMERGE_K (512)` 时跳过两条 persistent
   segmerge 路由，直接走 `radix`（实测精确，见 §3 表）。代价是 k>512 的吞吐，
   但这部分当前是错的。
2. **定位 (A)**：在 `_persistent_topk_segmerge_persistent` 的 sort→merge 与
   merge→merge 之间插入显式 flag 等待（参照 decode 的 `sync_block_*` 用法），
   或用 `torch.npu.synchronize()` 先验证"强制同步后是否 100% 正确"——如果同步后
   正确，就确认是级间可见性。
3. **定位 (B)**：把 `_psegmerge_merge_final` 的 tile 按 `k` 分块（`2*k` 超过阈值
   时循环多次），并给 `k=2048` 加一个 tile 上限检查。
4. **回归**：现有 `test_persistent_topk_k_values` 已经能抓到（它同时校验数量与
   值集合）；建议把它在 CI 里保持启用，并在修复前标记 `xfail` 而不是删除。
