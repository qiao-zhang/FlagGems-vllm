# 09. Host 侧与 workspace：缓存、路由阈值、设备索引

> 对应代码：`qsa_select_paged_decode.py` 的 `_get_logits`/`_get_topk_workspace`/
> `_score_programs`/`_select_topk`；`persistent_topk.py` 的调用参数。

## 0. 一句话

kernel 之间的"胶水"也会吃掉几十到上百微秒：**logits/workspace 每次 torch.empty、
每次 `torch.npu.current_device()`、top-k 路由选错**。把这些做成缓存/常量后，
小批量能省 30~60 µs，且不改变任何计算。

## 1. logits / workspace 复用

```python
# 优化前：每次调用都分配（rows=512 时 512×16896×4B = 34 MB！）
logits = torch.empty((rows, columns), dtype=torch.float32, device=q.device)
workspace = torch.empty((rows * per_row,), ...)

# 优化后：按 (device, pow2(rows), columns) 缓存，带字节预算
_LOGITS_CACHE = {}
def _get_logits(rows, columns, device, slack=0):
    bucket = _row_bucket(rows)            # 向上取 2 的幂，减少桶数
    key = (bucket, columns, slack, device)
    buf = _LOGITS_CACHE.get(key)
    if buf is None: ... 按预算清理后新建 ...
    return buf[: rows * columns].view(rows, columns)
```

数据：decode rows=1 **−63 µs**、rows=8 −55 µs（隔离测量：每轮清空 vs 复用）；
prefill rows=1 −38 µs、rows=8 −34 µs。固定 shape 的 operator benchmark 有 ±5~8% 波动，
看不出这点差异，所以用隔离测量。

## 2. top-k 路由：现在是"三条路 + 回退"，不是一个行数阈值

```python
# 1) bf16（rows>=8，几何合适）：选择融进 score kernel（见 14）
if _grouped_geometry(...) is not None:
    _run_grouped_score_select(...)          # grouped + 1 个 fused merge
    return

# 2) 其余情况：QSA 私有直调共享 seg-sort（无 pad，2 个 launch）
geom = _segsort_geometry(rows, columns, block_topk)   # k==512、segs<=7、props<=96MB
if geom is not None:
    _run_segsort_nopad(logits, visible, out, rows, columns, topk, geom)
else:
    persistent_topk(...)                    # 3) 回退：k 不是 512 / 8 段 / 超大
```

早先的分界是"rows ≤ 64 走 TLE、>64 走 persistent"，因为共享管线在 >64 会切到
~11 个 launch 的 threshold。现在 QSA 直接调 `_run_segsort_nopad`（不经过那条
threshold 路由），所以 rows>64 也走 segsort：

| topk-only（columns=16896，k=512） | persistent | 共享 segsort（无 pad） |
| --- | ---: | ---: |
| rows=128 | 186 µs | **126 µs** |
| rows=512 | 574 µs | **452 µs** |

数据：同一形状下 segsort 比 persistent_topk **快 1.4~1.5×**；整算子 kernel 均值
bf16 0.692→0.724、int8 0.854→0.891（`14d4579` 时的数字）。去 pad 之后小 batch
再快 10%（rows=8 19.6→17.6 µs，`9147246`）。8 段（columns≈32768）和 k≠512 仍然
回退 persistent（`07` §9）。

## 3. 设备索引归一化 + 核数探测

```python
@lru_cache(maxsize=None)
def _score_programs(device_index):
    props = triton.runtime.driver.active.utils.get_device_properties(device_index)
    for key in ("cube_core_num", "aic_core_num", "num_aicore"):
        if isinstance(props.get(key), int):
            return min(20, props[key])       # 910B 实测饱和于 20
    return 20                                # 查询失败时的安全回退
```

```python
index = q.device.index
if index is None:
    index = torch_device_fn.current_device()   # 只在必要时查一次
```

把"每次调用都查一次设备名/属性"变成 `lru_cache`，也避免在 host 上引入不可预测的
几十微秒。

## 4. 参考实现 / 对照

- **上游 PR #1307**（FlagGems-vllm）：公共调用 188.9→116.2 µs，其中 launcher 缓存
  （Triton 每次绑定+算特化 key 81.7 µs、复用 `CompiledKernel` 59.3 µs）和
  tiling 缓存（7.2 µs/次）——同一类"胶水比 kernel 还贵"的问题。
- **CANN AscendC**：workspace 由 tiling 一次算好（`LiCalcWorkspaceSize`），
  没有"每次调用分配"的概念；这也是我们该做的方向。

## 5. 可泛化的思想

> **先量"kernel 之外"的时间；host 上的分配/查询/路由经常和 kernel 同量级。**

- 大缓冲（logits、workspace）用**按形状分桶的缓存**，并设字节预算防止无限增长；
- 路由阈值（行数、列数）用实测的交叉点定，并写成常量+注释；
- 设备属性/名字查询用 `lru_cache`，不要放在热路径上。

## 6. 边界与坑

- 缓存要在 shape 变化时仍正确：`_row_bucket` 向上取 2 的幂，返回的是 `view`，
  调用方只能用到 `rows` 行；`slack` 参数给 segsort 的尾部别名留空间。
- `VLLM_QSA_NO_LOGITS_CACHE=1` 可关闭缓存做 A/B。
- 缓存会让 operator 模式的计时"看起来"更依赖顺序（第一次调用慢），
  所以 A/B 要剔除首次编译/分配。
