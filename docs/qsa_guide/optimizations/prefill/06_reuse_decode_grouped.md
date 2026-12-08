# Prefill 优化 6：dql=1 的宽 bf16 复用 decode 的 grouped 路径

> 对应提交：`pr/qsa-prefill` 的 `6c893b6`（上一步 `1504405`，也是 prefill 分支的最后一个提交）。

**一句话结论**：prefill 最弱的几个 case 是 `128/256/512 × 16896` 的 bf16——它们的时间
花在串行的 top-k 上。而 `dql=1` 的 prefill chunk **在形状上就是 decode**：
一行一条请求、9 个 group。直接调用 decode 的 grouped score+select（top-k 藏在打分里），
18 case 的 bf16 均值 1.289 → **1.360**，最弱的 512×16896 从 0.845 提到 **1.059**。

---

## 1. 为什么可以复用

| | decode | dql=1 的 prefill chunk |
| --- | --- | --- |
| 每行对应几条请求 | 1 | 1（`max_query_len == 1`） |
| page table | `[rows, pages]` | 同 |
| visible | `[rows]` | 同 |
| 选择宽度 | 16896 | 同 |
| top-k | 512 | 同 |

decode 的 grouped 路径（`decode/04`、`decode/05`）已经解决了"排序压 critical path"的问题，
prefill 的 dql=1 形状没有理由再维护第二套。

---

## 2. 闸门：只把"真的是 decode 形状"的 chunk 交出去

```python
reuse_decode = (
    _QSA_REUSE_DECODE
    and max_query_len == 1
    and q.dtype == torch.bfloat16          # grouped 只支持 bf16
    and k == 512                            # decode grouped 固定 512
    and width >= 15360                      # 窄宽度 top-k 不是瓶颈
    and rows >= 8                           # grouped 的起点
    and q.shape[1] <= 16                    # decode score 的 M 上限
    and page_table.shape[0] == rows         # 一行一条请求
    and page_table.dtype == torch.int32
    and page_table.shape[1] * k_cache.shape[1] <= 17280   # 8..9 组
    and q.is_contiguous()
    and k_cache.is_contiguous()
)
```

调用方式是按 chunk 切片，语义与 decode 完全一致：

```python
for first in range(0, rows, chunk_rows):
    count = min(chunk_rows, rows - first)
    _decode_op(
        q[first : first + count],
        k_cache,
        page_table[first : first + count],
        visible_blocks[first : first + count],
        token_topk,
        compress_ratio,
        1,                                   # decode_query_len
        block_indices[first : first + count],
    )
return
```

任何异常都被捕获，打一条 warning 后走回 prefill 自己的 score 路径——**慢一点，但不会错**。

---

> **形状与内存（就地复习）**：`dql=1` 时 prefill 的行坐标与 decode 完全相同：
> `row == request`、`visible[row]` 是列、输出 `[row, 0:512]`；q 地址
> `row*512 + h*128 + d`、K 地址 `physical*24576 + t*128 + d`、logits 列 `c`。
> 唯一区别是调用方按 chunk 切行，切片后 `q[first:first+count]` 的行号重新从 0 开始。

## 3. 实测（18 case，同一 CANN 基线）

| case | 改前 | 改后 |
| --- | --- | --- |
| 64×16896 bf16 | 0.961 | **1.179** |
| 128×16896 bf16 | 0.889 | **1.147** |
| 256×16896 bf16 | 0.897 | **1.127** |
| 512×16896 bf16 | 0.845 | **1.059** |
| 8×16896 bf16 | 1.485 | **1.804** |
| **18 case 均值 bf16** | **1.289** | **1.360** |

- int8 不走 grouped（grouped 只支持 bf16），均值维持 ~1.42；
- 46 个数值用例全过，最差的 fp32 capture 0.999992（只是 tie-break 差异）。

---

## 4. 分支依赖：prefill 不安装 decode 时怎么办

这次复用让 prefill **依赖 decode 模块**，而两个 PR 分支是互相独立、都从 `248d413` 出发的。
处理方式分两层：

1. **模块级 helper**：`_FILL_BLOCK` / `_fill_visible_indices` 原本直接从 decode import。
   分支里改成：

   ```python
   try:
       from ...qsa_select_paged_decode import _FILL_BLOCK, _fill_visible_indices
   except ImportError:          # prefill 单独安装时用本地实现
       _FILL_BLOCK = 1024

       @triton.jit
       def _fill_visible_indices(...):
           # 与 decode 版本逐行相同
           ...
   ```

2. **运行期复用**：`reuse_decode` 的 import 本来就在 `try/except` 里，decode 不存在时
   直接走 prefill 自己的路径，只 warning 一次。

这样 prefill 分支既能独立安装/测试，又能在装了 decode 的环境里吃到 grouped 的收益。
代价是：**独立安装时那个 dql=1 的 −21%…−23% 拿不到**——这是"两个算子解耦"必须付的钱，
不是实现缺陷。

---

## 5. 坑

- **形状闸门要保守**：`width >= 15360` 是因为窄宽度下 top-k 不是瓶颈，复用反而多一次
  切片和一次 decode 入口检查；`rows >= 8` 是 grouped 的起点。
- **不要把 int8 也塞进来**：decode grouped 是 bf16-only。
- **fallback 必须是"静默可恢复"**：一次失败只影响当前调用，不能把整个 prefill 置为不可用。
- **复用的是内部函数签名**：decode 的 `qsa_select_paged_decode` 是公开算子，签名受
  "不改外部接口"约束；如果它的参数顺序变了，这里要跟着改，但没有独立契约要维护。

---

## 6. 自己验证

```bash
pytest -q tests/test_qsa_select_paged_prefill.py -k "decode_reuse or grouped"
```

源码位置（`pr/qsa-prefill`）：

- `qsa_select_paged_prefill` 的 `reuse_decode` 段
- 模块顶部的 `try: from ...qsa_select_paged_decode import ... except ImportError:` 兜底
