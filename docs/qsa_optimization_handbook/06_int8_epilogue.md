# 06. int8 反量化尾巴：把 relu 推到 int32 上、k_scale 只乘一次

> 对应代码：`qsa_select_paged_decode.py` 的 `if WITH_SCALE:` 分支。
> 相关提交：`594e547`。

## 0. 一句话

int8 的分数是 `Σ_h relu(qs_h · ks_c · dot_h) / √D`。因为两个 scale 都为正，
**relu 可以先做在 int32 的 dot 上**，`ks` 可以提到"头求和之后只乘一次"，
除法改成乘倒数——int8 kernel 均值 **0.582→0.703**（+21%），bf16 中性。

> 本分支后续又把 decode 的 dot M 收到真实 4 头并重调了流水，int8 的均值基准变成
> 0.829；在此基础上重新打开"内页无 mask 载入"又到 **0.854**（见第 5 篇 §6）。

## 1. 优化前

```python
prod32 = tl.dot(qt, tl.trans(keys), out_dtype=tl.int32).to(tl.float32)  # [M, BLOCK_N] fp32
prod32 = prod32 * qs[:, None]      # 按 head 缩放     ← [M, BLOCK_N] 乘
prod32 = prod32 * ks[None, :]      # 按列缩放（每页）  ← 再一次 [M, BLOCK_N] 乘
prod32 = tl.maximum(prod32, 0.0)   # relu（在 fp32 上）
score  = tl.sum(prod32, axis=0) / tl.sqrt(D)   # 头归约 + 除法
```

三处浪费：

1. `relu` 在 fp32 上做：`tl.maximum` 会 lower 成 `vmax + vcmp/vsel`（NaN 修正），
   每页 3 个向量 op；
2. `ks` 按 `[M, BLOCK_N]` 乘：**每个 head 都乘一遍同样的列缩放**，其实只要在归约后乘一次；
3. 每个 store 前做一次除法（`/ √D`），除法比乘法贵。

## 2. 优化后

```python
ks = tl.load(k_scale_ptr + safe_page * stride_kscale_block + offs_p,
             mask=offs_p < PAGE_SIZE, other=0.0).to(tl.float32)
# ① relu 直接作用在 int32 的 dot 上（两个 scale 都为正 → 可以换序）
#    relu(qs*ks*dot) == qs*ks*relu(dot)
prod = tl.maximum(tl.dot(qt, tl.trans(keys), out_dtype=tl.int32), 0).to(tl.float32)
# ② qs 按 head 乘（4 行），ks 只在头归约之后乘一次（1 行）
score = tl.sum(prod * qs[:, None], axis=0) * ks
...
# ③ host 侧把 1/√D 变成标量倒数，store 前只乘一次
tl.store(logits_ptr + row * stride_logits_row + cols, score * inv_score_divisor, mask=live)
```

## 3. 为什么这样等价（正确性论证）

`dot` 是整数精确累加（int8×int8→int32），`qs`、`ks` 都是**正数**（反量化 scale）。
于是对任意整数 `d`：

```
relu(qs * ks * d) = qs * ks * relu(d)
```

所以可以把 relu 移到 int32 上、把两个正 scale 移到 relu 之后任意位置。
误差只来自 fp32 乘法的**结合顺序**变化（相对 ~1e-6），不是精度损失。

## 4. 数据

| 指标 | 优化前 | 优化后 |
| --- | ---: | ---: |
| int8 kernel 均值（14 shape） | 0.582 | **0.703** |
| int8 operator 均值 | 0.588 | 0.620 |
| bf16（同改动） | 0.566 | 0.567（中性） |

逐档收益 −15~24%（例如 512×2712 从 2.361 ms 降到 1.892 ms）。

## 5. 剩下的 288 µs 为什么拿不掉

把 epilogue 做消融（同一份源码注入，rows=512，int8）：

| 变体 | 时间 |
| --- | ---: |
| 现状 | 1190.0 µs |
| 去掉 `* qs[:,None]` | 1020.2（−170） |
| 再去掉 `* ks` | 902.2（−288） |

也就是说两个乘一共吃掉 288 µs。它们**不能**改成"fixpipe 随路反量化"，因为：
HIVM 的 `fixpipe_pre_quant_mode` 只有 `NO_QUANT/F322F16/S322I8/F322BF16`，
`create_fixpipe` 没有 scale 操作数；`hivm-inline-fixpipe` 只融合
cast/relu/store。实测生产写法的 IR 里 `pre_quant` 命中 0、`vmul` 372 个、`deq` 0 个。
硬件本身支持（`VDEQF16`，逐通道），厂商 matmul 也在用（`SetQuantVector`），
但 Triton 层到不了。详见 `10` 与 `12`。

顺带：提前 `ks` 的 DMA、把 `1/√D` 折进 `qs` 都只在噪声内（本机 ±6%）。

## 6. 参考实现 / 对照

- **CANN QuantLightningIndexer**：走 AscendC matmul 的量化输出路径
  （`SetQuantVector` + `VDEQF16`，deq scale 放 L1），vector 侧不用做这两个乘。
  这是它能比我们省 ~200 µs 向量的原因之一（另一个是它把选择藏在并行里，见 `11`）。
- **bf16 路径**：用 `libdevice.relu` 让后端把 relu 折进 fixpipe 的 `pre_relu`，
  比 `tl.maximum` 少 3 个向量 op（`vmax + vcmp/vsel`）——这是"同一条思路在 bf16 上
  的实现方式不同"的例子。

## 7. 可泛化的思想

> **把"正缩放的单调函数"推到更早、更便宜的表示上；把"按列/按行的缩放"延迟到归约之后。**

- 单调性 + 正系数 ⇒ relu/quant 的顺序可以换（int8 上从 fp32 换到 int32）；
- 逐元素缩放如果只依赖"另一维"，永远可以提到那一维的归约之后（ks 从 M 次变 1 次）；
- 常数除法换成倒数乘法（放在 host 侧算一次）。

## 8. 边界与坑

- 前提是 **scale 为正**；如果将来出现可负的 scale（比如带符号的 dequant），
  relu 换序不再成立。
- `tl.maximum(int32)` 与 `libdevice.relu` 不同：int32 上只能 `maximum`（fixpipe 的
  pre_relu 只对 fp 结果生效），这也是为什么 int8 的 relu 没有"免费"。
