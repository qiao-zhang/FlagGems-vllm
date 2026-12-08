#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Does bishengir fuse int32-L0C + a dequant scale into the fixpipe?

Hardware answer: yes (``QuantMode_t::DEQF16`` = scalar, ``VDEQF16`` =
per-channel tensor scale, see ``pto/common/fixpipe.hpp`` and the a2a3 enum in
``pto/costmodel/a2a3/cce_costmodel/cce_costmodel_core.hpp``), and the vendor's
own matmul drives it through ``SetQuantScalar`` / ``SetQuantVector``.

Compiler answer: no.  HIVM's ``fixpipe_pre_quant_mode`` only has
NO_QUANT/F322F16/S322I8/F322BF16, and ``create_fixpipe`` takes no scale
operand, so ``hivm-inline-fixpipe`` (which fuses vcast / vrelu / store) has
nothing to attach a scale to.  This script shows that empirically: it compiles
the production int8 epilogue and counts the fixpipe ``pre_quant`` / ``vrelu``
attributes and the plain vector multiplies left in the IR.

Expected on 910B4 + CANN 9.2.1::

    [ir] k_i8_plain     fixpipe=167 pre_quant_modes=[] pre_relu=  0 vmul=  0 ...
    [ir] k_i8_kscale    fixpipe=167 pre_quant_modes=[] pre_relu=  0 vmul=186 ...
    [ir] k_i8_bothscale fixpipe=167 pre_quant_modes=[] pre_relu=  0 vmul=372 ...
    [ir] k_bf16_relu    fixpipe=167 pre_quant_modes=[] pre_relu=166 vmul=  0 ...

The bf16 control proves the pass runs (pre_relu fuses); every int8 scale stays
a separate ``vmul`` and no ``deq`` appears anywhere in the IR.

Usage::

    TRITON_CACHE_DIR=/tmp/tc_fpdeq ASCEND_RT_VISIBLE_DEVICES=0 \
        python docs/qsa_guide/assets/fixpipe_dequant_probe.py
"""

import os, shutil, subprocess, sys
from pathlib import Path
import torch, torch_npu  # noqa
import triton, triton.language as tl
import triton.language.extra.cann.libdevice as libdevice

D, N = 128, 256

@triton.jit
def k_i8_plain(a_ptr, b_ptr, o_ptr, D: tl.constexpr, N: tl.constexpr):
    m = tl.arange(0, 16); d = tl.arange(0, D); n = tl.arange(0, N)
    q = tl.load(a_ptr + m[:, None] * D + d[None, :])
    k = tl.load(b_ptr + n[:, None] * D + d[None, :])
    acc = tl.dot(q, tl.trans(k), out_dtype=tl.int32)
    tl.store(o_ptr + n, tl.sum(tl.maximum(acc, 0).to(tl.float32), axis=0))

@triton.jit
def k_i8_kscale(a_ptr, b_ptr, s_ptr, o_ptr, D: tl.constexpr, N: tl.constexpr):
    """production tail: relu(int32 dot) -> fp32 -> * per-column k_scale -> store"""
    m = tl.arange(0, 16); d = tl.arange(0, D); n = tl.arange(0, N)
    q = tl.load(a_ptr + m[:, None] * D + d[None, :])
    k = tl.load(b_ptr + n[:, None] * D + d[None, :])
    ks = tl.load(s_ptr + n).to(tl.float32)
    acc = tl.dot(q, tl.trans(k), out_dtype=tl.int32)
    prod = tl.maximum(acc, 0).to(tl.float32)
    tl.store(o_ptr + n, tl.sum(prod, axis=0) * ks)

@triton.jit
def k_i8_bothscale(a_ptr, b_ptr, q_ptr, s_ptr, o_ptr, D: tl.constexpr, N: tl.constexpr):
    """production epilogue: relu -> fp32 -> * q_scale per head -> head reduce -> * k_scale"""
    m = tl.arange(0, 16); d = tl.arange(0, D); n = tl.arange(0, N)
    q = tl.load(a_ptr + m[:, None] * D + d[None, :])
    k = tl.load(b_ptr + n[:, None] * D + d[None, :])
    qs = tl.load(q_ptr + m).to(tl.float32)
    ks = tl.load(s_ptr + n).to(tl.float32)
    acc = tl.dot(q, tl.trans(k), out_dtype=tl.int32)
    prod = tl.maximum(acc, 0).to(tl.float32)
    tl.store(o_ptr + n, tl.sum(prod * qs[:, None], axis=0) * ks)

@triton.jit
def k_bf16_relu(a_ptr, b_ptr, o_ptr, D: tl.constexpr, N: tl.constexpr):
    """control: this one is known to fuse pre_relu"""
    m = tl.arange(0, 16); d = tl.arange(0, D); n = tl.arange(0, N)
    q = tl.load(a_ptr + m[:, None] * D + d[None, :])
    k = tl.load(b_ptr + n[:, None] * D + d[None, :])
    acc = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
    tl.store(o_ptr + n, tl.sum(libdevice.relu(acc), axis=0))

def find_bc(name):
    for root in (Path(os.environ.get("TRITON_CACHE_DIR", "/nonexistent")), Path.home()/".triton"/"cache"):
        if root.is_dir():
            hits = sorted(root.glob(f"*/{name}.mlirbc"), key=lambda p: p.stat().st_mtime)
            if hits: return hits[-1]
    return None

def dump(name):
    bc = find_bc(name)
    if bc is None:
        print(f"[ir] {name}: no mlirbc"); return
    p = subprocess.run(["bishengir-compile", str(bc), "--target=Ascend910B4",
                        "--enable-hfusion-compile=true", "--enable-triton-kernel-compile=true",
                        "--mlir-print-ir-after-all", "-o", os.devnull],
                       capture_output=True, text=True)
    ir = p.stdout + p.stderr
    import re
    pq = sorted(set(re.findall(r"fixpipe_pre_quant_mode<(\w+)>", ir)))
    relu = ir.count("pre_relu = #hivm.fixpipe_pre_relu_mode<NORMAL_RELU>")
    print(f"[ir] {name:14s} fixpipe={ir.count('hivm.hir.fixpipe'):3d} pre_quant_modes={pq} "
          f"pre_relu={relu:3d} vmul={ir.count('hivm.hir.vmul'):3d} vmuls={ir.count('hivm.hir.vmuls'):3d} "
          f"deq_hits={len(re.findall(r'(?i)deq', ir))}")

dev = "npu:0"
a = torch.randint(-128, 127, (16, D), device=dev, dtype=torch.int8)
b = torch.randint(-128, 127, (N, D), device=dev, dtype=torch.int8)
s = (torch.rand(N, device=dev) * 0.01 + 0.001)
qs = (torch.rand(16, device=dev) * 0.01 + 0.001)
o = torch.zeros(N, device=dev, dtype=torch.float32)
ab = torch.randn(16, D, device=dev, dtype=torch.bfloat16)
bb = torch.randn(N, D, device=dev, dtype=torch.bfloat16)

k_i8_plain[(1,)](a, b, o, D, N)
k_i8_kscale[(1,)](a, b, s, o, D, N)
k_i8_bothscale[(1,)](a, b, qs, s, o, D, N)
k_bf16_relu[(1,)](ab, bb, o, D, N)
torch.npu.synchronize()
# numeric sanity for the per-column scale
acc = (a.cpu().to(torch.int64) @ b.cpu().to(torch.int64).T).clamp_min(0).float().sum(0).to(o.device)
k_i8_kscale[(1,)](a, b, s, o, D, N); torch.npu.synchronize()
print(f"[num] kscale max|out-ref| = {(o - acc*s).abs().max().item():.3e}")
for n in ("k_i8_plain", "k_i8_kscale", "k_i8_bothscale", "k_bf16_relu"):
    dump(n)
