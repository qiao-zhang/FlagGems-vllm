# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""int8 score epilogue ablation: how much would a fixpipe dequant save?

Measured on 910B4 (columns=16896): all four variants time identically at
rows=512/128/64 (within 0.2%), i.e. the per-page epilogue is already hidden
behind the cube/DMA work and a VDEQF16 fixpipe would save ~nothing.  See
handbook 10.6.

Usage:
    cd <repo> && ASCEND_RT_VISIBLE_DEVICES=0 python \\
        docs/qsa_tutorials/assets/qsa_i8_epilogue_ab.py --rows 512

Same page loop as the production int8 score kernel; only the per-page
epilogue changes.  VDEQF16+relu in the fixpipe would deliver
``fp16(relu(dot) * ks)``, so the vector side keeps only ``sum_h(x * qs_h)``;
the variants below bracket that.
"""

import argparse
import sys

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
import triton.language.extra.cann.libdevice as libdevice

PAGE = 192
D = 128
BN = 256
H = 4
PAGES = 88
ROWS = 512
GRID = 20


@triton.jit
def score_page(
    k_ptr,
    q_ptr,
    qs_ptr,
    ks_ptr,
    table_ptr,
    out_ptr,
    rows,
    nblocks,
    MODE: tl.constexpr,
    PAGE: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
    H: tl.constexpr,
    PAGES: tl.constexpr,
):
    h = tl.arange(0, H)
    d = tl.arange(0, D)
    o = tl.arange(0, BN)
    for row in range(tl.program_id(0), rows, tl.num_programs(0)):
        q = tl.load(q_ptr + h[:, None] * D + d[None, :])
        qs = tl.load(qs_ptr + h)
        for p in range(PAGES):
            phys = tl.load(table_ptr + row * PAGES + p)
            safe = tl.minimum(tl.maximum(phys, 0), nblocks - 2)
            base = k_ptr + safe.to(tl.int64) * (PAGE * D)
            keys = tl.load(base + o[:, None] * D + d[None, :])
            dot = tl.dot(q, tl.trans(keys), out_dtype=tl.int32)
            if MODE == 0:  # full production epilogue
                ks = tl.load(ks_ptr + safe * PAGE + o, mask=o < PAGE, other=0.0)
                prod = tl.maximum(dot, 0).to(tl.float32) * qs[:, None]
                score = tl.sum(prod, 0) * ks.to(tl.float32)
            elif MODE == 1:  # fixpipe-style: hardware relu+ks, vector keeps qs
                x = tl.maximum(dot, 0).to(tl.float32)
                score = tl.sum(x * qs[:, None], 0)
            elif MODE == 2:  # no qs multiply
                ks = tl.load(ks_ptr + safe * PAGE + o, mask=o < PAGE, other=0.0)
                prod = tl.maximum(dot, 0).to(tl.float32)
                score = tl.sum(prod, 0) * ks.to(tl.float32)
            else:  # relu + one cast after the head sum
                score = tl.sum(tl.maximum(dot, 0), 0).to(tl.float32)
            tl.store(out_ptr + (row * PAGES + p) * PAGE + o, score, mask=o < PAGE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=ROWS)
    args = ap.parse_args()
    from triton.backends.ascend.testing import do_bench_npu

    nblocks = 2712
    k = torch.randint(-4, 4, (nblocks, PAGE, D), device="npu", dtype=torch.int8)
    q = torch.randint(-4, 4, (H, D), device="npu", dtype=torch.int8)
    qs = torch.rand(H, device="npu", dtype=torch.float16)
    ks = torch.rand(nblocks * PAGE, device="npu", dtype=torch.float16)
    table = torch.randint(
        0, nblocks - 2, (args.rows, PAGES), device="npu", dtype=torch.int32
    )
    out = torch.zeros((args.rows, PAGES * PAGE), device="npu", dtype=torch.float32)
    names = {
        0: "full (relu+cast+qs+ks)",
        1: "fixpipe-style (relu+ks in HW, qs on vec)",
        2: "no qs multiply",
        3: "relu + single cast after sum",
        4: "floor: head 0 only, no reduce",
    }
    for mode in (0, 1, 2, 3):
        fn = lambda m=mode: score_page[(GRID,)](
            k,
            q,
            qs,
            ks,
            table,
            out,
            args.rows,
            nblocks,
            MODE=m,
            PAGE=PAGE,
            D=D,
            BN=BN,
            H=H,
            PAGES=PAGES,
            num_warps=4,
        )
        fn()
        torch.npu.synchronize()
        t = do_bench_npu(fn, 10, 30) * 1e3
        print(f"{names[mode]:44s} {t:8.1f} us")
    print(f"(rows={args.rows}, columns={PAGES * PAGE})")


main()
