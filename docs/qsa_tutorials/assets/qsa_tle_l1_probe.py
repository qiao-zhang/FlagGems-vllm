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

"""Score inner loop: plain tl.load+dot vs TLE L1 copy+dot (PR #1114 pattern).

Same work both sides: one 512-row decode pass over 88 paged K tiles of
[192,128] int8, 4 heads, columns stored to a [rows, 88*192] logits buffer.

Usage:
    cd <repo> && ASCEND_RT_VISIBLE_DEVICES=0 python \
        docs/qsa_tutorials/assets/qsa_tle_l1_probe.py --dtype int8
"""

import argparse
import sys

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
import triton.experimental.tle as tle

PAGE = 192
D = 128
BN = 256
H = 4
PAGES = 88
ROWS = 512
GRID = 20


@triton.jit
def score_plain(
    k_ptr,
    table_ptr,
    out_ptr,
    rows,
    nblocks,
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
        q = tl.load(k_ptr + 0 * D + h[:, None] * D + d[None, :])  # reuse page0 as q
        for p in range(PAGES):
            phys = tl.load(table_ptr + row * PAGES + p)
            safe = tl.minimum(tl.maximum(phys, 0), nblocks - 2)
            base = k_ptr + safe.to(tl.int64) * (PAGE * D)
            keys = tl.load(base + o[:, None] * D + d[None, :])
            prod = tl.dot(q, tl.trans(keys), out_dtype=tl.int32)
            s = tl.sum(tl.maximum(prod, 0), 0)
            tl.store(
                out_ptr + (row * PAGES + p) * PAGE + o,
                s,
                mask=o < PAGE,
            )


@triton.jit
def score_tle(
    k_ptr,
    table_ptr,
    out_ptr,
    rows,
    nblocks,
    PAGE: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
    H: tl.constexpr,
    PAGES: tl.constexpr,
):
    h = tl.arange(0, H)
    d = tl.arange(0, D)
    o = tl.arange(0, BN)
    kb = tle.dsa.alloc([BN, D], k_ptr.dtype.element_ty, tle.dsa.ascend.L1)
    for row in range(tl.program_id(0), rows, tl.num_programs(0)):
        q = tl.load(k_ptr + 0 * D + h[:, None] * D + d[None, :])
        for p in range(PAGES):
            phys = tl.load(table_ptr + row * PAGES + p)
            safe = tl.minimum(tl.maximum(phys, 0), nblocks - 2)
            bp = tl.make_block_ptr(
                base=k_ptr + safe.to(tl.int64) * (PAGE * D),
                shape=(BN, D),
                strides=(D, 1),
                offsets=(0, 0),
                block_shape=(BN, D),
                order=(1, 0),
            )
            tle.dsa.copy(bp, kb, [BN, D])
            keys = tle.dsa.to_tensor(kb, writable=False)
            prod = tl.dot(q, tl.trans(keys), out_dtype=tl.int32)
            s = tl.sum(tl.maximum(prod, 0), 0)
            tl.store(
                out_ptr + (row * PAGES + p) * PAGE + o,
                s,
                mask=o < PAGE,
            )


@triton.jit
def score_tle2(
    k_ptr,
    table_ptr,
    out_ptr,
    rows,
    nblocks,
    PAGE: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
    H: tl.constexpr,
    PAGES: tl.constexpr,
):
    h = tl.arange(0, H)
    d = tl.arange(0, D)
    o = tl.arange(0, BN)
    kb0 = tle.dsa.alloc([BN, D], k_ptr.dtype.element_ty, tle.dsa.ascend.L1)
    kb1 = tle.dsa.alloc([BN, D], k_ptr.dtype.element_ty, tle.dsa.ascend.L1)
    for row in range(tl.program_id(0), rows, tl.num_programs(0)):
        q = tl.load(k_ptr + 0 * D + h[:, None] * D + d[None, :])
        for p in range(0, PAGES, 2):
            phys0 = tl.load(table_ptr + row * PAGES + p)
            phys1 = tl.load(table_ptr + row * PAGES + p + 1)
            s0 = tl.minimum(tl.maximum(phys0, 0), nblocks - 2).to(tl.int64)
            s1 = tl.minimum(tl.maximum(phys1, 0), nblocks - 2).to(tl.int64)
            bp0 = tl.make_block_ptr(
                base=k_ptr + s0 * (PAGE * D),
                shape=(BN, D),
                strides=(D, 1),
                offsets=(0, 0),
                block_shape=(BN, D),
                order=(1, 0),
            )
            bp1 = tl.make_block_ptr(
                base=k_ptr + s1 * (PAGE * D),
                shape=(BN, D),
                strides=(D, 1),
                offsets=(0, 0),
                block_shape=(BN, D),
                order=(1, 0),
            )
            tle.dsa.copy(bp0, kb0, [BN, D])
            tle.dsa.copy(bp1, kb1, [BN, D])
            k0 = tle.dsa.to_tensor(kb0, writable=False)
            k1 = tle.dsa.to_tensor(kb1, writable=False)
            s = tl.sum(tl.maximum(tl.dot(q, tl.trans(k0), out_dtype=tl.int32), 0), 0)
            tl.store(out_ptr + (row * PAGES + p) * PAGE + o, s, mask=o < PAGE)
            s = tl.sum(tl.maximum(tl.dot(q, tl.trans(k1), out_dtype=tl.int32), 0), 0)
            tl.store(out_ptr + (row * PAGES + p + 1) * PAGE + o, s, mask=o < PAGE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=["int8", "bf16"], default="int8")
    args = ap.parse_args()
    dt = torch.int8 if args.dtype == "int8" else torch.bfloat16
    from triton.backends.ascend.testing import do_bench_npu

    nblocks = 2712
    k = torch.randint(-4, 4, (nblocks, PAGE, 1, D), device="npu", dtype=torch.int8)
    k = k.view(nblocks, PAGE, D).contiguous().to(dt)
    table = torch.randint(
        0, nblocks - 2, (ROWS, PAGES), device="npu", dtype=torch.int32
    )
    out = torch.zeros((ROWS, PAGES, PAGE), device="npu", dtype=torch.float32)
    # q from a page of K
    for name, kern in (
        ("plain", score_plain),
        ("tle", score_tle),
        ("tle2", score_tle2),
    ):

        def run(kern=kern):
            kern[(GRID,)](
                k,
                table,
                out,
                ROWS,
                nblocks,
                PAGE=PAGE,
                D=D,
                BN=BN,
                H=H,
                PAGES=PAGES,
                num_warps=4,
            )

        try:
            run()
            torch.npu.synchronize()
            t = do_bench_npu(run, 10, 30) * 1e3
            print(f"{args.dtype} {name:6s} {t:8.1f} us")
        except Exception as exc:  # noqa: BLE001
            print(f"{args.dtype} {name:6s} FAIL {type(exc).__name__}: {str(exc)[:160]}")


main()
