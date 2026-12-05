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

"""Grouped score+select probe: the cube writes relu'd products per 10-page
group, the vector reduces and sorts that group, so the select hides under the
score dots.  bf16, full visible, rows=512, columns=88*192=16896.

Result on 910B4 (CANN 9.2.1, triton-ascend 3.5.1):

    score only            2659 us
    grouped (score+sort)  2361 us
    merge (2 kernels)      110 us
    segsort (baseline)     570 us
    fused + merge         2514 us   vs 3229 us baseline  (-22%)
    capture ratio         0.999990   (512/512 unique)

The merge needs 9 proposal streams; the shared merge kernel is only correct
for <= 7 ways (8 is the known inexact case) and a one-kernel three-level merge
faults (`vector core exception`), so this probe splits it into two kernels of
<= 4-way merges.

Usage:
    cd <repo> && PYTHONPATH=src ASCEND_RT_VISIBLE_DEVICES=0 python \
        docs/qsa_tutorials/assets/qsa_grouped_select_probe.py
"""

import argparse
import sys

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
import triton.language.extra.cann.libdevice as libdevice
import triton.experimental.tle as tle

sys.path.insert(0, "/workspace/FlagGems-vllm")
sys.path.insert(0, "/workspace/FlagGems-vllm/src")
from flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_prefill import (  # noqa: E402
    _merge4_exhaust,
)


@triton.jit
def merge_pairs(
    row_starts,
    row_ends,
    props_ptr,
    got_ptr,
    TOPK: tl.constexpr,
    SEGS: tl.constexpr,
    SLOTS: tl.constexpr,
    SEG_LEN: tl.constexpr,
):
    row_id = tl.program_id(0)
    row_len = tl.load(row_ends + row_id) - tl.load(row_starts + row_id)
    if row_len <= TOPK:
        return
    base = props_ptr + row_id * SLOTS * 2 * TOPK
    in_ub = tle.dsa.alloc(
        [4 * 2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    in_t = tle.dsa.to_tensor(in_ub)
    oo = tl.arange(0, 2 * TOPK)
    l0 = tl.minimum(TOPK, tl.maximum(row_len, 0))
    l1 = tl.minimum(TOPK, tl.maximum(row_len - SEG_LEN, 0))
    l2 = tl.minimum(TOPK, tl.maximum(row_len - 2 * SEG_LEN, 0))
    l3 = tl.minimum(TOPK, tl.maximum(row_len - 3 * SEG_LEN, 0))
    l4 = tl.minimum(TOPK, tl.maximum(row_len - 4 * SEG_LEN, 0))
    l5 = tl.minimum(TOPK, tl.maximum(row_len - 5 * SEG_LEN, 0))
    l6 = tl.minimum(TOPK, tl.maximum(row_len - 6 * SEG_LEN, 0))
    l7 = tl.minimum(TOPK, tl.maximum(row_len - 7 * SEG_LEN, 0))
    # ways 0..3 -> SA1
    for w in tl.static_range(0, 4):
        view = tle.dsa.subview(in_ub, [w * 2 * TOPK], [2 * TOPK], [1])
        tle.dsa.copy(base + w * 2 * TOPK + oo, view, [2 * TOPK])
    ga = _merge4_exhaust(in_t, base + SEGS * 2 * TOPK, 4, l0, l1, l2, l3, TOPK)
    # ways 4..7 -> SA2
    for w in tl.static_range(0, 4):
        view = tle.dsa.subview(in_ub, [w * 2 * TOPK], [2 * TOPK], [1])
        tle.dsa.copy(base + (4 + w) * 2 * TOPK + oo, view, [2 * TOPK])
    gb = _merge4_exhaust(in_t, base + (SEGS + 1) * 2 * TOPK, 4, l4, l5, l6, l7, TOPK)
    tl.store(got_ptr + row_id * 2, ga)
    tl.store(got_ptr + row_id * 2 + 1, gb)


@triton.jit
def merge_final(
    row_starts,
    row_ends,
    props_ptr,
    got_ptr,
    out_ptr,
    TOPK: tl.constexpr,
    SEGS: tl.constexpr,
    SLOTS: tl.constexpr,
    SEG_LEN: tl.constexpr,
):
    row_id = tl.program_id(0)
    row_len = tl.load(row_ends + row_id) - tl.load(row_starts + row_id)
    lanes = tl.arange(0, TOPK)
    if row_len <= TOPK:
        tl.store(out_ptr + row_id * TOPK + lanes, tl.where(lanes < row_len, lanes, -1))
        return
    base = props_ptr + row_id * SLOTS * 2 * TOPK
    in_ub = tle.dsa.alloc(
        [4 * 2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    in_t = tle.dsa.to_tensor(in_ub)
    oo = tl.arange(0, 2 * TOPK)
    ga = tl.load(got_ptr + row_id * 2)
    gb = tl.load(got_ptr + row_id * 2 + 1)
    for w in tl.static_range(0, 3):
        view = tle.dsa.subview(in_ub, [w * 2 * TOPK], [2 * TOPK], [1])
        src = base + (SEGS + w if w < 2 else SEGS - 1) * 2 * TOPK + oo
        tle.dsa.copy(src, view, [2 * TOPK])
    z = tl.zeros([], dtype=tl.int32)
    l8 = tl.minimum(TOPK, tl.maximum(row_len - 8 * SEG_LEN, 0))
    _merge4_exhaust(in_t, base, 3, ga, gb, l8, z, TOPK)
    s_ub = tle.dsa.alloc([2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.copy(base + oo, s_ub, [2 * TOPK])
    dval = tl.zeros([TOPK], dtype=tl.float32)
    didx = tl.zeros([TOPK], dtype=tl.int32)
    dval, didx = tle.dsa.ascend.raw(
        "unpack_sort", tle.dsa.to_tensor(s_ub), TOPK, out=[dval, didx]
    )
    tl.store(out_ptr + row_id * TOPK + lanes, didx)


PAGE = 192
D = 128
BN = 256
H = 4
PAGES = 88
ROWS = 512
GRID = 20
GP = 10  # pages per group
GC = GP * PAGE  # 1920 columns per group
SEG = 2048  # pow2 sort width
TOPK = 512
GROUPS = (PAGES + GP - 1) // GP  # 9
SLOTS = GROUPS + 2


@triton.jit
def grouped_score(
    k_ptr,
    q_ptr,
    table_ptr,
    w_ptr,
    props_ptr,
    rows,
    nblocks,
    PAGE: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
    H: tl.constexpr,
    PAGES: tl.constexpr,
    GP: tl.constexpr,
    GC: tl.constexpr,
    SEG: tl.constexpr,
    TOPK: tl.constexpr,
    GROUPS: tl.constexpr,
    TMP_SZ: tl.constexpr,
    SORT_IMPL: tl.constexpr,
    SLOTS: tl.constexpr,
):
    h = tl.arange(0, H)
    d = tl.arange(0, D)
    o = tl.arange(0, BN)
    p = tl.arange(0, SEG)
    oo = tl.arange(0, 2 * TOPK)
    tmp = tl.zeros([TMP_SZ], tl.float32)
    obuf = tl.zeros([2 * TOPK], tl.float32)
    for row in range(tl.program_id(0), rows, tl.num_programs(0)):
        q = tl.load(q_ptr + h[:, None] * D + d[None, :])
        for g in range(GROUPS):
            p0 = g * GP
            n_here = tl.minimum(GP, PAGES - p0)
            for i in range(n_here):
                phys = tl.load(table_ptr + row * PAGES + p0 + i)
                safe = tl.minimum(tl.maximum(phys, 0), nblocks - 2)
                base = k_ptr + safe.to(tl.int64) * (PAGE * D)
                keys = tl.load(base + o[:, None] * D + d[None, :])
                prod = libdevice.relu(tl.dot(q, tl.trans(keys)))
                tl.store(
                    w_ptr + (row * H + h[:, None]) * SEG + i * PAGE + o[None, :],
                    prod.to(tl.bfloat16),
                    mask=o[None, :] < PAGE,
                )
            x = tl.load(w_ptr + (row * H + h[:, None]) * SEG + p[None, :])
            s = tl.sum(x, 0).to(tl.float32)
            s = tl.where(p < n_here * PAGE, s, float("-inf"))
            props = tle.dsa.ascend.raw(
                "sort_1d_pack",
                s,
                tmp,
                True,
                TOPK,
                g * GC,
                SORT_IMPL,
                out=obuf,
            )
            tl.store(props_ptr + (row * SLOTS + g) * 2 * TOPK + oo, props)


@triton.jit
def score_plain(
    k_ptr,
    q_ptr,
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
        q = tl.load(q_ptr + h[:, None] * D + d[None, :])
        for pg in range(PAGES):
            phys = tl.load(table_ptr + row * PAGES + pg)
            safe = tl.minimum(tl.maximum(phys, 0), nblocks - 2)
            base = k_ptr + safe.to(tl.int64) * (PAGE * D)
            keys = tl.load(base + o[:, None] * D + d[None, :])
            prod = tl.dot(q, tl.trans(keys))
            s = tl.sum(libdevice.relu(prod), 0)
            tl.store(out_ptr + (row * PAGES + pg) * PAGE + o, s, mask=o < PAGE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=ROWS)
    args = ap.parse_args()
    from triton.backends.ascend.testing import do_bench_npu
    import importlib

    tk = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_prefill"
    )

    nblocks = 2712
    k = torch.randn(nblocks, PAGE, D, device="npu", dtype=torch.bfloat16)
    q = torch.randn(H, D, device="npu", dtype=torch.bfloat16)
    table = torch.randint(
        0, nblocks - 2, (args.rows, PAGES), device="npu", dtype=torch.int32
    )
    out = torch.zeros((args.rows, PAGES * PAGE), device="npu", dtype=torch.float32)
    props = torch.zeros((args.rows, SLOTS, 2 * TOPK), device="npu", dtype=torch.float32)
    w = torch.zeros((args.rows, H, SEG), device="npu", dtype=torch.bfloat16)
    st = torch.zeros(args.rows, device="npu", dtype=torch.int32)
    vis = torch.full((args.rows,), PAGES * PAGE, device="npu", dtype=torch.int32)
    idx = torch.zeros((args.rows, TOPK), device="npu", dtype=torch.int32)

    def plain():
        score_plain[(GRID,)](
            k,
            q,
            table,
            out,
            args.rows,
            nblocks,
            PAGE=PAGE,
            D=D,
            BN=BN,
            H=H,
            PAGES=PAGES,
            num_warps=4,
        )

    def grouped():
        grouped_score[(GRID,)](
            k,
            q,
            table,
            w,
            props,
            args.rows,
            nblocks,
            PAGE=PAGE,
            D=D,
            BN=BN,
            H=H,
            PAGES=PAGES,
            GP=GP,
            GC=GC,
            SEG=SEG,
            TOPK=TOPK,
            GROUPS=GROUPS,
            TMP_SZ=12288,
            SORT_IMPL=tl.constexpr(1),
            SLOTS=SLOTS,
            num_warps=4,
            num_stages=1,
            multibuffer=False,
        )

    got = torch.zeros((args.rows, 2), device="npu", dtype=torch.int32)

    def merge():
        merge_pairs[(args.rows,)](
            st,
            vis,
            props,
            got,
            TOPK=TOPK,
            SEGS=GROUPS,
            SLOTS=SLOTS,
            SEG_LEN=GC,
            num_warps=4,
        )
        merge_final[(args.rows,)](
            st,
            vis,
            props,
            got,
            idx,
            TOPK=TOPK,
            SEGS=GROUPS,
            SLOTS=SLOTS,
            SEG_LEN=GC,
            num_warps=4,
        )

    def segsort():
        tk._run_segsort_route(
            out, st, vis, idx, args.rows, out.stride(0), TOPK, PAGES * PAGE
        )

    for name, fn in (("score only", plain), ("grouped", grouped)):
        try:
            fn()
            torch.npu.synchronize()
            print(f"{name:12s} {do_bench_npu(fn, 10, 30) * 1e3:8.1f} us")
        except Exception:  # noqa: BLE001
            import traceback

            print(f"{name:12s} FAIL")
            traceback.print_exc()
            return
    grouped()
    torch.npu.synchronize()
    print("groups", GROUPS, "props", props.shape)
    t_merge = do_bench_npu(merge, 10, 30) * 1e3
    t_sort = do_bench_npu(segsort, 10, 30) * 1e3
    print(f"{'merge only':12s} {t_merge:8.1f} us")
    print(f"{'segsort only':12s} {t_sort:8.1f} us")
    # correctness: fused indices vs the exact scores written by score_plain
    plain()
    grouped()
    merge()
    torch.npu.synchronize()
    ref = torch.topk(out[:8], TOPK, dim=1).values.sum(-1)
    sel = torch.gather(out[:8], 1, idx[:8].long()).sum(-1)
    ratio = (sel / ref.clamp_min(1e-6)).min().item()
    uniq = min(int(idx[r].unique().numel()) for r in range(8))
    print(f"capture ratio {ratio:.6f}  unique-per-row {uniq}/{TOPK}")

    def fused():
        grouped()
        merge()

    print(f"{'fused+merge':12s} {do_bench_npu(fused, 10, 30) * 1e3:8.1f} us")


main()
