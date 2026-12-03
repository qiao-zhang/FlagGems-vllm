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

"""QSA decode: fused segment-sort + k-way-merge select (experimental, not wired in).

Why this file exists
--------------------
The production decode runs two separate stages: a score kernel writes a
``[rows, columns]`` logits row, then ``persistent_topk`` launches
``seg_sort`` -> ``merge_level`` -> ``merge_final`` to pick the top-``k``.
At rows=512 / columns=16896 that select stage costs ~568 us (~32% of the whole
operator), and CANN's fused ``npu_lightning_indexer`` hides the same work
inside its score kernel (its ``sparse_count`` sweep is flat from k=8 to
k=2048).  Fusing score + select in one kernel is blocked on this toolchain by
a compiler bug (``tl.dot`` + any TLE op -> ``LLVM ERROR: Unknown PIPE!``, see
``docs/qsa_tutorials/assets/tle_dot_sort_coexist_repro.py``), so this prototype
fuses only the *select* stage: one kernel that sorts each segment of a row and
merges the proposal streams, replacing three launches.

State (910B4 + CANN 9.2.1 + triton-ascend 3.5.1)
------------------------------------------------
* exact: the selected indices match ``persistent_topk`` set-for-set
  (verified on every row of the shapes below);
* speed at columns=16384 (4 segments): rows=512 **1.08x**, rows=128 **0.92x**.
  The rows=128 regression comes from the grid: the production sort uses 200
  blocks, a one-CTA-per-row kernel uses `rows`.  Pass ``--grid`` to sweep it
  (the kernel strides rows inside the CTA, so any grid works).
* columns=16896 (5 segments) needs one extra 2-way merge to fold segment 4
  into segment 3 before the standard 4-way pass; that shape needs the dynamic
  ``ways``/``len``/destination form of ``merge_exhaust_sort4``, which either
  faults (``vector core exception``) or silently stops after ~450-510
  proposals.  Same proposals through the production kernel are correct, so it
  is the call shape, not the data -- see the log's section X.

Deliberate constraints (do not "clean up")
------------------------------------------
``merge_exhaust_sort4`` only behaves for the call shape the production kernels
use: four ways staged at ``w * 2 * TOPK`` floats inside one UB buffer, offsets
``c0, TOPK+c1, 2*TOPK+c2, 3*TOPK+c3`` (in proposals), lengths as scalars, and
the collected prefix written back with ``take*2`` masked floats.  Re-arranging
it (dynamic destination slot, lengths from arithmetic, per-phase buffers) is
what broke the earlier attempts.  The merge body below is therefore a verbatim
transcription of ``_segmerge_merge_unpack`` (short-row route) -- keep it that
way unless you are re-deriving the ABI.

TensorView (measured 2026-12-03)
--------------------------------
``tle.make_gather_scatter_view`` targets the *paged K gather* in the score
kernel (``docs/qsa_select_paged_decode_tensorview_opportunities.md``).  This
select kernel has no gather -- each segment is a contiguous 4096-float slice
and the sort op consumes UB directly -- so a gather/scatter view has nothing to
replace here.

It is still worth knowing that a TensorView gather does *not* hit the TLE/dot
compiler bug: ``tile_load`` (+ ``tl.dot``) compiles and is numerically exact
(maxdiff 3.8e-06 vs torch fp32), whereas ``tle.dsa.alloc`` next to ``tl.dot``
aborts.  The catch is cost: gathering a 4-page / 16 KB tile and dotting it
measured 6.5 us against 1.9 us for the same dot on a contiguous load, i.e. the
gather carries roughly 4.6 us of per-tile overhead -- consistent with the
earlier finding that ~33k gathers per call would eat the benefit.  A score
kernel would need far fewer, larger gathers before this pays off.

Usage
-----
    cd /workspace/FlagGems-vllm
    PATCH_V4=1 ASCEND_RT_VISIBLE_DEVICES=0 TRITON_CACHE_DIR=/tmp/tc_fused \\
        PYTHONPATH=src python tools/qsa_fused_select_proto.py \\
        --rows 128 512 --cols 16384 --grid 200

``PATCH_V4=1`` needs the repo's bytecode workaround
(``docs/qsa_tutorials/assets/run_with_bytecode_patch.py``); this script can be
run through it, or the env var alone is enough on a tree where the patch is
already applied in-process (it is not -- prefer the wrapper).
"""

import argparse
import sys

import torch

import torch_npu  # noqa: F401  (registers the npu device)
import triton
import triton.language as tl
import triton.experimental.tle as tle

sys.path.insert(0, "/workspace/FlagGems-vllm")
sys.path.insert(0, "/workspace/FlagGems-vllm/src")

TOPK = 512
SEG = 4096


@triton.jit
def fused_select(
    logits_ptr,
    lengths_ptr,
    props_ptr,
    out_ptr,
    stride,
    ROWS,
    TOPK: tl.constexpr,
    SEGS: tl.constexpr,
    SEG: tl.constexpr,
    TMP_SZ: tl.constexpr,
    SORT_IMPL: tl.constexpr,
    GRID: tl.constexpr,
):
    """One CTA per (row-batch): sort SEGS segments, merge, emit TOPK indices.

    Rows with ``length <= TOPK`` keep the production contract: ``[0, length)``
    followed by ``-1``.  Wider rows sort every segment that starts inside the
    row (a segment fully past the length holds only ``-inf`` padding) and then
    run the segment-sort route's 4-way merge.
    """
    pid = tl.program_id(0)
    in_ub = tle.dsa.alloc(
        [4 * 2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    src_ub = tle.dsa.alloc([SEG], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    seg_out = tle.dsa.alloc(
        [2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    s_ub = tle.dsa.alloc([2 * TOPK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tmp = tl.zeros([TMP_SZ], dtype=tl.float32)
    oo = tl.arange(0, 2 * TOPK)
    pos = tl.arange(0, TOPK)
    for row in tl.range(pid, ROWS, GRID):
        n = tl.load(lengths_ptr + row)
        if n > TOPK:
            base = props_ptr + row * SEGS * 2 * TOPK

            # --- per-segment sort (same op/shape as _psegmerge_seg_sort) ---
            for s in tl.static_range(0, SEGS):
                offs = s * SEG + tl.arange(0, SEG)
                xv = tl.load(
                    logits_ptr + row * stride + offs,
                    mask=offs < n,
                    other=float("-inf"),
                )
                tle.dsa.to_buffer(xv, space=tle.dsa.ascend.UB, bind_buffer=src_ub)
                tl.debug_barrier()
                props = tle.dsa.ascend.raw(
                    "sort_1d_pack",
                    tle.dsa.to_tensor(src_ub),
                    tmp,
                    True,
                    TOPK,
                    s * SEG,
                    SORT_IMPL,
                    out=tle.dsa.to_tensor(seg_out),
                )
                tl.store(base + s * 2 * TOPK + oo, props)

            # --- 4-way merge (verbatim _segmerge_merge_unpack shape) ---
            for w in tl.static_range(0, 4):
                view = tle.dsa.subview(in_ub, [w * 2 * TOPK], [2 * TOPK], [1])
                tle.dsa.copy(base + w * 2 * TOPK + oo, view, [2 * TOPK])
            l0 = TOPK
            l1 = TOPK
            l2 = TOPK
            l3 = TOPK
            c0 = tl.zeros((), dtype=tl.int32)
            c1 = tl.zeros((), dtype=tl.int32)
            c2 = tl.zeros((), dtype=tl.int32)
            c3 = tl.zeros((), dtype=tl.int32)
            got = tl.zeros((), dtype=tl.int32)
            cons = tl.zeros([4], dtype=tl.int32)
            idx4 = tl.arange(0, 4)
            for _ in tl.static_range(0, 4):
                if got < TOPK:
                    out_t = tl.zeros([2 * TOPK], dtype=tl.float32)
                    out_t, cons = tle.dsa.ascend.raw(
                        "merge_exhaust_sort4",
                        tle.dsa.to_tensor(in_ub),
                        SEGS,
                        c0,
                        TOPK + c1,
                        2 * TOPK + c2,
                        3 * TOPK + c3,
                        l0,
                        l1,
                        l2,
                        l3,
                        out=[out_t, cons],
                    )
                    cons0 = tl.sum(tl.where(idx4 == 0, cons, 0))
                    cons1 = tl.sum(tl.where(idx4 == 1, cons, 0))
                    cons2 = tl.sum(tl.where(idx4 == 2, cons, 0))
                    cons3 = tl.sum(tl.where(idx4 == 3, cons, 0))
                    take = tl.minimum(cons0 + cons1 + cons2 + cons3, TOPK - got)
                    c0 += cons0
                    c1 += cons1
                    c2 += cons2
                    c3 += cons3
                    l0 -= cons0
                    l1 -= cons1
                    l2 -= cons2
                    l3 -= cons3
                    tl.store(base + got * 2 + oo, out_t, mask=oo < take * 2)
                    got += take

            # --- unpack the collected proposals into indices ---
            tle.dsa.copy(base + tl.arange(0, 2 * TOPK), s_ub, [2 * TOPK])
            tl.debug_barrier()
            dval = tl.zeros([TOPK], dtype=tl.float32)
            didx = tl.zeros([TOPK], dtype=tl.int32)
            dval, didx = tle.dsa.ascend.raw(
                "unpack_sort", tle.dsa.to_tensor(s_ub), TOPK, out=[dval, didx]
            )
            tl.store(out_ptr + row * TOPK + pos, tl.where(pos < got, didx, -1))
        else:
            tl.store(out_ptr + row * TOPK + pos, tl.where(pos < n, pos, -1))


def _inputs(rows, cols):
    segs = (cols + SEG - 1) // SEG
    logits = torch.randn(rows, cols, device="npu", dtype=torch.float32)
    vis = torch.randint(cols // 2, cols + 1, (rows,), device="npu", dtype=torch.int32)
    props = torch.zeros((rows, segs, 2 * TOPK), device="npu", dtype=torch.float32)
    out = torch.zeros((rows, TOPK), device="npu", dtype=torch.int32)
    return logits, vis, props, out, segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[128, 512])
    ap.add_argument("--cols", type=int, default=16384)
    ap.add_argument("--grid", type=int, nargs="+", default=[0])
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args()

    import importlib

    from triton.backends.ascend.testing import do_bench_npu

    pt = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.persistent_topk"
    )
    dec = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode"
    )
    tmp_sz = pt._psegmerge_sort_tmp_size(SEG, TOPK, pt._PSEGMERGE_SORT_S4096_K129_512)
    if args.cols % SEG:
        raise SystemExit("this prototype assumes whole segments (cols % 4096 == 0)")

    for rows in args.rows:
        logits, vis, props, out, segs = _inputs(rows, args.cols)
        base = torch.zeros_like(out)
        dec._select_topk(logits, vis, base, rows, args.cols, TOPK, 1)
        torch.npu.synchronize()
        t_base = (
            do_bench_npu(
                lambda: dec._select_topk(logits, vis, base, rows, args.cols, TOPK, 1),
                warmup=10,
                active=30,
            )
            * 1000
        )
        for grid in [rows if g == 0 else g for g in args.grid]:

            def run(g=grid):
                fused_select[(g,)](
                    logits,
                    vis,
                    props,
                    out,
                    args.cols,
                    rows,
                    TOPK=TOPK,
                    SEGS=segs,
                    SEG=SEG,
                    TMP_SZ=tmp_sz,
                    SORT_IMPL=pt._PSEGMERGE_SORT_S4096_K129_512,
                    GRID=g,
                    num_warps=4,
                )

            run()
            torch.npu.synchronize()
            same = None
            if not args.no_check:
                same = int((out.sort(1).values == base.sort(1).values).all(1).sum())
            t = do_bench_npu(run, warmup=10, active=30) * 1000
            print(
                f"rows={rows:4d} cols={args.cols} grid={grid:4d} "
                f"fused={t:8.1f}us base={t_base:8.1f}us speedup={t_base / t:5.2f}"
                + ("" if same is None else f" identical={same}/{rows}"),
                flush=True,
            )


if __name__ == "__main__":
    main()
