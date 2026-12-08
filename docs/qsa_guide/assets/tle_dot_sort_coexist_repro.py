#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Minimal repro: a TLE vector custom op + ``tl.dot`` in one kernel fails to compile.

Symptom (CANN 9.2.1 + triton-ascend 3.5.1, Ascend 910B4)::

    [ConvertLinalgIRToBinary] encounters error:
    LLVM ERROR: Unknown PIPE!
    ... bishengir-compile ... died with <Signals.SIGABRT: 6>

Isolation (measured on this stack): the trigger is not the sort op at all -- it
is ``tle.dsa.alloc`` in a kernel that also contains ``tl.dot``:

| kernel body | result |
| --- | --- |
| ``tl.dot`` + plain vector work (no TLE) | compiles |
| TLE UB alloc + ``to_buffer`` (no dot) | compiles |
| ``tl.dot`` + TLE alloc (**any** address space, **any** size) | abort, ~0.3 s |
| ``tl.dot`` + ``to_buffer`` + ``sort_1d_pack`` | abort, ~0.7 s |
| ``tl.dot`` + explicit cube->vector sync + sort | abort |

So neither the custom-op call, nor the buffer size, nor UB vs L1, nor the vector
consumer matters: *declaring* a TLE-managed buffer next to ``tl.dot`` is enough.
The TLE op itself declares ``core = CORE.VECTOR`` / ``pipe = PIPE.PIPE_V`` (see
``triton/experimental/tle/.../custom_ops/registry.py``), so the failure is in
bishengir's mixed cube/vector lowering, not in the op declaration.

Avoiding ``tle.dsa.alloc`` does not help either: passing a plain Triton tensor as
the sort's ``src`` compiles in a vector-only kernel (and is numerically exact) but
still aborts once ``tl.dot`` is present, and ``to_buffer`` without an explicit
``alloc`` aborts the same way.  The combination of the TLE dialect with
``tl.dot`` is what breaks, not one particular buffer construct.

This blocks any TLE-based fusion into the score kernel (sort, merge, gather, ...),
not just the top-k, until the compiler tolerates the combination.

Measured context (why this matters): the decode score kernel is AIC-scalar bound
(89.9% scalar, 18.5% MAC) while the top-k is AIV bound (87.8% vec), and a
same-kernel probe hides 70% of the dot time under independent vector work, so
fusing the sort into the score kernel would remove most of its 585 us.

Variants
--------
``dot_only``        tl.dot + relu + sum -> store                    (expected OK)
``sort_only``       load 4096 -> sort_1d_pack -> store             (expected OK)
``dot_sort``        both, no synchronisation                       (expected FAIL)
``dot_sort_sync``   both + cube->vector sync_block_set/wait        (expected FAIL)
``dot_alloc_only``  tl.dot + TLE UB alloc/to_buffer, no sort call  (expected FAIL:
                    this is the minimal trigger)
``dot_alloc_l1``    tl.dot + TLE **L1** alloc/to_buffer             (expected FAIL:
                    the address space is irrelevant)

Usage::

    cd /workspace/FlagGems-vllm
    PATCH_V4=1 ASCEND_RT_VISIBLE_DEVICES=0 TRITON_CACHE_DIR=/tmp/tc_repro \\
        PYTHONPATH=src python docs/qsa_guide/assets/tle_dot_sort_coexist_repro.py

    # one variant, print the whole compiler message (and the bishengir command):
    ... tle_dot_sort_coexist_repro.py --variant dot_sort --verbose

``PATCH_V4=1`` is the repo's bytecode-version workaround for CANN 9.2.1 (see
``docs/qsa_guide/assets/run_with_bytecode_patch.py``); without it some
kernels fail earlier, in bishengir's bytecode parser, with a different error.

To inspect the generated IR of a *successful* variant (or to replay a failing
compile by hand), use the ``bishengir-compile`` line that the exception prints in
``--verbose`` mode, plus ``--mlir-print-ir-after-all``.  The cached
``<kernel>.mlirbc`` files live under ``$TRITON_CACHE_DIR``.
"""

import argparse
import os
import time

import torch
import torch_npu  # noqa: F401  (registers the npu device)
import triton
import triton.language as tl

import triton.experimental.tle as tle

PIPE = tle.dsa.ascend.PIPE

PLANE = 4096
TOPK = 512
# fp32 elements of UB scratch for the k=512 sort path (S4096_K129_512):
# 4*TOPK*2 candidates + 1024*4 chunk scratch + 4*TOPK*2 merge output.
SORT_TMP = 12288


@triton.jit
def dot_only(a_ptr, k_ptr, o_ptr):
    pid = tl.program_id(0)
    r = tl.arange(0, 16)
    d = tl.arange(0, 128)
    n = tl.arange(0, 256)
    q = tl.load(a_ptr + r[:, None] * 128 + d[None, :])
    kt = tl.load(k_ptr + n[:, None] * 128 + d[None, :])
    p = tl.dot(q, tl.trans(kt), out_dtype=tl.float32)
    tl.store(o_ptr + pid * 256 + n, tl.sum(tl.maximum(p, 0.0), axis=0))


@triton.jit
def sort_only(x_ptr, o_ptr):
    pid = tl.program_id(0)
    w = tl.load(x_ptr + pid * 4096 + tl.arange(0, 4096))
    src = tle.dsa.alloc([4096], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.to_buffer(w, space=tle.dsa.ascend.UB, bind_buffer=src)
    tmp = tl.zeros([12288], dtype=tl.float32)
    props = tl.zeros([1024], dtype=tl.float32)
    props = tle.dsa.ascend.raw(
        "sort_1d_pack", tle.dsa.to_tensor(src), tmp, True, 512, 0, 1, out=props
    )
    tl.store(o_ptr + pid * 1024 + tl.arange(0, 1024), props)


@triton.jit
def dot_then_sort(a_ptr, k_ptr, x_ptr, o_ptr, SYNC: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, 16)
    d = tl.arange(0, 128)
    n = tl.arange(0, 256)
    q = tl.load(a_ptr + r[:, None] * 128 + d[None, :])
    kt = tl.load(k_ptr + n[:, None] * 128 + d[None, :])
    p = tl.dot(q, tl.trans(kt), out_dtype=tl.float32)
    tl.store(o_ptr + pid * 256 + n, tl.sum(tl.maximum(p, 0.0), axis=0))
    if SYNC:
        tle.dsa.ascend.sync_block_set(
            "cube", "vector", 0, PIPE.PIPE_FIX, PIPE.PIPE_MTE2
        )
        tle.dsa.ascend.sync_block_wait(
            "cube", "vector", 0, PIPE.PIPE_FIX, PIPE.PIPE_MTE2
        )
    w = tl.load(x_ptr + pid * 4096 + tl.arange(0, 4096))
    src = tle.dsa.alloc([4096], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.to_buffer(w, space=tle.dsa.ascend.UB, bind_buffer=src)
    tmp = tl.zeros([12288], dtype=tl.float32)
    props = tl.zeros([1024], dtype=tl.float32)
    props = tle.dsa.ascend.raw(
        "sort_1d_pack", tle.dsa.to_tensor(src), tmp, True, 512, 0, 1, out=props
    )
    tl.store(o_ptr + 8192 + pid * 1024 + tl.arange(0, 1024), props)


@triton.jit
def dot_then_alloc(a_ptr, k_ptr, x_ptr, o_ptr):
    """Same as dot_then_sort but stops after the UB bind: no custom-op call."""
    pid = tl.program_id(0)
    r = tl.arange(0, 16)
    d = tl.arange(0, 128)
    n = tl.arange(0, 256)
    q = tl.load(a_ptr + r[:, None] * 128 + d[None, :])
    kt = tl.load(k_ptr + n[:, None] * 128 + d[None, :])
    p = tl.dot(q, tl.trans(kt), out_dtype=tl.float32)
    tl.store(o_ptr + pid * 256 + n, tl.sum(tl.maximum(p, 0.0), axis=0))
    w = tl.load(x_ptr + pid * 4096 + tl.arange(0, 4096))
    src = tle.dsa.alloc([4096], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    tle.dsa.to_buffer(w, space=tle.dsa.ascend.UB, bind_buffer=src)
    tl.store(o_ptr + 8192 + pid * 4096 + tl.arange(0, 4096), w)


@triton.jit
def dot_then_alloc_l1(a_ptr, k_ptr, x_ptr, o_ptr):
    """Same shape as dot_then_alloc but the TLE buffer lives in L1."""
    pid = tl.program_id(0)
    r = tl.arange(0, 16)
    d = tl.arange(0, 128)
    n = tl.arange(0, 256)
    q = tl.load(a_ptr + r[:, None] * 128 + d[None, :])
    kt = tl.load(k_ptr + n[:, None] * 128 + d[None, :])
    p = tl.dot(q, tl.trans(kt), out_dtype=tl.float32)
    tl.store(o_ptr + pid * 256 + n, tl.sum(tl.maximum(p, 0.0), axis=0))
    buf = tle.dsa.alloc([4096], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.L1)
    w = tl.load(x_ptr + pid * 4096 + tl.arange(0, 4096))
    tle.dsa.to_buffer(w, space=tle.dsa.ascend.L1, bind_buffer=buf)
    tl.store(o_ptr + 8192 + pid * 4096 + tl.arange(0, 4096), tle.dsa.to_tensor(buf))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        action="append",
        choices=["dot_only", "sort_only", "dot_sort", "dot_sort_sync",
                 "dot_alloc_only", "dot_alloc_l1"],
        help="run only the given variant(s); repeatable",
    )
    parser.add_argument("--verbose", action="store_true",
                        help="print the whole compiler message for failures")
    args = parser.parse_args()

    a = torch.randn(16 * 128, device="npu", dtype=torch.bfloat16)
    kk = torch.randn(256 * 128, device="npu", dtype=torch.bfloat16)
    x = torch.randn(20 * 4096, device="npu", dtype=torch.float32)
    o = torch.zeros(8192 + 20 * 4096, device="npu", dtype=torch.float32)

    launchers = {
        "dot_only": lambda: dot_only[(20,)](a, kk, o),
        "sort_only": lambda: sort_only[(20,)](x, o),
        "dot_sort": lambda: dot_then_sort[(20,)](a, kk, x, o, SYNC=False),
        "dot_sort_sync": lambda: dot_then_sort[(20,)](a, kk, x, o, SYNC=True),
        "dot_alloc_only": lambda: dot_then_alloc[(20,)](a, kk, x, o),
        "dot_alloc_l1": lambda: dot_then_alloc_l1[(20,)](a, kk, x, o),
    }
    order = args.variant or list(launchers)
    for name in order:
        t0 = time.time()
        try:
            launchers[name]()
            torch.npu.synchronize()
            print(f"OK   {name:15s} {time.time() - t0:6.1f}s", flush=True)
        except Exception as exc:  # noqa: BLE001 - the compiler message is the payload
            dt = time.time() - t0
            text = str(exc)
            if args.verbose:
                print(f"\n===== {name}: full compiler message =====\n{text}\n", flush=True)
            hits = [
                line
                for line in text.splitlines()
                if "Unknown PIPE" in line or "error:" in line or "overflow" in line
            ]
            print(f"FAIL {name:15s} {dt:6.1f}s  {hits[:2]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
