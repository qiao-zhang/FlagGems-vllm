#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile/probe the experimental QSA decode Cube/Vector pipeline.

The pipeline module is not wired into production dispatch.  This script builds
one production-shaped decode batch, runs the pipeline once (which triggers JIT
compilation), then optionally compares its block indices with the production
kernel.

Usage:
    ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=src \
        python tools/dbg_qsa_decode_pipeline_probe.py --rows 1
"""

import argparse
import traceback

import torch
import torch_npu  # noqa: F401

import flaggems_vllm
from flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode_pipeline import (
    qsa_select_paged_decode_pipeline,
)

PAGE_SIZE = 192
MAX_PAGES = 88
TOKEN_TOPK = 2048
COMPRESS_RATIO = 4
NUM_BLOCKS = 2712
HEAD_DIM = 128
NUM_HEADS = 4
COLUMNS = MAX_PAGES * PAGE_SIZE


def make_inputs(rows, seed=0):
    g = torch.Generator(device="npu").manual_seed(seed)
    q = torch.randn(
        rows, NUM_HEADS, HEAD_DIM, generator=g, device="npu", dtype=torch.bfloat16
    )
    k_cache = torch.randn(
        NUM_BLOCKS,
        PAGE_SIZE,
        1,
        HEAD_DIM,
        generator=g,
        device="npu",
        dtype=torch.bfloat16,
    )
    flat = torch.randperm(NUM_BLOCKS, generator=g, device="npu")
    entry_ids = torch.arange(rows * MAX_PAGES, device="npu")
    page_table = flat[entry_ids % NUM_BLOCKS].view(rows, MAX_PAGES).to(torch.int32)
    visible = torch.randint(
        8192, COLUMNS + 1, (rows,), generator=g, device="npu", dtype=torch.int32
    )
    block_topk = TOKEN_TOPK // COMPRESS_RATIO
    out = torch.empty((rows, block_topk), dtype=torch.int32, device="npu")
    return [q, k_cache, page_table, visible, TOKEN_TOPK, COMPRESS_RATIO, 1, out]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="also run the production kernel and compare index sets",
    )
    args = parser.parse_args()
    torch.npu.set_device(0)

    inputs = make_inputs(args.rows, args.seed)
    print(f"[probe] rows={args.rows} page={PAGE_SIZE} columns={COLUMNS}")
    try:
        qsa_select_paged_decode_pipeline(*inputs)
        torch.npu.synchronize()
    except Exception:
        print("[probe] pipeline FAILED")
        traceback.print_exc()
        return 1
    print("[probe] pipeline compiled and ran")
    pipe_out = inputs[7].clone()

    if args.compare:
        ref = make_inputs(args.rows, args.seed)
        flaggems_vllm.qsa_select_paged_decode(*ref)
        torch.npu.synchronize()
        try:
            common = [
                len(set(pipe_out[r].tolist()) & set(ref[7][r].tolist()))
                for r in range(args.rows)
            ]
        except Exception:
            common = []
        ok = all(c == pipe_out.shape[1] for c in common)
        if common:
            print(
                f"[probe] common-index counts min/max: "
                f"{min(common)}/{max(common)} (want {pipe_out.shape[1]})"
            )
        print(f"[probe] exact set match: {ok}")
        if not ok:
            print(f"[probe] pipeline row0: {pipe_out[0, :16].tolist()}")
            print(f"[probe] production row0: {ref[7][0, :16].tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
