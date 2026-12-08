#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile/probe the experimental QSA TensorView score kernel."""

import argparse
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import torch_npu  # noqa: F401,E402

import flaggems_vllm  # noqa: E402
from flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode_tensorview import (  # noqa: E402
    qsa_select_paged_decode_tensorview,
)
from dbg_qsa_decode_pipeline_probe import make_inputs  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    torch.npu.set_device(0)
    inp = make_inputs(args.rows, args.seed)
    try:
        qsa_select_paged_decode_tensorview(*inp)
        torch.npu.synchronize()
    except Exception:
        print("[tv-probe] FAILED")
        traceback.print_exc()
        return 1
    print("[tv-probe] compiled and ran")
    if args.compare:
        ref = make_inputs(args.rows, args.seed)
        flaggems_vllm.qsa_select_paged_decode(*ref)
        torch.npu.synchronize()
        common = [
            len(set(inp[7][r].tolist()) & set(ref[7][r].tolist()))
            for r in range(args.rows)
        ]
        print(
            f"[tv-probe] common min/max={min(common)}/{max(common)} "
            f"want={inp[7].shape[1]} exact={all(c == inp[7].shape[1] for c in common)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
