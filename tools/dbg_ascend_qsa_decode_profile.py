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

"""Diagnose where qsa_select_paged_decode spends its time on Ascend.

Splits one operator call into its two stages — the paged score kernel and
the top-k selection — and reports both against the CANN lightning-indexer
baseline.  Diagnosis helper only: it lives outside the test suite and is
meant to be deleted once the tuning decisions are made.

Run from the repository root inside the Ascend container:

    PYTHONPATH=src python tools/dbg_ascend_qsa_decode_profile.py
    PYTHONPATH=src python tools/dbg_ascend_qsa_decode_profile.py --dtype int8
    PYTHONPATH=src python tools/dbg_ascend_qsa_decode_profile.py \
        --rows 1 8 64 65 128 255 256 512 --no-cann

The `route` column names the top-k backend the operator picks for that
shape, so the timing and the dispatch decision can be read off together.
"""

import argparse
import importlib
import os
import sys
from pathlib import Path

# `python tools/<script>.py` puts tools/ on sys.path, not the repo root or
# src/: add both so the benchmark baseline and the package import work.
_REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.append(str(_path))

import torch  # noqa: E402

import flaggems_vllm  # noqa: E402
from flaggems_vllm.runtime import torch_device_fn  # noqa: E402

# Production constants (Qwen3.8-Flash-Next-FP8-p32768d1024, Ascend layout).
HEAD_DIM = 128
NUM_HEADS = 4
TOKEN_TOPK = 2048
COMPRESS_RATIO = 4
PAGE_SIZE = 192
MAX_PAGES = 88
MIN_VISIBLE = 8192
NUM_BLOCKS_SHARED = 2712
NUM_BLOCKS_SMALL = 512

DEFAULT_ROWS = [1, 8, 32, 53, 56, 64, 65, 80, 96, 128, 192, 255, 256, 320, 512]


def _timing_fn():
    """Millisecond timer: the Ascend do_bench_npu when available."""
    try:
        from triton.backends.ascend.testing import do_bench_npu

        return lambda fn: do_bench_npu(fn)
    except Exception:
        pass
    import triton

    return lambda fn: triton.testing.do_bench(
        fn, warmup=25, rep=100, return_mode="median"
    )


def _op_module():
    return importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode"
    )


def _baseline():
    try:
        from benchmark.qsa_cann_ascend_baseline import (
            cann_qsa_select_paged_decode as baseline,
        )

        return baseline
    except Exception as exc:  # pragma: no cover - depends on the container
        print(f"# CANN baseline unavailable ({type(exc).__name__}: {exc})")
        return None


def make_inputs(rows, num_blocks, dtype, seed):
    device = flaggems_vllm.device
    page_size = PAGE_SIZE
    columns = MAX_PAGES * page_size
    block_topk = TOKEN_TOPK // COMPRESS_RATIO
    g = torch.Generator(device=device).manual_seed(seed)

    q = torch.randn(
        rows, NUM_HEADS, HEAD_DIM, generator=g, device=device, dtype=torch.bfloat16
    )
    k_cache = torch.randn(
        num_blocks, page_size, 1, HEAD_DIM, generator=g, device=device,
        dtype=torch.bfloat16,
    )
    scales = ()
    if dtype == torch.int8:
        q = (q * 32).round().clamp(-127, 127).to(torch.int8)
        k_cache = (k_cache * 32).round().clamp(-127, 127).to(torch.int8)
        q_scale = (
            torch.randn(rows, NUM_HEADS, generator=g, device=device).abs() * 0.01
            + 0.001
        ).to(torch.float16)
        k_scale = (
            torch.randn(num_blocks, page_size, 1, generator=g, device=device).abs()
            * 0.01
            + 0.001
        ).to(torch.float16)
        scales = (q_scale, k_scale)

    perm = torch.randperm(num_blocks, generator=g, device=device)
    entry_ids = torch.arange(rows * MAX_PAGES, device=device)
    page_table = (
        perm[entry_ids % num_blocks].view(rows, MAX_PAGES).to(torch.int32)
    )
    visible = torch.randint(
        MIN_VISIBLE, columns + 1, (rows,), generator=g, device=device,
        dtype=torch.int32,
    )
    out = torch.empty((rows, block_topk), dtype=torch.int32, device=device)
    return q, k_cache, page_table, visible, out, scales


_PROBE_CACHE: dict = {}


def _segmerge_probe_ok(ptk) -> bool:
    """Cache `_segmerge_probe()`: it compiles a probe kernel on first use."""
    if "ok" not in _PROBE_CACHE:
        try:
            _PROBE_CACHE["ok"] = bool(ptk._segmerge_probe())
        except Exception:
            _PROBE_CACHE["ok"] = False
    return _PROBE_CACHE["ok"]


def topk_route(mod, rows, columns, block_topk):
    """Mirror of _select_topk plus persistent_topk's route choice, on host."""
    mode = os.environ.get(mod._TLE_TOPK_ENV, "auto").lower()
    if (
        mod._TLE_TOPK_ENABLED
        and mode != "persistent"
        and rows < mod._TLE_TOPK_MAX_ROWS
        and columns not in mod._TLE_TOPK_BAD_VOCAB
        and mod._tle_topk_safe(columns)
    ):
        return "tle"
    ptk = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.persistent_topk"
    )
    if os.environ.get(ptk._SEGMERGE_ENV, "auto").lower() == "radix":
        return "radix"
    if not _segmerge_probe_ok(ptk):
        return "radix"
    usable = bool(ptk._PSEGMERGE_STATE["usable"])
    segs = (columns + ptk._SEGMERGE_SEG - 1) // ptk._SEGMERGE_SEG
    if usable and ptk._psegmerge_applicable(rows, columns, block_topk):
        return "psegmerge"
    if usable and ptk._psegmerge_half_applicable(rows, columns, block_topk):
        return "psegmerge-half"
    if block_topk == ptk._SEGMERGE_K and segs <= ptk._SEGMERGE_MAX_SEGS:
        return "segmerge"
    return "radix"


def profile_shape(bench, op, mod, baseline, rows, num_blocks, dtype, seed):
    device = flaggems_vllm.device
    q, k_cache, page_table, visible, out, scales = make_inputs(
        rows, num_blocks, dtype, seed
    )
    columns = page_table.shape[1] * k_cache.shape[1]
    block_topk = TOKEN_TOPK // COMPRESS_RATIO

    def call():
        op(
            q, k_cache, page_table, visible, TOKEN_TOPK, COMPRESS_RATIO, 1, out, *scales
        )

    total_ms = bench(call)

    # score alone: neutralize the top-k stage and re-time the operator
    orig_select = mod._select_topk
    try:
        mod._select_topk = lambda *a, **k: None
        score_ms = bench(call)
    finally:
        mod._select_topk = orig_select

    # top-k alone: run once to materialize logits, then time the stage
    call()
    torch_device_fn.synchronize()
    logits = mod._get_logits(rows, columns, q.device)
    topk_ms = bench(
        lambda: orig_select(
            logits, visible, out, rows, columns, block_topk, 1
        )
    )

    cann_ms = None
    if baseline is not None:
        try:
            cann_ms = bench(
                lambda: baseline(
                    q,
                    k_cache,
                    page_table,
                    visible,
                    TOKEN_TOPK,
                    COMPRESS_RATIO,
                    1,
                    out,
                    *scales,
                )
            )
        except Exception as exc:  # pragma: no cover - depends on the container
            print(f"# CANN baseline failed at rows={rows}: {exc}")

    route = topk_route(mod, rows, columns, block_topk)
    speedup = f"{cann_ms / total_ms:6.3f}" if cann_ms else "     -"
    share = f"{100.0 * topk_ms / total_ms:5.1f}%" if total_ms else "    -"
    print(
        f"{rows:5d} {num_blocks:6d} {route:15s} "
        f"{score_ms * 1e3:9.1f} {topk_ms * 1e3:9.1f} {total_ms * 1e3:9.1f} "
        f"{share:>7s} "
        + (f"{cann_ms * 1e3:9.1f} {speedup}" if cann_ms else f"{'':9s} {speedup}")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=["bf16", "int8"], default="bf16")
    parser.add_argument("--rows", type=int, nargs="+", default=DEFAULT_ROWS)
    parser.add_argument(
        "--blocks", type=int, nargs="+",
        default=[NUM_BLOCKS_SHARED, NUM_BLOCKS_SMALL],
    )
    parser.add_argument("--no-cann", action="store_true", help="skip the baseline")
    parser.add_argument(
        "--topk-backend",
        default=None,
        choices=["auto", "tle", "persistent"],
        help="pin FLAGGEMS_ASCEND_QSA_TOPK; unset keeps the shell value",
    )
    parser.add_argument(
        "--ptk-route",
        default=None,
        choices=["auto", "segmerge", "radix"],
        help="pin FLAGGEMS_ASCEND_PTK_PATH; unset keeps the shell value",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.topk_backend is not None:
        os.environ["FLAGGEMS_ASCEND_QSA_TOPK"] = args.topk_backend
    if args.ptk_route is not None:
        os.environ["FLAGGEMS_ASCEND_PTK_PATH"] = args.ptk_route
    topk_backend = os.environ.get("FLAGGEMS_ASCEND_QSA_TOPK", "auto")
    ptk_route = os.environ.get("FLAGGEMS_ASCEND_PTK_PATH", "auto")

    dtype = torch.int8 if args.dtype == "int8" else torch.bfloat16
    op = flaggems_vllm.qsa_select_paged_decode
    mod = _op_module()
    baseline = None if args.no_cann else _baseline()
    bench = _timing_fn()

    try:
        programs = mod._score_programs(torch_device_fn.current_device())
    except Exception:
        programs = "?"
    print(
        f"# qsa_select_paged_decode profile  device={flaggems_vllm.device} "
        f"dtype={args.dtype} tle_ok={mod._TLE_IMPORT_OK} "
        f"topk_backend={topk_backend} ptk_route={ptk_route} "
        f"score_programs={programs}"
    )
    header = (
        f"{'rows':>5s} {'blocks':>6s} {'route':15s} "
        f"{'score_us':>9s} {'topk_us':>9s} {'total_us':>9s} {'topk%':>7s} "
    )
    print(header + (f"{'cann_us':>9s} {'speedup':>7s}" if baseline else ""))

    with torch_device_fn.device(flaggems_vllm.device):
        for num_blocks in args.blocks:
            for rows in args.rows:
                profile_shape(
                    bench, op, mod, baseline, rows, num_blocks, dtype, args.seed
                )


if __name__ == "__main__":
    main()
