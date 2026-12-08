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

import pytest
import torch

import flaggems_vllm

from . import accuracy_utils as utils
from . import conftest as cfg

pytestmark = pytest.mark.qsa_select_paged_decode

# Package-level binding picks up a vendor override when one is registered
# (e.g. runtime/backend/_ascend/ops/qsa_select_paged_decode.py on Ascend);
# on NVIDIA it resolves to the generic implementation.
qsa_select_paged_decode = flaggems_vllm.qsa_select_paged_decode

try:
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
        qsa_select_paged_decode as vllm_qsa_select_paged_decode,
    )

    _HAS_VLLM_QSA = True
except Exception:
    vllm_qsa_select_paged_decode = None
    _HAS_VLLM_QSA = False


device = flaggems_vllm.device
_device_module = getattr(torch, device, None)
_HAS_DEVICE = _device_module is not None and _device_module.is_available()
if not _HAS_DEVICE:
    _HAS_DEVICE = bool(flaggems_vllm.runtime.torch_device_fn.device_count())

# fp8_e4m3fn cast kernels are missing on some backends (torch_npu on 910B);
# fp8 cases run on NVIDIA only.
_FP8_OK = device == "cuda"

# Ascend top-k backends: TLE top_k_per_row_decode (preferred) and
# persistent_topk (fallback) — exercise both in the accuracy tests.
_TOPK_PATHS = ["tle", "persistent"] if device == "npu" else ["auto"]


def _force_topk_path(topk_path, monkeypatch):
    """Pin the Ascend op's top-k backend for one test case."""
    if topk_path == "auto":
        return
    # importlib, not "import ... as": the package __init__ re-exports the
    # *function* under the same name, and attribute-based imports bind the
    # function, not the module.
    import importlib

    _mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode"
    )

    if topk_path == "tle" and not _mod._TLE_TOPK_ENABLED:
        pytest.skip("TLE custom ops unavailable in this flagtree build")
    monkeypatch.setattr(_mod, "_TLE_TOPK_ENABLED", topk_path == "tle")


PAGE_SIZE = 16
HEAD_DIM = 128

# (num_requests, decode_query_len, num_heads, max_pages)
SHAPE_LIST = (
    [(4, 1, 4, 128)]
    if cfg.QUICK_MODE
    else [
        (1, 1, 4, 64),
        (4, 1, 4, 128),
        (16, 1, 4, 128),
        (16, 2, 4, 128),
        (8, 4, 4, 128),
        (8, 1, 8, 128),
        (80, 1, 4, 128),
        (64, 1, 4, 512),
        (8, 1, 4, 1024),
        (32, 1, 4, 2048),
    ]
)
# (token_topk, compress_ratio) — production-legal block_topk values are
# 512 and 2048 (vllm Qwen4Exp config validation)
TOPK_LIST = [(2048, 4)] if cfg.QUICK_MODE else [(2048, 4), (8192, 4)]


def make_inputs(
    num_requests,
    decode_query_len,
    num_heads,
    max_pages,
    token_topk,
    compress_ratio,
    dtype,
    seed,
    min_visible=None,
    max_visible=None,
    page_size=PAGE_SIZE,
    num_blocks=None,
):
    """Synthetic decode batch.

    ``num_blocks`` overrides the physical block-pool size directly (used by
    the fp8 production trace tests to model both the 2712-block shared pool
    and the 512-block small pool).  When omitted, ``page_size == 196``
    implies the 2712-block shared pool, and any other page_size gives every
    request private pages.
    """
    g = torch.Generator(device=device).manual_seed(seed)
    rows = num_requests * decode_query_len
    block_topk = token_topk // compress_ratio
    columns = max_pages * page_size
    if num_blocks is None:
        if page_size == 196:
            num_blocks = 2712
        else:
            num_blocks = num_requests * max_pages

    q = torch.randn(
        rows,
        num_heads,
        HEAD_DIM,
        generator=g,
        device=device,
        dtype=torch.bfloat16,
    )
    k_cache = torch.randn(
        num_blocks,
        page_size,
        1,
        HEAD_DIM,
        generator=g,
        device=device,
        dtype=torch.bfloat16,
    )
    scales = ()
    if dtype == torch.int8:
        # int8 variant (Ascend): quantized q/k with per-token-head fp16
        # dequant scales, per the CANN QuantLightningIndexer contract
        q = (q * 32).round().clamp(-127, 127).to(torch.int8)
        k_cache = (k_cache * 32).round().clamp(-127, 127).to(torch.int8)
        q_scale = (
            torch.randn(rows, num_heads, generator=g, device=device).abs() * 0.01
            + 0.001
        ).to(torch.float16)
        k_scale = (
            torch.randn(num_blocks, page_size, 1, generator=g, device=device).abs()
            * 0.01
            + 0.001
        ).to(torch.float16)
        scales = (q_scale, k_scale)
    elif dtype != torch.bfloat16:
        q = q.to(dtype)
        k_cache = k_cache.to(dtype)

    perm = torch.randperm(num_blocks, generator=g, device=device)
    entry_ids = torch.arange(num_requests * max_pages, device=device)
    page_table = (
        perm[entry_ids % num_blocks].view(num_requests, max_pages).to(torch.int32)
    )

    lo = min_visible if min_visible is not None else block_topk
    vis_req = torch.randint(
        lo,
        columns + 1,
        (num_requests,),
        generator=g,
        device=device,
        dtype=torch.int32,
    )
    visible_blocks = (
        vis_req.repeat_interleave(decode_query_len)
        + torch.arange(decode_query_len, device=device, dtype=torch.int32).repeat(
            num_requests
        )
    ).clamp_(max=columns)
    if max_visible is not None:
        visible_blocks = visible_blocks.clamp(max=max_visible)

    block_indices = torch.full((rows, block_topk), -1, dtype=torch.int32, device=device)
    return (
        q,
        k_cache,
        page_table,
        visible_blocks,
        token_topk,
        compress_ratio,
        decode_query_len,
        block_indices,
        *scales,
    )


@torch.no_grad()
def reference_scores(args):
    """fp32 golden scores [rows, columns]; -inf beyond each row's visibility.

    int8 inputs (10-tuple with q_scale/k_scale) score per the
    QuantLightningIndexer formula relu(qs*ks*dot); bf16/fp8 score the plain
    relu dot.  The uniform 1/sqrt(head_dim) divisor is omitted everywhere —
    it is a positive constant and cannot change the top-k selection.
    """
    (q, k_cache, page_table, visible_blocks, _, _, decode_query_len, _) = args[:8]
    q_scale = args[8] if len(args) > 8 else None
    k_scale = args[9] if len(args) > 8 else None
    rows, _, head_dim = q.shape
    page_size = k_cache.shape[1]
    columns = page_table.shape[1] * page_size

    k_flat = k_cache.view(k_cache.shape[0], page_size, head_dim)
    page_table = page_table.long()
    qf = q.float()
    scores = torch.empty(rows, columns, dtype=torch.float32, device=q.device)
    for r in range(rows):
        keys = k_flat[page_table[r // decode_query_len]]
        keys = keys.reshape(columns, head_dim).float()
        dots = keys @ qf[r].T  # [columns, heads]
        if q_scale is not None:
            ks = k_scale[page_table[r // decode_query_len]].reshape(columns)
            dots = dots * ks[:, None] * q_scale[r].float()[None, :]
        scores[r] = torch.relu(dots).sum(-1)
        scores[r, int(visible_blocks[r].item()) :] = float("-inf")
    return scores


def assert_structural(block_indices, visible_blocks):
    assert block_indices.dtype == torch.int32
    for r in range(block_indices.shape[0]):
        row = block_indices[r]
        vis = int(visible_blocks[r].item())
        assert int(row.min()) >= 0, f"row {r}: unwritten entry"
        assert int(row.max()) < vis, f"row {r}: index >= visible_blocks"
        assert row.unique().numel() == row.numel(), f"row {r}: duplicates"


def assert_score_capture(block_indices, scores, block_topk, min_ratio):
    """Semantic top-k check, robust to tie-breaking among equal scores.

    ``sum(scores[selected]) / sum(top-k scores)`` must be close to 1: any
    tie-broken selection among equal-scored columns captures the same total.
    """
    top_vals = torch.topk(scores, block_topk, dim=1).values.sum(-1)
    sel_vals = torch.gather(scores, 1, block_indices.long()).sum(-1)
    ratio = sel_vals / top_vals.clamp_min(1e-6)
    min_r = ratio.min().item()
    assert min_r >= min_ratio, (
        f"score capture ratio {min_r:.6f} < {min_ratio} "
        f"(worst row {ratio.argmin().item()})"
    )


# (shape, topk_cfg) pairs; combos whose column count is below block_topk
# are the underfilled case, covered by test_qsa_select_paged_decode_underfilled_rows
_ACCURACY_CASES = [
    (shape, topk_cfg)
    for shape in SHAPE_LIST
    for topk_cfg in TOPK_LIST
    if shape[3] * PAGE_SIZE >= topk_cfg[0] // topk_cfg[1]
]


# tools/ci_checks/check_operator_markers.py requires at least one function-level
# marker; the module-level `pytestmark` above already applies it to every case.
@pytest.mark.qsa_select_paged_decode
@pytest.mark.parametrize("topk_path", _TOPK_PATHS)
@pytest.mark.parametrize("shape, topk_cfg", _ACCURACY_CASES)
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_accuracy(shape, topk_cfg, topk_path, monkeypatch):
    _force_topk_path(topk_path, monkeypatch)
    num_requests, dql, num_heads, max_pages = shape
    token_topk, compress_ratio = topk_cfg
    block_topk = token_topk // compress_ratio
    args = make_inputs(
        num_requests,
        dql,
        num_heads,
        max_pages,
        token_topk,
        compress_ratio,
        torch.bfloat16,
        seed=hash((shape, topk_cfg)) % 10000,
    )
    qsa_select_paged_decode(*args)

    block_indices = args[-1]
    assert_structural(block_indices, args[3])
    scores = reference_scores(args)
    # bf16 tensor-core vs fp32 reference rounding may flip near-tied
    # boundary columns; the captured-score ratio absorbs those exchanges.
    assert_score_capture(block_indices, scores, block_topk, min_ratio=1 - 1e-4)


@pytest.mark.qsa_select_paged_decode
@pytest.mark.skipif(device != "npu", reason="Ascend grouped path")
def test_qsa_select_paged_decode_grouped_path(monkeypatch):
    """Page-192 / 9-group shape exercises the grouped score+select path.

    The production gate only enables it for wide batches, so lower the row
    threshold here to cover the same kernel with a cheap batch.
    """
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode"
    )
    if not mod._GROUPED_ENABLED:
        pytest.skip("TLE custom ops unavailable in this build")
    monkeypatch.setattr(mod, "_grouped_min_rows", lambda: 1)
    if mod._grouped_geometry(8, 16896, 192, 1, 512, False, True) is None:
        pytest.skip("grouped geometry unavailable in this build")
    calls = []
    real = mod._run_grouped_score_select

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(mod, "_run_grouped_score_select", counted)
    token_topk, compress_ratio = 2048, 4
    block_topk = token_topk // compress_ratio
    args = make_inputs(
        8,
        1,
        4,
        88,
        token_topk,
        compress_ratio,
        torch.bfloat16,
        seed=1234,
        page_size=192,
        num_blocks=2712,
    )
    qsa_select_paged_decode(*args)
    assert calls, "grouped path was not taken"
    assert_structural(args[-1], args[3])
    scores = reference_scores(args)
    assert_score_capture(args[-1], scores, block_topk, min_ratio=1 - 1e-4)


@pytest.mark.qsa_select_paged_decode
@pytest.mark.skipif(device != "npu", reason="Ascend grouped path")
def test_qsa_select_paged_decode_grouped_eight_groups(monkeypatch):
    """Page-192 / 80-page shape is the eight-group grouped geometry.

    The fused merge must include the 8th group only through got_b; passing its
    length as a third way double-counts it (this shape caught that bug when the
    row threshold dropped below 56).
    """
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode"
    )
    if not mod._GROUPED_ENABLED:
        pytest.skip("TLE custom ops unavailable in this build")
    # Exercise the grouped path regardless of the production row threshold.
    monkeypatch.setattr(mod, "_grouped_min_rows", lambda: 1)
    if mod._grouped_geometry(8, 15360, 192, 1, 512, False, True) is None:
        pytest.skip("eight-group geometry unavailable in this build")
    calls = []
    real = mod._run_grouped_score_select

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(mod, "_run_grouped_score_select", counted)
    token_topk, compress_ratio = 2048, 4
    block_topk = token_topk // compress_ratio
    args = make_inputs(
        8,
        1,
        4,
        80,
        token_topk,
        compress_ratio,
        torch.bfloat16,
        seed=4321,
        page_size=192,
        num_blocks=512,
    )
    qsa_select_paged_decode(*args)
    assert calls, "grouped path was not taken"
    assert_structural(args[-1], args[3])
    scores = reference_scores(args)
    assert_score_capture(args[-1], scores, block_topk, min_ratio=1 - 1e-4)


@pytest.mark.qsa_select_paged_decode
@pytest.mark.skipif(device != "npu", reason="Ascend grouped path")
def test_qsa_select_paged_decode_grouped_three_lanes(monkeypatch):
    """Small grouped batches can use three group lanes when they fill a wave.

    After BLOCK_N=192 the three-lane band is 48..79 rows (64 measured -6% vs
    two); rows=32 stays at two.  Run a 64-row shape through the grouped path
    and check the selection.
    """
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode"
    )
    if not mod._GROUPED_ENABLED:
        pytest.skip("TLE custom ops unavailable in this build")
    assert mod._grouped_gsplit(64, 20) == 3
    assert mod._grouped_gsplit(32, 20) == 2
    token_topk, compress_ratio = 2048, 4
    block_topk = token_topk // compress_ratio
    args = make_inputs(
        64,
        1,
        4,
        88,
        token_topk,
        compress_ratio,
        torch.bfloat16,
        seed=1357,
        page_size=192,
        num_blocks=2712,
    )
    qsa_select_paged_decode(*args)
    assert_structural(args[-1], args[3])
    scores = reference_scores(args)
    assert_score_capture(args[-1], scores, block_topk, min_ratio=1 - 1e-4)


@pytest.mark.skipif(device != "npu", reason="Ascend routing rule")
@pytest.mark.parametrize(
    "columns,safe",
    [
        (14336, True),
        (14337, False),
        (15360, False),
        (16384, False),
        (16385, True),
        (16896, True),
        (20480, True),
        (28672, True),
        (28673, False),
        (32768, False),
        (32769, False),
    ],
)
def test_tle_topk_safe_geometry(columns, safe):
    """Eight seg-sort segments overflow the shared merge's way count."""
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode"
    )
    assert mod._tle_topk_safe(columns) is safe


@pytest.mark.parametrize(
    "shape",
    (
        [(4, 1, 4, 128)]
        if cfg.QUICK_MODE
        else [
            (4, 1, 4, 128),
            (16, 2, 4, 128),
            (80, 1, 4, 128),
        ]
    ),
)
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_strict_sets(shape):
    """Exact index-set equality, with min_visible=2K so the selection
    boundary stays far above the exact-zero score ties."""
    num_requests, dql, num_heads, max_pages = shape
    args = make_inputs(
        num_requests,
        dql,
        num_heads,
        max_pages,
        2048,
        4,
        torch.bfloat16,
        seed=hash(shape) % 10000,
        min_visible=1024,
    )
    qsa_select_paged_decode(*args)

    block_indices = args[-1]
    assert_structural(block_indices, args[3])
    scores = reference_scores(args)
    ref_idx = torch.topk(scores, 512, dim=1).indices
    res_sorted = torch.sort(block_indices.long(), dim=1).values
    ref_sorted = torch.sort(ref_idx, dim=1).values
    utils.gems_assert_equal(
        utils.to_reference(res_sorted), utils.to_reference(ref_sorted)
    )


@pytest.mark.parametrize("shape", SHAPE_LIST)
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(not _FP8_OK, reason="fp8 cast unsupported on this backend")
def test_qsa_select_paged_decode_accuracy_fp8(shape):
    num_requests, dql, num_heads, max_pages = shape
    token_topk, compress_ratio = 2048, 4
    block_topk = token_topk // compress_ratio
    args = make_inputs(
        num_requests,
        dql,
        num_heads,
        max_pages,
        token_topk,
        compress_ratio,
        torch.float8_e4m3fn,
        seed=hash(shape) % 10000,
    )
    qsa_select_paged_decode(*args)

    block_indices = args[-1]
    assert_structural(block_indices, args[3])
    # e4m3 quantization noise flips near-tied scores more often than bf16.
    assert_score_capture(
        block_indices, reference_scores(args), block_topk, min_ratio=0.99
    )


# int8 (with dequant scales) is the Ascend stand-in for fp8: fp8 cast
# kernels are missing on torch_npu/910B, so the int8 variant runs there.
_INT8_OK = device == "npu"


@pytest.mark.parametrize(
    "shape",
    (
        [(4, 1, 4, 128)]
        if cfg.QUICK_MODE
        else [
            (4, 1, 4, 128),
            (16, 2, 4, 128),
            (80, 1, 4, 128),
            (32, 1, 4, 512),
        ]
    ),
)
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(not _INT8_OK, reason="int8 variant is Ascend-only")
@pytest.mark.parametrize("topk_path", _TOPK_PATHS)
def test_qsa_select_paged_decode_accuracy_int8(shape, topk_path, monkeypatch):
    _force_topk_path(topk_path, monkeypatch)
    num_requests, dql, num_heads, max_pages = shape
    token_topk, compress_ratio = 2048, 4
    block_topk = token_topk // compress_ratio
    args = make_inputs(
        num_requests,
        dql,
        num_heads,
        max_pages,
        token_topk,
        compress_ratio,
        torch.int8,
        seed=hash(shape) % 10000,
    )
    qsa_select_paged_decode(*args)

    block_indices = args[7]
    assert_structural(block_indices, args[3])
    # int8 dots are exact in fp32; fp16 scale rounding may flip near-tied
    # boundary columns, absorbed by the captured-score ratio.
    assert_score_capture(
        block_indices, reference_scores(args), block_topk, min_ratio=0.99
    )


@pytest.mark.parametrize(
    "shape",
    (
        [(4, 1, 4, 128)]
        if cfg.QUICK_MODE
        else [
            (4, 1, 4, 128),
            (16, 2, 4, 128),
            (80, 1, 4, 128),
        ]
    ),
)
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
@pytest.mark.skipif(not _INT8_OK, reason="int8 variant is Ascend-only")
def test_qsa_select_paged_decode_strict_sets_int8(shape):
    """Exact index-set equality for int8 (dots are integer-exact in fp32)."""
    num_requests, dql, num_heads, max_pages = shape
    args = make_inputs(
        num_requests,
        dql,
        num_heads,
        max_pages,
        2048,
        4,
        torch.int8,
        seed=hash(shape) % 10000,
        min_visible=1024,
    )
    qsa_select_paged_decode(*args)

    block_indices = args[7]
    assert_structural(block_indices, args[3])
    scores = reference_scores(args)
    ref_idx = torch.topk(scores, 512, dim=1).indices
    res_sorted = torch.sort(block_indices.long(), dim=1).values
    ref_sorted = torch.sort(ref_idx, dim=1).values
    utils.gems_assert_equal(
        utils.to_reference(res_sorted), utils.to_reference(ref_sorted)
    )


@pytest.mark.parametrize("num_blocks", (1, 2, 3))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.int8))
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_page_tail(num_blocks, dtype):
    """Interior-page K tile (no mask) must not change the selection.

    ``num_blocks`` of 2-3 keeps the page table on/near the last physical page,
    so the unmasked interior K tile and the masked last-page path both run;
    ``num_blocks=1`` disables the unmasked path via the host guard.  Repeated
    physical pages create exact score ties, so the check is the tie-robust
    capture ratio rather than exact index-set equality.
    """
    args = make_inputs(
        8,
        1,
        4,
        88,
        2048,
        4,
        dtype,
        seed=101,
        min_visible=1024,
        page_size=192,
        num_blocks=num_blocks,
    )
    qsa_select_paged_decode(*args)

    block_indices = args[7]
    assert_structural(block_indices, args[3])
    scores = reference_scores(args)
    assert_score_capture(block_indices, scores, 512, min_ratio=1 - 1e-4)


@pytest.mark.parametrize("num_blocks", (2, 3, 8))
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_small_page_cache(num_blocks):
    """Caches with fewer pages than one K tile spans stay in bounds.

    page_size=16 with BLOCK_N=128 spans eight pages, so a two-page cache can
    only take the masked K-tile path.  Repeated physical pages create exact
    ties, hence the tie-robust capture ratio.
    """
    args = make_inputs(
        8,
        1,
        4,
        128,
        2048,
        4,
        torch.bfloat16,
        seed=303,
        min_visible=1024,
        page_size=16,
        num_blocks=num_blocks,
    )
    qsa_select_paged_decode(*args)
    block_indices = args[7]
    assert_structural(block_indices, args[3])
    assert_score_capture(block_indices, reference_scores(args), 512, min_ratio=1 - 1e-4)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_eight_segment_width():
    """columns=15360 is eight 2048-wide segments; the shared seg-sort merge
    drops part of the last way, so this width must ride persistent_topk."""
    args = make_inputs(
        8,
        1,
        4,
        80,
        2048,
        4,
        torch.bfloat16,
        seed=406,
        min_visible=4096,
        page_size=192,
        num_blocks=640,
    )
    qsa_select_paged_decode(*args)
    block_indices = args[7]
    assert_structural(block_indices, args[3])
    assert_score_capture(block_indices, reference_scores(args), 512, min_ratio=1 - 1e-4)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_multi_tile_page():
    """page_size=384 needs two 256-row tiles per page; both stay in bounds."""
    args = make_inputs(
        8,
        1,
        4,
        16,
        2048,
        4,
        torch.bfloat16,
        seed=404,
        min_visible=1024,
        page_size=384,
        num_blocks=64,
    )
    qsa_select_paged_decode(*args)
    block_indices = args[7]
    assert_structural(block_indices, args[3])
    assert_score_capture(block_indices, reference_scores(args), 512, min_ratio=1 - 1e-4)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_large_pool_masked_load():
    """Pools past the fast-path cutoff take the masked 192-row K load."""
    args = make_inputs(
        8,
        1,
        4,
        128,
        2048,
        4,
        torch.bfloat16,
        seed=407,
        min_visible=1024,
        page_size=16,
        num_blocks=8300,  # > _INTERIOR_UNMASKED_MAX_PAGES, ~34 MiB at page 16
    )
    qsa_select_paged_decode(*args)
    block_indices = args[7]
    assert_structural(block_indices, args[3])
    assert_score_capture(block_indices, reference_scores(args), 512, min_ratio=1 - 1e-4)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_strided_cache():
    """A page-major cache view must score the same as the dense layout."""
    args = make_inputs(
        8,
        1,
        4,
        16,
        2048,
        4,
        torch.bfloat16,
        seed=405,
        min_visible=1024,
        page_size=192,
        num_blocks=64,
    )
    dense = args[1]
    strided = dense.permute(1, 0, 2, 3).contiguous().permute(1, 0, 2, 3)
    assert tuple(strided.shape) == tuple(dense.shape)
    assert not strided.is_contiguous()

    out_dense = torch.full_like(args[7], -1)
    out_strided = torch.full_like(args[7], -1)
    dense_args = list(args)
    dense_args[1] = dense
    dense_args[7] = out_dense
    strided_args = list(args)
    strided_args[1] = strided
    strided_args[7] = out_strided

    qsa_select_paged_decode(*dense_args)
    qsa_select_paged_decode(*strided_args)
    utils.gems_assert_equal(
        utils.to_reference(torch.sort(out_dense.long(), dim=1).values),
        utils.to_reference(torch.sort(out_strided.long(), dim=1).values),
    )


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_page_split_grid(monkeypatch):
    """Page lanes may only change the schedule, never the selection.

    With 32 rows the 20-core grid runs 4 page lanes per row while the 40-core
    grid collapses to one lane; both must return the same indices.
    """
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode"
    )
    base = list(
        make_inputs(
            32,
            1,
            4,
            88,
            2048,
            4,
            torch.bfloat16,
            seed=202,
            min_visible=1024,
            page_size=192,
            num_blocks=2712,
        )
    )
    results = []
    last_args = None
    for cores in (20, 40):
        monkeypatch.setattr(mod, "_score_programs", lambda _idx, c=cores: c)
        args = list(base)
        args[7] = torch.full_like(base[7], -1)
        qsa_select_paged_decode(*args)
        results.append(torch.sort(args[7].long(), dim=1).values.cpu())
        last_args = args

    utils.gems_assert_equal(
        utils.to_reference(results[0]), utils.to_reference(results[1])
    )
    scores = reference_scores(last_args)
    assert_score_capture(last_args[7], scores, 512, min_ratio=1 - 1e-4)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_underfilled_rows():
    # Production short-context case (vllm reference semantics): rows whose
    # visible column count is below block_topk must select ALL visible
    # columns and pad the remaining slots with -1 (the real caller hands us
    # an uninitialized output buffer).
    args = list(
        make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=7, max_visible=200)
    )
    args[-1] = torch.empty_like(args[-1])  # uninitialized, like vllm
    qsa_select_paged_decode(*args)

    block_indices, visible_blocks = args[-1], args[3]
    for r in range(block_indices.shape[0]):
        v = int(visible_blocks[r].item())
        assert v < 512
        row = block_indices[r]
        sel = row[row >= 0]
        assert sel.numel() == v, f"row {r}: {sel.numel()} != visible {v}"
        expected = torch.arange(v, device=device, dtype=torch.int64)
        utils.gems_assert_equal(
            utils.to_reference(torch.sort(sel.long()).values),
            utils.to_reference(expected),
        )
        assert int(row[v:].min().item()) == -1, f"row {r}: padding != -1"


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_all_columns_selected():
    # columns (16 pages * 16) = 256 <= block_topk 512: every visible column is
    # selected, so the operator takes the score/top-k-free path and must still
    # produce [0, visible) + -1 padding.
    args = list(
        make_inputs(
            4,
            1,
            4,
            16,
            2048,
            4,
            torch.bfloat16,
            seed=23,
            min_visible=1,
            max_visible=16 * PAGE_SIZE,
        )
    )
    assert args[2].shape[1] * args[1].shape[1] <= 512
    args[-1] = torch.empty_like(args[-1])  # uninitialized, like vllm
    qsa_select_paged_decode(*args)

    block_indices, visible_blocks = args[-1], args[3]
    for r in range(block_indices.shape[0]):
        v = int(visible_blocks[r].item())
        row = block_indices[r]
        sel = row[row >= 0]
        assert sel.numel() == v, f"row {r}: {sel.numel()} != visible {v}"
        expected = torch.arange(v, device=device, dtype=torch.int64)
        utils.gems_assert_equal(
            utils.to_reference(torch.sort(sel.long()).values),
            utils.to_reference(expected),
        )
        assert int(row[v:].min().item()) == -1, f"row {r}: padding != -1"


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_mixed_fill_rows():
    args = list(make_inputs(16, 1, 4, 128, 2048, 4, torch.bfloat16, seed=11))
    visible_blocks = args[3].clone()
    visible_blocks[::2] = torch.randint(1, 512, (8,), device=device, dtype=torch.int32)
    args[3] = visible_blocks
    args[-1] = torch.empty_like(args[-1])
    qsa_select_paged_decode(*args)

    block_indices = args[-1]
    scores = reference_scores(args)
    for r in range(16):
        v = int(visible_blocks[r].item())
        row = block_indices[r]
        sel = row[row >= 0]
        assert sel.numel() == min(v, 512)
        assert int(row[min(v, 512) :].min().item()) == -1 if v < 512 else True
        if v < 512:
            expected = torch.arange(v, device=device, dtype=torch.int64)
            utils.gems_assert_equal(
                utils.to_reference(torch.sort(sel.long()).values),
                utils.to_reference(expected),
            )
        else:
            # normal row: captured-score ratio against the fp32 reference
            top_sum = torch.topk(scores[r], 512).values.sum()
            sel_sum = scores[r][sel.long()].sum()
            assert (sel_sum / top_sum).item() >= 1 - 1e-4


# Production scenarios captured from Qwen3.8-Flash-Next serving runs
# (page_size=16 geometry, columns 512~8448; complementary to the fp8 table
# below).  (num_requests, max_pages, min_visible, page_size)
QSA_DECODE_SCENARIOS = [
    # columns=512; many rows under-filled (visible < 512)
    (1, 32, 256, 16),
    (19, 32, 256, 16),
    (30, 32, 256, 16),
    (48, 32, 256, 16),
    (63, 32, 256, 16),
    # columns=1280
    (1, 80, 1024, 16),
    (6, 80, 1024, 16),
    (10, 80, 1024, 16),
    (61, 80, 1024, 16),
    # columns=4352
    (1, 272, 4096, 16),
    (2, 272, 4096, 16),
    (5, 272, 4096, 16),
    (7, 272, 4096, 16),
    (10, 272, 4096, 16),
    (19, 272, 4096, 16),
    (30, 272, 4096, 16),
    (48, 272, 4096, 16),
    (61, 272, 4096, 16),
    (63, 272, 4096, 16),
    # columns=8448
    (1, 528, 8192, 16),
    (2, 528, 8192, 16),
    (3, 528, 8192, 16),
    (4, 528, 8192, 16),
    (5, 528, 8192, 16),
    (6, 528, 8192, 16),
    (7, 528, 8192, 16),
]
# Qwen3.8-Flash-Next-FP8-p32768d1024 production trace.  Every shape shares
# page_size=196, max_pages=88 (=> columns=17248), heads=4, head_dim=128,
# token_topk=2048, compress_ratio=4 (=> block_topk=512) and dql=1.  Only
# (num_requests, num_blocks) varies across two physical block-pool layouts:
# a shared pool of 2712 blocks and a small pool of 512 blocks.
#
# This table is a superset of the benchmark/test_qsa_select_paged_decode.py
# scenario table (it exercises every shape the benchmark covers, plus
# additional row counts from the trace).  It is NOT the full 149-shape
# trace: low-row shapes are sampled here, and the full trace remains in
# the source data file.
# (num_requests, num_blocks, max_pages, min_visible, page_size)
QSA_DECODE_SCENARIOS_FP8 = [
    # --- 2712-block shared pool: benchmark row sweep + the 104 point ---
    (1, 2712, 88, 8192, 196),
    (2, 2712, 88, 8192, 196),
    (4, 2712, 88, 8192, 196),
    (8, 2712, 88, 8192, 196),
    (16, 2712, 88, 8192, 196),
    (24, 2712, 88, 8192, 196),
    (32, 2712, 88, 8192, 196),
    (40, 2712, 88, 8192, 196),
    (48, 2712, 88, 8192, 196),
    (53, 2712, 88, 8192, 196),
    (56, 2712, 88, 8192, 196),
    (64, 2712, 88, 8192, 196),
    (96, 2712, 88, 8192, 196),
    (104, 2712, 88, 8192, 196),
    (128, 2712, 88, 8192, 196),
    (168, 2712, 88, 8192, 196),
    (256, 2712, 88, 8192, 196),
    (320, 2712, 88, 8192, 196),
    (451, 2712, 88, 8192, 196),
    (512, 2712, 88, 8192, 196),
    # --- 512-block small pool: matches the benchmark's small-pool layout ---
    (1, 512, 88, 8192, 196),
    (32, 512, 88, 8192, 196),
    (128, 512, 88, 8192, 196),
    (256, 512, 88, 8192, 196),
    (480, 512, 88, 8192, 196),
    (512, 512, 88, 8192, 196),
]


# (scen, dtype) pairs over both production tables: the page_size=16 table
# runs both dtypes, the fp8-trace table runs fp8 only.  fp8 cases need a
# backend with fp8 cast kernels (NVIDIA); the int8 variant (with scales)
# covers the Ascend stand-in for fp8 on the page_size=16 table.
_PRODUCTION_DTYPES = (
    [torch.bfloat16]
    if cfg.QUICK_MODE or not _FP8_OK
    else [torch.bfloat16, torch.float8_e4m3fn]
)
if _INT8_OK and not cfg.QUICK_MODE:
    _PRODUCTION_DTYPES.append(torch.int8)
_PRODUCTION_CASES = [
    (scen, dtype) for scen in QSA_DECODE_SCENARIOS for dtype in _PRODUCTION_DTYPES
] + [(scen, torch.float8_e4m3fn) for scen in QSA_DECODE_SCENARIOS_FP8 if _FP8_OK]


@pytest.mark.parametrize(
    "scen, dtype",
    [((1, 32, 256, 16), torch.bfloat16)] if cfg.QUICK_MODE else _PRODUCTION_CASES,
)
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_production_shapes(scen, dtype):
    """Every production scenario must satisfy the per-row contract."""
    if len(scen) == 5:
        num_requests, num_blocks, max_pages, min_visible, page_size = scen
    else:
        num_requests, max_pages, min_visible, page_size = scen
        num_blocks = None
    token_topk, compress_ratio = 2048, 4
    block_topk = token_topk // compress_ratio
    args = make_inputs(
        num_requests,
        1,
        4,
        max_pages,
        token_topk,
        compress_ratio,
        dtype,
        seed=hash(scen) % 10000,
        min_visible=min_visible,
        page_size=page_size,
        num_blocks=num_blocks,
    )
    qsa_select_paged_decode(*args)

    block_indices, visible_blocks = args[7], args[3]
    scores = reference_scores(args)
    min_ratio = 0.99 if dtype != torch.bfloat16 else 1 - 1e-4
    _check_production_rows(block_indices, visible_blocks, scores, block_topk, min_ratio)


def _check_production_rows(
    block_indices, visible_blocks, scores, block_topk, min_ratio
):
    """Per-row contract shared by the production scenario tests."""
    for r in range(block_indices.shape[0]):
        v = int(visible_blocks[r].item())
        row = block_indices[r]
        sel = row[row >= 0]
        assert sel.numel() == min(v, block_topk), f"row {r}: count"
        if sel.numel():
            assert int(sel.min()) >= 0 and int(sel.max()) < v, f"row {r}: range"
            assert sel.unique().numel() == sel.numel(), f"row {r}: duplicates"
        if v < block_topk:
            assert int(row[v:].min().item()) == -1, f"row {r}: padding"
            expected = torch.arange(v, device=device, dtype=torch.int64)
            utils.gems_assert_equal(
                utils.to_reference(torch.sort(sel.long()).values),
                utils.to_reference(expected),
            )
        else:
            top_sum = torch.topk(scores[r], block_topk).values.sum()
            sel_sum = scores[r][sel.long()].sum()
            ratio = (sel_sum / top_sum.clamp_min(1e-6)).item()
            assert ratio >= min_ratio, f"row {r}: capture {ratio:.6f}"


@pytest.mark.parametrize(
    "shape",
    (
        [(4, 1, 4, 128)]
        if cfg.QUICK_MODE
        else [
            (4, 1, 4, 128),
            (16, 2, 4, 128),
            (80, 1, 4, 128),
        ]
    ),
)
# The vllm baseline is an NVIDIA Triton kernel whose ``tl.arange`` bound is not
# constexpr; FlagTree on Ascend rejects that, so the comparison is CUDA-only.
# Ascend selection is still checked against the fp32 reference scores above.
@pytest.mark.skipif(
    (not _HAS_DEVICE) or (not _HAS_VLLM_QSA) or device != "cuda",
    reason="requires a CUDA accelerator and the vllm Triton baseline",
)
def test_qsa_select_paged_decode_vs_vllm(shape):
    num_requests, dql, num_heads, max_pages = shape
    args = make_inputs(
        num_requests,
        dql,
        num_heads,
        max_pages,
        2048,
        4,
        torch.bfloat16,
        seed=hash(shape) % 10000,
    )
    qsa_select_paged_decode(*args)

    vllm_args = list(args)
    vllm_args[-1] = torch.full_like(args[-1], -1)
    vllm_qsa_select_paged_decode(*vllm_args)

    # Two independent top-k implementations may break equal-score ties
    # differently near the selection boundary, so raw index-set equality is
    # too strict.  Validate instead:
    #   1. Each side captures (almost) the full fp32 top-K score sum, i.e.
    #      it really is a top-K selection;
    #   2. The two captured score sums agree, i.e. any index-set difference
    #      is confined to a genuine equal-score tie.
    scores = reference_scores(args)
    top_sum = torch.topk(scores, 512, dim=1).values.sum(-1)

    res_sel = args[-1].long()
    ref_sel = vllm_args[-1].long()
    res_capture = torch.gather(scores, 1, res_sel).sum(-1)
    ref_capture = torch.gather(scores, 1, ref_sel).sum(-1)

    for name, capture in (("flaggems", res_capture), ("vllm", ref_capture)):
        ratio = (capture / top_sum.clamp_min(1e-6)).min().item()
        assert ratio >= 0.999, (
            f"{name} captured-score ratio {ratio:.6f} < 0.999 "
            f"for shape {shape}: not a real top-K selection"
        )

    torch.testing.assert_close(
        res_capture,
        ref_capture,
        rtol=1e-3,
        atol=1e-2,
        msg=f"captured-score mismatch between flaggems and vllm for {shape}",
    )


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_unsupported_dtype():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    args[0] = args[0].to(torch.float16)
    args[1] = args[1].to(torch.float16)
    with pytest.raises(NotImplementedError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_unsupported_block_topk():
    # token_topk // compress_ratio = 8192 exceeds the supported maximum 4096
    args = make_inputs(4, 1, 4, 512, 32768, 4, torch.bfloat16, seed=0)
    with pytest.raises(NotImplementedError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_bad_output_shape():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    args[-1] = torch.full((4, 256), -1, dtype=torch.int32, device=device)
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_one_sided_scale():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    args.append(torch.ones((4, 4), dtype=torch.float16, device=device))
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_head_dim_mismatch():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    args[1] = args[1][..., :64].contiguous()
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_output_row_stride():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    wide = torch.full((4, 1024), -1, dtype=torch.int32, device=device)
    args[7] = wide[:, :512]
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_qsa_select_paged_decode_cross_device_operand():
    args = list(make_inputs(4, 1, 4, 128, 2048, 4, torch.bfloat16, seed=0))
    args[1] = args[1].cpu()
    with pytest.raises(ValueError):
        qsa_select_paged_decode(*args)


def _decode_backend_module():
    import importlib

    return importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode"
    )


@pytest.mark.skipif(not (_HAS_DEVICE and device == "npu"), reason="Ascend NPU required")
def test_ascend_decode_grouped_workspace_dtype():
    mod = _decode_backend_module()
    dev = torch.empty(1, device=device).device
    ws = mod._get_grouped_ws(dev, 8, 4, 2048, 9)
    assert ws.dtype == mod._GROUPED_WS_DTYPE
    if ws.dtype == torch.float32:
        # 1 + 2^-8 is not representable in bf16; the fp32 workspace must keep it.
        ws[0] = 1 + 1 / 256
        assert float(ws[0]) == 1 + 1 / 256


@pytest.mark.skipif(not (_HAS_DEVICE and device == "npu"), reason="Ascend NPU required")
def test_ascend_decode_scratch_cache_bounded(monkeypatch):
    mod = _decode_backend_module()
    dev = torch.empty(1, device=device).device
    monkeypatch.setattr(mod, "_GROUPED_WS_DTYPE", torch.float32)
    budget = 64 * 1024 * 1024
    monkeypatch.setattr(mod, "_SCRATCH_BUDGET_BYTES", budget)
    mod._scratch_reset()
    try:
        for rows in (8, 16, 64, 128, 512, 1024):
            mod._get_grouped_ws(dev, rows, 4, 2048, 9)
            mod._get_grouped_props(dev, rows, 11, 512)
        stats = mod._scratch_stats()
        assert stats["bytes"] <= budget
        assert stats["entries"] <= 8
        # Same acquisition order as _run_grouped_score_select, all pinned:
        # the budget must still hold and the uncached buffers must be usable.
        ws = mod._get_grouped_ws(dev, 128, 4, 2048, 9)
        ws[0] = 5.0
        assert float(ws[0]) == 5.0
        held = {mod._grouped_ws_key(dev, 128, 4, 2048, 9)}
        props = mod._get_grouped_props(dev, 128, 11, 512, protect=held)
        held.add(mod._grouped_props_key(dev, 128, 11, 512))
        got = mod._get_grouped_got(dev, 128, protect=held)
        held.add(mod._grouped_got_key(dev, 128))
        starts = mod._get_row_starts(dev, 128, protect=held)
        assert mod._scratch_stats()["bytes"] <= budget
        props[0, 0, 0] = 7.0
        got[0, 0] = 3
        starts[0] = 1
        assert float(props[0, 0, 0]) == 7.0
        assert int(got[0, 0]) == 3 and int(starts[0]) == 1
        # A new batch size in the same 64-row bucket reuses the allocation.
        a = mod._get_grouped_ws(dev, 100, 4, 2048, 9)
        b = mod._get_grouped_ws(dev, 120, 4, 2048, 9)
        assert a.data_ptr() == b.data_ptr()
        # Budget exactly one workspace: the pinned sequence must keep the
        # workspace cached, leave the later buffers uncached, and stay in budget.
        mod._scratch_reset()
        exact = 128 * 9 * 4 * 2048 * 4
        monkeypatch.setattr(mod, "_SCRATCH_BUDGET_BYTES", exact)
        ws = mod._get_grouped_ws(dev, 128, 4, 2048, 9)
        held = {mod._grouped_ws_key(dev, 128, 4, 2048, 9)}
        props = mod._get_grouped_props(dev, 128, 11, 512, protect=held)
        got = mod._get_grouped_got(dev, 128, protect=held)
        starts = mod._get_row_starts(dev, 128, protect=held)
        assert mod._scratch_stats()["bytes"] <= exact
        assert mod._scratch_stats()["entries"] == 1
        assert mod._get_grouped_ws(dev, 128, 4, 2048, 9).data_ptr() == ws.data_ptr()
        props[0, 0, 0] = 2.5
        assert float(props[0, 0, 0]) == 2.5
    finally:
        mod._scratch_reset()


@pytest.mark.skipif(
    not (_HAS_DEVICE and device == "npu" and hasattr(torch, "npu")),
    reason="Ascend NPU required",
)
@pytest.mark.parametrize(
    "rows,max_pages,grouped",
    [(16, 128, False), (8, 88, True)],
    ids=["per-page", "grouped"],
)
def test_ascend_decode_two_streams_do_not_share_scratch(
    monkeypatch, rows, max_pages, grouped
):
    if not hasattr(torch.npu, "Stream"):
        pytest.skip("torch.npu.Stream unavailable")
    mod = _decode_backend_module()
    page_size = 192 if grouped else PAGE_SIZE
    args1 = make_inputs(
        rows,
        1,
        4,
        max_pages,
        2048,
        4,
        torch.bfloat16,
        seed=11,
        page_size=page_size,
    )
    args2 = make_inputs(
        rows,
        1,
        4,
        max_pages,
        2048,
        4,
        torch.bfloat16,
        seed=12,
        page_size=page_size,
    )
    # Derive the geometry from the tensors the operator will actually see.
    actual_page = args1[1].shape[1]
    columns = args1[2].shape[1] * actual_page
    geometry = mod._grouped_geometry(rows, columns, actual_page, 1, 512, False, True)
    if grouped and geometry is None:
        pytest.skip("grouped path unavailable on this build")
    calls = []
    original = mod._run_grouped_score_select

    def counted(*a, **k):
        calls.append(1)
        return original(*a, **k)

    monkeypatch.setattr(mod, "_run_grouped_score_select", counted)
    qsa_select_paged_decode(*args1)
    qsa_select_paged_decode(*args2)
    torch.npu.synchronize()
    expected1 = args1[7].clone()
    expected2 = args2[7].clone()
    # Judge the concurrent phase, not the warmup: a compile fallback after
    # warmup must not be able to satisfy the route assertion.
    calls.clear()
    s1, s2 = torch.npu.Stream(), torch.npu.Stream()
    for round_index in range(3):
        # The reset must be ordered on the stream that writes the output.
        with torch.npu.stream(s1):
            args1[7].fill_(-1)
            qsa_select_paged_decode(*args1)
        with torch.npu.stream(s2):
            args2[7].fill_(-1)
            qsa_select_paged_decode(*args2)
        torch.npu.synchronize()
        assert torch.equal(args1[7], expected1)
        assert torch.equal(args2[7], expected2)
        if grouped:
            assert len(calls) == 2 * (
                round_index + 1
            ), "both concurrent grouped calls must take the grouped route"
    if not grouped:
        assert not calls, "per-page case must not take the grouped route"


def _tie_grouped_inputs(rows):
    """Grouped-path inputs where bf16 rounding would invert the top-k.

    Column c is even -> per-head dots [1+1/256, 0, 0, 0];
    column c is odd  -> [1, 1/512, 0, 0].  In fp32 the even columns win;
    quantising each head's product to bf16 rounds 1+1/256 to 1.0 and makes the
    odd columns win, so this also guards the default fp32 workspace.
    """
    dev = torch.empty(1, device=device).device
    q = torch.zeros(rows, 4, 128, dtype=torch.bfloat16, device=dev)
    q[:, 0, 0] = 1.0
    q[:, 0, 1] = 1.0
    q[:, 1, 2] = 1.0
    pages, page_size = 88, 192
    k = torch.zeros(pages, page_size, 1, 128, dtype=torch.bfloat16, device=dev)
    even = torch.arange(0, page_size, 2)
    odd = torch.arange(1, page_size, 2)
    k[:, even, 0, 0] = 1.0
    k[:, even, 0, 1] = 1 / 256
    k[:, odd, 0, 0] = 1.0
    k[:, odd, 0, 2] = 1 / 512
    table = (
        torch.arange(pages, dtype=torch.int32, device=dev)
        .view(1, pages)
        .repeat(rows, 1)
    )
    visible = torch.full((rows,), 1024, dtype=torch.int32, device=dev)
    out = torch.full((rows, 512), -1, dtype=torch.int32, device=dev)
    return (q, k, table, visible, 2048, 4, 1, out)


@pytest.mark.skipif(not (_HAS_DEVICE and device == "npu"), reason="Ascend NPU required")
@pytest.mark.parametrize("manual_sync", [True, False], ids=["manual", "auto"])
def test_ascend_decode_grouped_fp32_keeps_near_tie_order(monkeypatch, manual_sync):
    mod = _decode_backend_module()
    rows = 8 if manual_sync else 256
    if not manual_sync:
        # The auto-sync grouped path only starts at 256 rows.
        monkeypatch.setenv("FLAGGEMS_ASCEND_QSA_GROUPED_SYNC", "0")
    if mod._grouped_geometry(rows, 88 * 192, 192, 1, 512, False, True) is None:
        pytest.skip("grouped path unavailable on this build")
    if mod._grouped_manual_sync() != manual_sync:
        pytest.skip("requested grouped sync mode unavailable")
    if rows < mod._grouped_min_rows():
        pytest.skip("row count below the grouped threshold")
    monkeypatch.setattr(mod, "_GROUPED_WS_DTYPE", torch.float32)
    mod._scratch_reset()

    def fail(*_a, **_k):
        raise AssertionError("grouped path expected, per-page kernel ran")

    monkeypatch.setattr(mod, "_qsa_mqa_paged_score_page_kernel", fail)
    args = _tie_grouped_inputs(rows)
    try:
        qsa_select_paged_decode(*args)
        torch.npu.synchronize()
        expected = torch.arange(0, 1024, 2, dtype=torch.int32, device=args[7].device)
        for row in range(rows):
            sel = args[7][row]
            assert sel.numel() == 512
            assert torch.equal(sel.sort().values, expected), row
    finally:
        mod._scratch_reset()
