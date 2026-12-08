# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import math
from importlib import import_module

import pytest
import torch
import triton

import flaggems_vllm

from . import conftest as cfg

try:
    from .qsa_select_paged_prefill_utils import (
        assert_native_selection,
        assert_selection,
        assert_upstream_selection,
        make_inputs,
        make_upstream_no_complete_blocks_inputs,
        make_upstream_prefill_inputs,
        make_upstream_split_prefill_inputs,
        torch_logits,
        upstream_torch_logits,
        vllm_reference,
    )

    _HAS_UTILS = True
except Exception:  # the NVIDIA helpers are optional for Ascend-only runs
    _HAS_UTILS = False

op_module = import_module("flaggems_vllm.ops.qsa_select_paged_prefill")
op = flaggems_vllm.qsa_select_paged_prefill
pytestmark = pytest.mark.qsa_select_paged_prefill


@pytest.fixture
def sm90():
    if not _HAS_UTILS:
        pytest.skip("tests/qsa_select_paged_prefill_utils.py is missing")
    if (
        flaggems_vllm.vendor_name != "nvidia"
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0)
    ):
        pytest.skip("NVIDIA SM90 accelerator required")
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = old


CASES = [
    ((1,), (17,), 512, 16, 0, False),
    ((7, 0, 13), (1536, 17, 2048), 512, 16, 19, True),
    ((33, 19), (1537, 4097), 1024, 64, 61, False),
    ((17,), (4097,), 2048, 16, 0, False),
]
if not cfg.QUICK_MODE:
    CASES += [
        ((129, 67, 31), (8193, 4097, 1025), 512, 64, 97, True),
        ((512,), (16385,), 1024, 16, 0, False),
    ]


@pytest.mark.parametrize("lengths,contexts,k,page_size,base,padded", CASES)
@pytest.mark.parametrize("metadata_dtype", [torch.int32, torch.int64])
def test_matches_torch(
    sm90, lengths, contexts, k, page_size, base, padded, metadata_dtype
):
    args = list(
        make_inputs(
            lengths, contexts, k=k, page_size=page_size, query_base=base, padded=padded
        )
    )
    args[2] = args[2].to(metadata_dtype)
    args[3] = args[3].to(metadata_dtype)
    reference = torch_logits(*args[:5])
    pointer = args[8].data_ptr()
    assert op(*args) is None
    assert args[8].data_ptr() == pointer
    assert_selection(reference, args[4], args[8])


@pytest.mark.parametrize("page_size", [16, 64])
def test_visible_counts_and_ties(sm90, page_size):
    counts = [0, 1, 511, 512, 513, 1024, 1537]
    args = make_inputs((len(counts),), (1537,), page_size=page_size, visible=counts)
    args[0].zero_()  # Equal scores: valid unique selection matters, not tie order.
    op(*args)
    assert_selection(torch_logits(*args[:5]), args[4], args[8], rtol=0, atol=0)


def test_relu_precedes_head_sum_and_score_is_unscaled(sm90):
    args = make_inputs((5,), (1025,), visible=[0, 1, 512, 1024, 1025])
    args[0].zero_()
    args[1].zero_()
    args[0][:, 0, 0] = 2
    args[0][:, 1, 0] = -3
    args[1][..., 0] = 1
    scores = _scores(args, 0, 5)
    mask = torch.arange(scores.shape[1], device="cuda")[None, :] < args[4][:, None]
    torch.testing.assert_close(
        scores[mask], torch.full_like(scores[mask], 2), rtol=0, atol=0
    )


def _scores(args, offset, count, workspace=None):
    width = args[2].shape[1] * args[1].shape[1]
    if workspace is None:
        workspace = torch.full((count * width,), 12345.0, device="cuda")
    return op_module._prefill_logits(
        *args[:5], workspace, args[7], width, offset, count
    )


PARAMETERIZED_SHAPES = [(1, 7), (3, 24), (5, 96), (8, 256)]
if not cfg.QUICK_MODE:
    PARAMETERIZED_SHAPES += [(1, 1), (2, 16), (5, 40), (12, 192), (17, 33), (3, 160)]


@pytest.mark.parametrize("num_heads,head_dim", PARAMETERIZED_SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("force_chunk", [False, True])
def test_parameterized_heads_and_dims(
    sm90, monkeypatch, num_heads, head_dim, dtype, force_chunk
):
    monkeypatch.setenv(
        "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "0" if force_chunk else "512"
    )
    args = make_inputs(
        (4, 0, 5),
        (1025, 16, 1537),
        query_base=37,
        padded=True,
        visible=[0, 1, 511, 1025, 512, 513, 800, 1024, 1537],
        dtype=dtype,
        num_heads=num_heads,
        head_dim=head_dim,
    )
    expected = torch_logits(*args[:5])
    original_score = op_module._prefill_logits
    chunks = []

    def checked_score(*score_args, **score_kwargs):
        scores = original_score(*score_args, **score_kwargs)
        width, offset, count = score_args[-3:]
        chunks.append((offset, count))
        mask = (
            torch.arange(width, device=args[0].device)[None, :]
            < args[4][offset : offset + count, None]
        )
        fp8 = dtype == torch.float8_e4m3fn
        torch.testing.assert_close(
            scores[mask],
            expected[offset : offset + count, :width][mask],
            rtol=1e-3 if fp8 else 2e-4,
            atol=1e-3 * head_dim**0.5 if fp8 else 2e-3,
        )
        return scores

    monkeypatch.setattr(op_module, "_prefill_logits", checked_score)
    op(*args)
    assert chunks == ([(row, 1) for row in range(9)] if force_chunk else [(0, 9)])
    if dtype == torch.float8_e4m3fn:
        assert_upstream_selection(
            expected, args[4], args[8], dtype=dtype, head_dim=head_dim
        )
    else:
        # Small D produces exact ties. Check scores/count/unique indices rather
        # than requiring the same choice among tied boundary indices.
        assert_selection(expected, args[4], args[8])


@pytest.mark.parametrize(
    "num_heads,head_dim,dtype",
    [
        (heads, dim, dtype)
        for dtype in (torch.bfloat16, torch.float8_e4m3fn)
        for heads, dim in ((1, 32), (3, 64), (5, 96), (8, 256))
        # Original vLLM BF16 H8/D256 exceeds H800 shared memory. Keep this
        # shape in our independent default/one-row tests above.
        if not (dtype == torch.bfloat16 and (heads, dim) == (8, 256))
    ],
)
def test_parameterized_against_vllm(sm90, num_heads, head_dim, dtype):
    reference = vllm_reference()
    args = make_inputs(
        (3, 7),
        (1025, 1537),
        query_base=19,
        dtype=dtype,
        num_heads=num_heads,
        head_dim=head_dim,
    )
    expected = torch_logits(*args[:5])
    native_args = list(args)
    native_args[8] = torch.empty_like(args[8])
    reference.qsa_select_paged_prefill(*native_args)
    op(*args)
    for output in (native_args[8], args[8]):
        if dtype == torch.float8_e4m3fn:
            assert_upstream_selection(
                expected, args[4], output, dtype=dtype, head_dim=head_dim
            )
        else:
            assert_selection(expected, args[4], output)
    assert_native_selection(
        expected, args[4], args[8], native_args[8], dtype=dtype, head_dim=head_dim
    )


@pytest.mark.parametrize(
    "rows,context,k",
    [
        (1, 4096, 1024),
        (1, 8192, 2048),
        (65, 8192, 512),
        (65, 8192, 1024),
        (65, 8192, 2048),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_native_vllm_topk_dispatch(sm90, monkeypatch, rows, context, k, dtype):
    # One unsplit chunk: <=64 rows uses native cooperative_topk; 65 rows
    # uses native persistent_topk, with both additional supported K values.
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512")
    reference = vllm_reference()
    monkeypatch.setattr(reference.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 512)
    args = make_inputs((rows,), (context,), k=k, dtype=dtype, query_base=53)
    expected = torch_logits(*args[:5])
    native_args = list(args)
    native_args[8] = torch.empty_like(args[8])
    reference.qsa_select_paged_prefill(*native_args)
    op(*args)
    for output in (native_args[8], args[8]):
        if dtype == torch.float8_e4m3fn:
            assert_upstream_selection(expected, args[4], output, dtype=dtype)
        else:
            assert_selection(expected, args[4], output)
    assert_native_selection(
        expected, args[4], args[8], native_args[8], dtype=dtype, head_dim=128
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_native_vllm_empty_and_select_all(sm90, dtype):
    reference = vllm_reference()
    empty = make_inputs((0,), (17,), dtype=dtype, num_heads=3, head_dim=64)
    assert reference.qsa_select_paged_prefill(*empty) is None
    assert op(*empty) is None
    assert empty[8].numel() == 0
    assert_native_selection(
        torch_logits(*empty[:5]), empty[4], empty[8], empty[8], dtype=dtype, head_dim=64
    )
    args = make_inputs(
        (5,), (17,), visible=[0, 1, 3, 16, 17], dtype=dtype, num_heads=3, head_dim=64
    )
    native_args = list(args)
    native_args[8] = torch.empty_like(args[8])
    reference.qsa_select_paged_prefill(*native_args)
    op(*args)
    torch.testing.assert_close(
        args[8].sort().values, native_args[8].sort().values, rtol=0, atol=0
    )
    assert_native_selection(
        torch_logits(*args[:5]),
        args[4],
        args[8],
        native_args[8],
        dtype=dtype,
        head_dim=64,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "num_heads,head_dim", [(4, 8), (4, 128), (1, 7), (3, 24), (2, 40)]
)
def test_every_autotune_candidate(sm90, dtype, num_heads, head_dim):
    args = make_inputs(
        (3, 0, 6),
        (1025, 16, 1537),
        query_base=97,
        dtype=dtype,
        head_dim=head_dim,
        num_heads=num_heads,
    )
    width = args[2].shape[1] * args[1].shape[1]
    expected = torch_logits(*args[:5])
    kernel = op_module._qsa_prefill_score_kernel
    while not isinstance(kernel, triton.runtime.JITFunction):
        kernel = kernel.fn
    configs = flaggems_vllm.runtime.get_tuned_config(
        "qsa_select_paged_prefill_reuse_score"
    )
    assert configs
    for config in configs:
        scores = torch.full((args[0].shape[0], width), 12345.0, device="cuda")
        meta = config.kwargs
        grid = (
            args[2].shape[0],
            triton.cdiv(args[7], meta["TILE_R"]),
            triton.cdiv(width, meta["BLOCK_N"] * meta["K_TILES"]),
        )
        kernel[grid](
            *args[:5],
            scores,
            args[0].stride(0),
            args[0].stride(1),
            args[1].stride(0),
            args[1].stride(1),
            args[2].stride(0),
            args[2].stride(1),
            args[0].shape[0],
            0,
            args[7],
            width,
            args[2].shape[0],
            args[1].shape[0],
            args[2].shape[1],
            PAGE_SIZE=args[1].shape[1],
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            IS_FP8=dtype == torch.float8_e4m3fn,
            **meta,
            num_warps=config.num_warps,
            num_stages=config.num_stages,
        )
        mask = torch.arange(width, device="cuda")[None, :] < args[4][:, None]
        fp8 = dtype == torch.float8_e4m3fn
        torch.testing.assert_close(
            scores[mask],
            expected[mask],
            rtol=1e-3 if fp8 else 2e-4,
            atol=1e-3 * head_dim**0.5 if fp8 else 2e-3,
        )


def test_workspace_reuse_and_cross_request_chunks(sm90, monkeypatch):
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "1")
    # width 8192 => 32 rows/chunk, splitting both requests and the last chunk.
    args = make_inputs((39, 34), (4096, 8192), query_base=113)
    expected = torch_logits(*args[:5])
    op(*args)
    assert_selection(expected, args[4], args[8])
    # The same buffer may contain larger scores from an earlier request.
    width = args[2].shape[1] * args[1].shape[1]
    workspace = torch.full((32 * width,), 98765.0, device="cuda")
    for offset in range(0, args[0].shape[0], 32):
        count = min(32, args[0].shape[0] - offset)
        scores = _scores(args, offset, count, workspace)
        mask = (
            torch.arange(width, device="cuda")[None, :]
            < args[4][offset : offset + count, None]
        )
        torch.testing.assert_close(
            scores[mask], expected[offset : offset + count][mask], rtol=2e-4, atol=2e-3
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("num_heads,head_dim", [(4, 128), (1, 1), (5, 96)])
def test_empty_and_select_all_do_not_launch_score(
    sm90, monkeypatch, dtype, num_heads, head_dim
):
    def forbidden(*args, **kwargs):
        raise AssertionError(
            "score/Top-K must not run for an empty or select-all batch"
        )

    monkeypatch.setattr(op_module, "_prefill_logits", forbidden)
    monkeypatch.setattr(op_module, "persistent_topk", forbidden)
    empty = make_inputs(
        (0,), (17,), dtype=dtype, num_heads=num_heads, head_dim=head_dim
    )
    assert op(*empty) is None
    args = make_inputs(
        (5,),
        (17,),
        visible=[0, 1, 3, 16, 17],
        dtype=dtype,
        num_heads=num_heads,
        head_dim=head_dim,
    )
    op(*args)
    for row, count in enumerate([0, 1, 3, 16, 17]):
        torch.testing.assert_close(
            args[8][row, :count], torch.arange(count, device="cuda", dtype=torch.int32)
        )
        assert (args[8][row, count:] == -1).all()


@pytest.mark.parametrize("bad_budget", ["-1", "invalid"])
def test_bad_workspace_budget(sm90, monkeypatch, bad_budget):
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", bad_budget)
    with pytest.raises(ValueError, match="VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"):
        op(*make_inputs((1,), (1025,)))


def test_persistent_topk_workspace_reused_across_chunks(sm90, monkeypatch):
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "1")
    args = make_inputs((39, 34), (4096, 8192), query_base=113)
    expected = torch_logits(*args[:5])
    original = op_module.persistent_topk
    launches = []

    def checked_topk(logits, lengths, output, workspace, *, k, max_seq_len):
        assert workspace.dtype == torch.uint8
        assert workspace.numel() == 1024 * 1024
        assert max_seq_len == logits.shape[1] == 8192
        assert k == 512
        launches.append((logits.shape[0], workspace.data_ptr()))
        return original(
            logits, lengths, output, workspace, k=k, max_seq_len=max_seq_len
        )

    monkeypatch.setattr(op_module, "persistent_topk", checked_topk)
    op(*args)
    assert [rows for rows, _ in launches] == [32, 32, 9]
    assert len({pointer for _, pointer in launches}) == 1
    assert_selection(expected, args[4], args[8])


@pytest.mark.parametrize(
    "case",
    [
        "dtype",
        "mixed_dtype",
        "heads",
        "head_dim",
        "cache_dim",
        "dim_stride",
        "output_stride",
        "visible_dtype",
        "ratio",
        "k",
        "grad",
        "overlap",
    ],
)
def test_invalid_contract(sm90, case):
    args = list(make_inputs((8,), (1025,)))
    error = NotImplementedError
    if case == "dtype":
        args[0] = args[0].float()
        args[1] = args[1].float()
    elif case == "mixed_dtype":
        args[1] = args[1].to(torch.float8_e4m3fn)
        error = ValueError
    elif case == "heads":
        args[0] = args[0][:, :0]
        error = ValueError
    elif case == "head_dim":
        args[0] = args[0][..., :0]
        args[1] = args[1][..., :0]
        error = ValueError
    elif case == "cache_dim":
        args[1] = args[1][..., :64]
    elif case == "dim_stride":
        args[0] = torch.empty((8, 4, 256), device="cuda", dtype=torch.bfloat16)[
            ..., ::2
        ]
    elif case == "output_stride":
        args[8] = torch.empty((8, 1024), device="cuda", dtype=torch.int32)[:, ::2]
    elif case == "visible_dtype":
        args[4] = args[4].long()
        error = ValueError
    elif case == "ratio":
        args[6] = 0
        error = ValueError
    elif case == "k":
        args[5] = 256 * args[6]
    elif case == "grad":
        args[0].requires_grad_(True)
    elif case == "overlap":
        args[4] = args[8].view(-1)[:8]
        error = ValueError
    with pytest.raises(error):
        op(*args)


def test_cpu_is_explicitly_unsupported(sm90):
    with pytest.raises(NotImplementedError, match="NVIDIA CUDA SM90"):
        op(*make_inputs((1,), (17,), device="cpu"))


def test_top_level_export():
    if flaggems_vllm.vendor_name == "ascend":
        # The Ascend implementation is registered through
        # runtime.replace_customized_ops, so it shadows the generic module.
        assert op is not op_module.qsa_select_paged_prefill
        assert op.__module__.endswith("_ascend.ops.qsa_select_paged_prefill")
    else:
        assert op is op_module.qsa_select_paged_prefill
    # flag_gems' operator table is absent on backends that never register ops
    assert "qsa_select_paged_prefill" not in dict(
        getattr(flaggems_vllm, "_FULL_CONFIG", {})
    )


def test_against_pinned_vllm(sm90, monkeypatch):
    reference = vllm_reference()
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "1")
    # Also handle a vLLM build that has already cached its environment registry.
    monkeypatch.setattr(reference.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 1)
    args = make_inputs((39, 34), (4096, 8192), query_base=113)
    expected = torch_logits(*args[:5])
    vllm_output = torch.empty_like(args[8])
    vllm_args = list(args)
    vllm_args[8] = vllm_output
    reference.qsa_select_paged_prefill(*vllm_args)
    op(*args)
    assert_selection(expected, args[4], vllm_output)
    assert_selection(expected, args[4], args[8])
    assert_native_selection(
        expected,
        args[4],
        args[8],
        vllm_output,
        dtype=args[0].dtype,
        head_dim=args[0].shape[2],
    )


@pytest.mark.parametrize("seq_len_slack", [0, 1792])
@pytest.mark.parametrize("force_chunk", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_upstream_prefill_scenarios(
    sm90, monkeypatch, seq_len_slack, force_chunk, dtype
):
    monkeypatch.setenv(
        "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "0" if force_chunk else "512"
    )
    args = make_upstream_prefill_inputs(seq_len_slack=seq_len_slack, dtype=dtype)
    expected = upstream_torch_logits(*args[:5])
    chunks = []
    score = op_module._prefill_logits

    def checked_score(*score_args, **score_kwargs):
        logits = score(*score_args, **score_kwargs)
        width, offset, count = score_args[-3:]
        chunks.append((width, offset, count))
        mask = (
            torch.arange(width, device=args[0].device)[None, :]
            < args[4][offset : offset + count, None]
        )
        torch.testing.assert_close(
            logits[mask],
            expected[offset : offset + count, :width][mask],
            rtol=1e-3 if dtype == torch.float8_e4m3fn else 2e-4,
            atol=1e-3 * 128**0.5 if dtype == torch.float8_e4m3fn else 2e-3,
        )
        return logits

    monkeypatch.setattr(op_module, "_prefill_logits", checked_score)
    op(*args)
    # slack=0 clips inside a page: 1280 % 24 != 0. With slack=1792 the
    # max_seq_len bound exceeds the 1536-column page-table capacity.
    expected_width = 1280 if seq_len_slack == 0 else 1536
    expected_chunks = (
        [(expected_width, row, 1) for row in range(36)]
        if force_chunk
        else [(expected_width, 0, 36)]
    )
    assert chunks == expected_chunks
    assert_upstream_selection(expected, args[4], args[8], dtype=dtype)


@pytest.mark.parametrize("seq_len_slack", [0, 1792])
@pytest.mark.parametrize("force_chunk", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_upstream_prefill_against_vllm(
    sm90, monkeypatch, seq_len_slack, force_chunk, dtype
):
    reference = vllm_reference()
    budget = 0 if force_chunk else 512
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", str(budget))
    monkeypatch.setattr(reference.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", budget)
    args = make_upstream_prefill_inputs(seq_len_slack=seq_len_slack, dtype=dtype)
    expected = upstream_torch_logits(*args[:5])
    baseline_args = list(args)
    baseline_args[8] = torch.empty_like(args[8])
    reference.qsa_select_paged_prefill(*baseline_args)
    op(*args)
    assert_native_selection(
        expected, args[4], args[8], baseline_args[8], dtype=dtype, head_dim=128
    )
    assert_upstream_selection(expected, args[4], baseline_args[8], dtype=dtype)
    assert_upstream_selection(expected, args[4], args[8], dtype=dtype)
    if dtype == torch.bfloat16:
        torch.testing.assert_close(
            args[8].sort().values, baseline_args[8].sort().values, rtol=0, atol=0
        )


@pytest.mark.parametrize("decode_query_len", [1, 2, 3, 4])
@pytest.mark.parametrize("compare_vllm", [False, True], ids=["torch", "vllm"])
def test_upstream_split_prefill(sm90, decode_query_len, compare_vllm):
    reference = vllm_reference() if compare_vllm else None
    args = make_upstream_split_prefill_inputs(decode_query_len)
    expected = upstream_torch_logits(*args[:5])
    op(*args)
    assert_upstream_selection(expected, args[4], args[8], dtype=torch.bfloat16)
    if reference is not None:
        baseline_args = list(args)
        baseline_args[8] = torch.empty_like(args[8])
        reference.qsa_select_paged_prefill(*baseline_args)
        assert_native_selection(
            expected,
            args[4],
            args[8],
            baseline_args[8],
            dtype=torch.bfloat16,
            head_dim=128,
        )
        assert_upstream_selection(
            expected, args[4], baseline_args[8], dtype=torch.bfloat16
        )
        torch.testing.assert_close(
            args[8].sort().values, baseline_args[8].sort().values, rtol=0, atol=0
        )


@pytest.mark.parametrize("compare_vllm", [False, True], ids=["torch", "vllm"])
def test_upstream_no_complete_blocks_dim8(sm90, compare_vllm):
    reference = vllm_reference() if compare_vllm else None
    args = make_upstream_no_complete_blocks_inputs()
    assert op(*args) is None
    torch.testing.assert_close(args[8], torch.full_like(args[8], -1), rtol=0, atol=0)
    if reference is not None:
        baseline_args = list(args)
        baseline_args[8] = torch.empty_like(args[8])
        reference.qsa_select_paged_prefill(*baseline_args)
        torch.testing.assert_close(args[8], baseline_args[8], rtol=0, atol=0)
        assert_native_selection(
            torch_logits(*args[:5]),
            args[4],
            args[8],
            baseline_args[8],
            dtype=torch.bfloat16,
            head_dim=8,
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_dim8_scored_selection(sm90, dtype):
    # D=8 must also work when the score and existing Top-K paths are necessary.
    args = make_inputs((7,), (1025,), dtype=dtype, head_dim=8)
    op(*args)
    assert_selection(
        torch_logits(*args[:5]),
        args[4],
        args[8],
        rtol=1e-3 if dtype == torch.float8_e4m3fn else 2e-4,
        atol=1e-3 * 8**0.5 if dtype == torch.float8_e4m3fn else 2e-3,
    )


def test_noncurrent_cuda_device(sm90):
    if torch.cuda.device_count() < 2 or torch.cuda.get_device_capability(1) != (9, 0):
        pytest.skip("a second SM90 device is needed for device-guard validation")
    previous = torch.cuda.current_device()
    args = make_inputs((5,), (1025,), device="cuda:1")
    op(*args)
    assert torch.cuda.current_device() == previous
    assert_selection(torch_logits(*args[:5]), args[4], args[8])


# Production integration gates deliberately call the official public export.
# Historical trial modules are references only; they never replace this binding.


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"]
)
def test_score_cache_separates_runtime_rows(sm90, dtype):
    # Same pointers/strides/dtypes/width, distinct existing num_rows tuner keys.
    # Exercise the real entry miss/hit paths without changing JIT specialization.
    args = make_inputs((81,), (1025,), query_base=97, dtype=dtype, padded=True)
    width = 1088
    expected = torch_logits(*args[:5], width=width)
    workspace = torch.empty((64, width), device=args[0].device, dtype=torch.float32)
    entry = (
        op_module._qsa_prefill_fp8_store_score_kernel
        if dtype == torch.float8_e4m3fn
        else op_module._qsa_prefill_score_kernel
    )
    cache = entry.kernel_cache[torch.cuda.current_device()]
    saved = dict(cache)
    cache.clear()
    keys = []
    try:
        for offset, count in ((0, 64), (64, 17), (0, 64)):
            actual = op_module._prefill_logits(
                *args[:5], workspace, args[7], width, offset, count
            )
            mask = (
                torch.arange(width, device=args[0].device)[None, :]
                < args[4][offset : offset + count, None]
            )
            torch.testing.assert_close(
                actual[mask],
                expected[offset : offset + count][mask],
                rtol=1e-3 if dtype == torch.float8_e4m3fn else 2e-4,
                atol=1e-3 * 128**0.5 if dtype == torch.float8_e4m3fn else 2e-3,
            )
            keys.append(set(cache))
        assert len(keys[0]) == 1
        assert len(keys[1]) == 2 and keys[0] < keys[1]
        assert keys[2] == keys[1]
        assert op is op_module.qsa_select_paged_prefill
    finally:
        cache.clear()
        cache.update(saved)


def test_fp8_store_production_dispatch_and_canaries(sm90, monkeypatch):
    # The real production launcher must choose only eligible buffers. Metadata
    # includes all tail residues, zero-visible rows and chunk offsets.
    for dtype, width, shift, expected_route in (
        (torch.float8_e4m3fn, 1088, 0, "fp8"),
        (torch.float8_e4m3fn, 1088, 1, "original"),
        (torch.float8_e4m3fn, 1089, 0, "original"),
        (torch.bfloat16, 1088, 0, "original"),
    ):
        args = make_inputs(
            (17,),
            (1025,),
            dtype=dtype,
            padded=True,
            visible=[
                0,
                1,
                2,
                3,
                4,
                5,
                511,
                512,
                513,
                514,
                515,
                1021,
                1022,
                1023,
                1024,
                1025,
                1025,
            ],
            query_base=97,
        )
        expected = torch_logits(*args[:5], width=width)
        routes = []

        class Capture:
            def __init__(self, entry, route):
                self.entry, self.route = entry, route

            def __getitem__(self, grid):
                routes.append(self.route)
                return self.entry[grid]

        with monkeypatch.context() as patcher:
            for name, route in (
                ("_qsa_prefill_score_kernel", "original"),
                ("_qsa_prefill_fp8_store_score_kernel", "fp8"),
                ("_qsa_prefill_compact_score_kernel", "compact"),
            ):
                patcher.setattr(
                    op_module, name, Capture(getattr(op_module, name), route)
                )
            for offset, count in ((0, 17), (1, 15), (16, 1)):
                backing = torch.full((count * width + 32,), 12345.0, device="cuda")
                start = 16 + shift
                workspace = backing[start : start + count * width].view(count, width)
                actual = op_module._prefill_logits(
                    *args[:5], workspace, args[7], width, offset, count
                )
                mask = (
                    torch.arange(width, device="cuda")[None, :]
                    < args[4][offset : offset + count, None]
                )
                torch.testing.assert_close(
                    actual[mask],
                    expected[offset : offset + count][mask],
                    rtol=1e-3 if dtype == torch.float8_e4m3fn else 2e-4,
                    atol=1e-3 * 128**0.5 if dtype == torch.float8_e4m3fn else 2e-3,
                )
                assert (actual[~mask] == 12345.0).all()
                assert (backing[:start] == 12345.0).all()
                assert (backing[start + count * width :] == 12345.0).all()
            assert routes == [expected_route] * 3


# ---------------------------------------------------------------------------
# Ascend (910B) coverage
#
# The Ascend implementation is packed-prefill shaped like the generic one but
# scores with a page-tiled cube kernel: ``query_start_loc`` gives the request
# boundaries, every row selects from ``[0, visible_blocks[row])`` compressed
# columns, and the output is int32 with ``-1`` padding.  These cases cover the
# two score-kernel block sizes (``width < 4096`` falls back to BLOCK_N=32, the
# 910B fast path needs ``4096 <= width <= 25600``), multi-token requests,
# underfilled rows and the other block Top-K values.
# ---------------------------------------------------------------------------

_ASCEND_DEVICE = flaggems_vllm.device
_ASCEND_MODULE = getattr(torch, _ASCEND_DEVICE, None)
_HAS_DEVICE = _ASCEND_MODULE is not None and _ASCEND_MODULE.is_available()
if not _HAS_DEVICE:
    _HAS_DEVICE = bool(flaggems_vllm.runtime.torch_device_fn.device_count())
_IS_ASCEND = _ASCEND_DEVICE == "npu"

_ASCEND_HEAD_DIM = 128
_ASCEND_NUM_HEADS = 4
_ASCEND_PAGE_SIZE = 192
_ASCEND_TOKEN_TOPK = 2048
_ASCEND_COMPRESS_RATIO = 4
_ASCEND_BLOCK_TOPK = _ASCEND_TOKEN_TOPK // _ASCEND_COMPRESS_RATIO


def ascend_make_inputs(
    contexts,
    *,
    dql=1,
    visible=None,
    num_heads=_ASCEND_NUM_HEADS,
    int8=False,
    seed=0,
    max_pages=None,
    num_blocks=None,
):
    """Synthetic Ascend prefill batch; returns the 10 args and the capacity.

    ``contexts[r]`` is the number of compressed columns request ``r`` uses.
    """
    g = torch.Generator(device=_ASCEND_DEVICE).manual_seed(seed)
    rows = len(contexts) * dql
    if max_pages is None:
        max_pages = max(2, max(contexts) // _ASCEND_PAGE_SIZE + 2)
    capacity = max_pages * _ASCEND_PAGE_SIZE
    if num_blocks is None:
        num_blocks = len(contexts) * max_pages
    q = torch.randn(
        rows,
        num_heads,
        _ASCEND_HEAD_DIM,
        generator=g,
        device=_ASCEND_DEVICE,
        dtype=torch.bfloat16,
    )
    k_cache = torch.randn(
        num_blocks,
        _ASCEND_PAGE_SIZE,
        1,
        _ASCEND_HEAD_DIM,
        generator=g,
        device=_ASCEND_DEVICE,
        dtype=torch.bfloat16,
    )
    if int8:
        # CANN QuantLightningIndexer contract: int8 q/k plus fp16 dequant
        # scales per token-head (q) and per column (k).
        q = (q * 32).round().clamp(-127, 127).to(torch.int8)
        k_cache = (k_cache * 32).round().clamp(-127, 127).to(torch.int8)
    perm = torch.randperm(num_blocks, generator=g, device=_ASCEND_DEVICE)
    page_table = perm.view(len(contexts), max_pages).to(torch.int32).contiguous()
    starts = (
        torch.arange(len(contexts) + 1, device=_ASCEND_DEVICE, dtype=torch.int32) * dql
    )
    vis = torch.tensor(
        [min(c, capacity) for c in contexts] if visible is None else visible,
        device=_ASCEND_DEVICE,
        dtype=torch.int32,
    )
    vis = vis.repeat_interleave(dql).contiguous()
    out = torch.full(
        (rows, _ASCEND_BLOCK_TOPK), -1, device=_ASCEND_DEVICE, dtype=torch.int32
    )
    args = (
        q,
        k_cache,
        page_table,
        starts,
        vis,
        _ASCEND_TOKEN_TOPK,
        _ASCEND_COMPRESS_RATIO,
        dql,
        out,
        max(contexts) * _ASCEND_COMPRESS_RATIO,
    )
    if int8:
        q_scale = (
            torch.rand(rows, num_heads, generator=g, device=_ASCEND_DEVICE) * 0.01
            + 0.001
        ).to(torch.float16)
        k_scale = (
            torch.rand(
                num_blocks,
                _ASCEND_PAGE_SIZE,
                1,
                generator=g,
                device=_ASCEND_DEVICE,
            )
            * 0.01
            + 0.001
        ).to(torch.float16)
        args = args + (q_scale, k_scale)
    return args, capacity


def ascend_reference_scores(args, capacity):
    """fp32 golden scores [rows, capacity]; -inf beyond each row's visibility."""
    q, k_cache, page_table, starts, visible = args[:5]
    q_scale = args[10] if len(args) > 10 else None
    k_scale = args[11] if len(args) > 10 else None
    rows = q.shape[0]
    base = int(starts[0])
    scores = torch.full((rows, capacity), float("-inf"), device=_ASCEND_DEVICE)
    cols = torch.arange(capacity, device=_ASCEND_DEVICE)
    pages = cols // _ASCEND_PAGE_SIZE
    offs = cols % _ASCEND_PAGE_SIZE
    for row in range(rows):
        owner = 0
        for request in range(page_table.shape[0]):
            if row >= int(starts[request + 1]) - base:
                owner = request + 1
        n = min(int(visible[row]), capacity)
        if n == 0:
            continue
        ids = page_table[owner][pages[:n]].long()
        keys = k_cache[ids, offs[:n], 0, :]
        dots = q[row].float() @ keys.float().T
        if q_scale is not None:
            dots = (
                dots
                * q_scale[row].float()[:, None]
                * k_scale[ids, offs[:n], 0].float()[None, :]
            )
        scores[row, :n] = torch.relu(dots).sum(0) / math.sqrt(_ASCEND_HEAD_DIM)
    return scores


def assert_ascend_selection(scores, visible, out, min_ratio=0.999):
    k = out.shape[1]
    for row in range(out.shape[0]):
        n = min(int(visible[row]), scores.shape[1])
        sel = out[row][out[row] >= 0].long()
        assert sel.numel() == min(n, k), f"row {row}: {sel.numel()} != {min(n, k)}"
        if sel.numel():
            assert torch.unique(sel).numel() == sel.numel(), f"row {row}: duplicate"
            assert int(sel.min()) >= 0 and int(sel.max()) < n, f"row {row}: OOB"
        if n < k:
            assert int(out[row][n:].min()) == -1, f"row {row}: padding"
        if n > k:
            top = torch.topk(scores[row, :n], k).values.sum()
            got = scores[row][sel].sum()
            assert float(got / top.clamp_min(1e-6)) >= min_ratio, row


# tools/ci_checks/check_operator_markers.py requires at least one function-level
# marker; the module-level `pytestmark` above already applies it to every case.
@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("contexts", [(1024,), (1024, 768)])
def test_ascend_prefill_narrow_width(contexts):
    # width < 4096 -> the conservative BLOCK_N=32 score kernel.
    args, capacity = ascend_make_inputs(contexts, seed=3)
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("int8", [False, True], ids=["bf16", "int8"])
def test_ascend_prefill_910b_fast_path_width(int8):
    # 4096 <= width <= 25600 exercises the page-aligned BLOCK_N=256 kernel on 910B.
    args, capacity = ascend_make_inputs((4608, 4096), int8=int8, seed=5)
    op(*args)
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("dql", [2, 4])
def test_ascend_prefill_multi_token_requests(dql):
    args, capacity = ascend_make_inputs((2048, 1536), dql=dql, seed=7)
    op(*args)
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize(
    "contexts,dql", [((4096,), 16), ((2048, 1536), 17), ((1024,), 33)]
)
@pytest.mark.parametrize("int8", [False, True], ids=["bf16", "int8"])
def test_ascend_prefill_grouped_rows(contexts, dql, int8):
    # dql >= 16 packs 16 rows of one request into a single K tile; 17/33 leave
    # a per-row tail inside each request, and two requests exercise the
    # request boundary.  Per-row visibility differs inside a group on purpose.
    args, capacity = ascend_make_inputs(contexts, dql=dql, int8=int8, seed=41)
    rows = args[0].shape[0]
    # The operator derives its column count from max_seq_len, so visibility has
    # to stay inside that width; anything wider is outside the contract.
    hi = min(capacity, (max(contexts) + 63) // 64 * 64)
    vis = torch.randint(1, hi + 1, (rows,), device=_ASCEND_DEVICE, dtype=torch.int32)
    args = list(args)
    args[4] = vis
    args = tuple(args)
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_grouped_skips_owners(monkeypatch):
    """A single-chunk grouped call must not build the owners buffer."""
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    args, capacity = ascend_make_inputs((4096, 2048), dql=16, seed=41)
    calls = []
    original = mod._build_owners

    def counting(*a, **k):
        calls.append(1)
        return original(*a, **k)

    monkeypatch.setattr(mod, "_build_owners", counting)
    assert op(*args) is None
    assert not calls
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_grouped_rows_nonzero_start():
    # Packed q/visible/output are zero-based while query_start_loc may start
    # above zero; the grouped kernel has to rebase every request offset.
    args, capacity = ascend_make_inputs((4096, 2048), dql=16, seed=113)
    args = list(args)
    args[3] = args[3] + 113
    args = tuple(args)
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_radix_topk_workspace(monkeypatch):
    # persistent_topk's radix route batches rows by workspace capacity and does
    # not offset later batches, so one call's workspace must hold every row.
    monkeypatch.setenv("FLAGGEMS_ASCEND_PTK_PATH", "radix")
    args, capacity = ascend_make_inputs((8192,) * 40, dql=2, seed=43)
    assert args[0].shape[0] > 64  # wide enough to leave the TLE segsort window
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_underfilled_and_mixed_rows():
    # visible <= block_topk rows must select everything; 0 selects nothing.
    visible = [0, 1, 511, _ASCEND_BLOCK_TOPK, _ASCEND_BLOCK_TOPK + 1, 1024]
    args, capacity = ascend_make_inputs((1024,) * len(visible), visible=visible, seed=9)
    out = args[8]
    out.fill_(-1)
    op(*args)
    for row, n in enumerate(visible):
        sel = out[row][out[row] >= 0]
        assert sel.numel() == min(n, _ASCEND_BLOCK_TOPK), f"row {row}: {sel.numel()}"
        if n <= _ASCEND_BLOCK_TOPK:
            expected = torch.arange(n, device=_ASCEND_DEVICE, dtype=torch.int64)
            assert torch.equal(torch.sort(sel.long()).values, expected), row
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], out)


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("k_cfg", [(4096, 4), (8192, 4)])
def test_ascend_prefill_other_block_topk(k_cfg):
    token_topk, ratio = k_cfg
    args, capacity = ascend_make_inputs((3072,), seed=11)
    args = list(args)
    args[5] = token_topk
    args[6] = ratio
    args[8] = torch.full(
        (args[0].shape[0], token_topk // ratio),
        -1,
        device=_ASCEND_DEVICE,
        dtype=torch.int32,
    )
    op(*args)
    assert_ascend_selection(
        ascend_reference_scores(tuple(args), capacity), args[4], args[8]
    )


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_empty_batch():
    args, _ = ascend_make_inputs((1024,), seed=13)
    args = list(args)
    args[0] = args[0][:0]
    args[3] = args[3] - args[3][0]
    args[4] = args[4][:0]
    args[8] = args[8][:0]
    assert op(*args) is None


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize(
    "case, error",
    [
        ("dtype", NotImplementedError),
        ("grad", NotImplementedError),
        ("group_topk", NotImplementedError),
        ("visible_dtype", ValueError),
        ("output_shape", ValueError),
        ("zero_max_len", ValueError),
        ("int8_without_scales", ValueError),
        ("bf16_with_scales", ValueError),
    ],
)
def test_ascend_prefill_invalid_contract(case, error):
    if case == "int8_without_scales":
        args = list(ascend_make_inputs((1025,), int8=True, seed=17)[0][:10])
    elif case == "bf16_with_scales":
        args = list(ascend_make_inputs((1025,), seed=17)[0])
        args += list(ascend_make_inputs((1025,), int8=True, seed=17)[0][10:])
    else:
        args = list(ascend_make_inputs((1025,), seed=17)[0])
    if case == "dtype":
        args[0] = args[0].float()
        args[1] = args[1].float()
    elif case == "grad":
        args[0].requires_grad_(True)
    elif case == "group_topk":
        args[5] = 32768  # group top-k 8192 is outside 512/1024/2048
    elif case == "visible_dtype":
        args[4] = args[4].to(torch.int64)
    elif case == "output_shape":
        args[8] = torch.empty(
            (args[0].shape[0], 256), dtype=torch.int32, device=_ASCEND_DEVICE
        )
    else:
        args[7] = 0
    with pytest.raises(error):
        op(*args)


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_topk_fallback(monkeypatch):
    # FlagTree builds without the TLE ranges kernel set _TLE_TOPK_OK=False and
    # must fall back to persistent_topk with a uint8 workspace.
    module = import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    args, capacity = ascend_make_inputs((3072, 2048), seed=19)
    out = args[8]
    assert op(*args) is None
    scores = ascend_reference_scores(args, capacity)
    assert_ascend_selection(scores, args[4], out)

    monkeypatch.setattr(module, "_TLE_TOPK_OK", False)
    out.fill_(-1)
    assert op(*args) is None
    assert_ascend_selection(scores, args[4], out)


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("num_heads", [8, 20, 64])
def test_ascend_prefill_general_heads(num_heads):
    # Heads other than 4 cannot use the 910B fast path: the conservative
    # BLOCK_N=32 kernel pads the head tile to BLOCK_H and masks unused heads.
    args, capacity = ascend_make_inputs((4608, 4096), num_heads=num_heads, seed=21)
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("int8", [False, True], ids=["bf16", "int8"])
def test_ascend_prefill_generic_block_n(monkeypatch, int8):
    # The 910B gate also decides BLOCK_N on non-910 hardware; forcing it off must
    # keep the wide workload correct with the conservative 32-column tile.
    module = import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    args, capacity = ascend_make_inputs((4608, 4096), int8=int8, seed=23)
    compressed = math.ceil(args[9] / args[6])
    width = min(args[2].shape[1] * args[1].shape[1], math.ceil(compressed / 64) * 64)
    # The wide tile is the page width (192), not the old 256 padding.
    assert module._score_block_n(args[0], args[1], args[2], width) == 192
    monkeypatch.setattr(module, "_is_910b", lambda *_: False)
    assert module._score_block_n(args[0], args[1], args[2], width) == 32
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("bad_budget", ["-1", "invalid"])
def test_ascend_prefill_bad_logits_budget(monkeypatch, bad_budget):
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", bad_budget)
    args, _ = ascend_make_inputs((1024,), seed=25)
    with pytest.raises(ValueError):
        op(*args)


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_int64_metadata():
    # The contract accepts int32/int64 metadata; the kernel must honour both.
    args, capacity = ascend_make_inputs((2048, 1024), seed=29)
    args = list(args)
    args[2] = args[2].long()
    args[3] = args[3].long()
    assert op(*args) is None
    assert_ascend_selection(
        ascend_reference_scores(tuple(args), capacity), args[4], args[8]
    )


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize(
    "contexts, dql", [((2048, 1024), 1), ((4096,), 2)], ids=["dql1", "dql2"]
)
def test_ascend_prefill_int8(contexts, dql):
    # INT8 variant: int8 q/k with per-head q_scale and per-column k_scale,
    # scored as relu(dot*qs*ks) per the CANN QuantLightningIndexer contract.
    args, capacity = ascend_make_inputs(contexts, dql=dql, int8=True, seed=31)
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_int8_underfilled():
    # Mixed short rows: visible <= block_topk selects everything, 0 selects
    # nothing, and the scale path must keep both.
    visible = [0, 1, 511, _ASCEND_BLOCK_TOPK, _ASCEND_BLOCK_TOPK + 1, 1024]
    args, capacity = ascend_make_inputs(
        (1024,) * len(visible), visible=visible, int8=True, seed=37
    )
    assert op(*args) is None
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], args[8])
    counts = [int((args[8][row] >= 0).sum()) for row in range(len(visible))]
    assert counts == [min(n, _ASCEND_BLOCK_TOPK) for n in visible]


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("int8", [False, True], ids=["bf16", "int8"])
@pytest.mark.parametrize("fallback", [False, True], ids=["tle", "persistent"])
def test_ascend_prefill_multi_chunk(monkeypatch, int8, fallback):
    # budget 0 forces one row per chunk: the chunk loop must re-slice the
    # logits row_starts/visible/output views correctly and reproduce the
    # single-chunk result.
    if fallback:
        module = import_module(
            "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
        )
        monkeypatch.setattr(module, "_TLE_TOPK_OK", False)
    args, capacity = ascend_make_inputs([1024] * 8, int8=int8, seed=33)
    assert op(*args) is None
    expected = args[8].clone()
    assert_ascend_selection(ascend_reference_scores(args, capacity), args[4], expected)

    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "0")
    args = list(args)
    args[8].fill_(-1)
    assert op(*args) is None
    assert_ascend_selection(
        ascend_reference_scores(tuple(args), capacity), args[4], args[8]
    )
    assert torch.equal(args[8], expected)


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
@pytest.mark.parametrize("int8", [False, True], ids=["bf16", "int8"])
def test_ascend_prefill_select_all_skips_score(monkeypatch, int8):
    # width <= block_topk: every visible column is selected, so the scores
    # cannot change the result and the score kernel must not be launched.
    module = import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    args, _ = ascend_make_inputs((256, 400, 512), int8=int8, seed=35)

    def fail(*_args, **_kwargs):
        raise AssertionError("score kernel must not launch when width <= block_topk")

    monkeypatch.setattr(module, "_score", fail)
    assert op(*args) is None
    expected = torch.full(
        (3, _ASCEND_BLOCK_TOPK), -1, dtype=torch.int32, device=_ASCEND_DEVICE
    )
    for row, n in enumerate((256, 400, 512)):
        expected[row, :n] = torch.arange(n, device=_ASCEND_DEVICE)
    assert torch.equal(args[8], expected)


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_scale_must_be_on_device():
    for index in (10, 11):
        args, _ = ascend_make_inputs((1024,), int8=True, seed=7)
        args = list(args)
        args[index] = args[index].cpu()
        with pytest.raises(ValueError):
            op(*args)


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_scratch_cache_bounded(monkeypatch):
    module = import_module(
        "flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_prefill"
    )
    budget = 64 * 1024 * 1024
    monkeypatch.setattr(module, "_SCRATCH_BUDGET_BYTES", budget)
    module._scratch_reset()
    try:
        for rows in (8, 64, 128, 512, 1024, 2048):
            module._get_topk_workspace(_ASCEND_DEVICE, rows)
            module._get_row_starts(_ASCEND_DEVICE, rows)
        stats = module._scratch_stats()
        assert stats["bytes"] <= budget
        assert stats["entries"] <= 8
        a = module._get_topk_workspace(_ASCEND_DEVICE, 100)
        b = module._get_topk_workspace(_ASCEND_DEVICE, 120)
        assert a.data_ptr() == b.data_ptr()
    finally:
        module._scratch_reset()


@pytest.mark.skipif(not (_HAS_DEVICE and _IS_ASCEND), reason="Ascend NPU required")
def test_ascend_prefill_two_streams_do_not_share_scratch():
    if not hasattr(torch.npu, "Stream"):
        pytest.skip("torch.npu.Stream unavailable")
    args1, cap1 = ascend_make_inputs((4096,), seed=21)
    args2, cap2 = ascend_make_inputs((4096,), seed=22)
    op(*args1)
    op(*args2)
    torch.npu.synchronize()
    expected1 = args1[8].clone()
    expected2 = args2[8].clone()
    s1, s2 = torch.npu.Stream(), torch.npu.Stream()
    for _ in range(3):
        # Reset on the same stream that writes the output, so the fill and the
        # operator's stores are ordered.
        with torch.npu.stream(s1):
            args1[8].fill_(-1)
            op(*args1)
        with torch.npu.stream(s2):
            args2[8].fill_(-1)
            op(*args2)
        torch.npu.synchronize()
        assert torch.equal(args1[8], expected1)
        assert torch.equal(args2[8], expected2)
