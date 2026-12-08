# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Ascend 910B QSA prefill: packed BF16 against the fused CANN indexer.

The matrix sweeps the packed prefill batch (1..1024 rows, single- and
multi-token requests) over the deployment cache geometry: page 192, 88 table
columns, 2712 shared physical pages, k=512 compressed blocks, bf16.

``--mode kernel`` measures the Triton score/Top-K device path; ``--mode
operator`` adds the host dispatch (chunking plan + launches), which is what the
plugin sees.  The baseline is the fused ``npu_lightning_indexer`` call in
``qsa_cann_ascend_baseline.py``.

Scope is Ascend 910B.  The H800 FP8 matrix (full operator, score stage and
Top-K stage against vLLM) is tracked separately and is not part of this file.
"""

import pytest
import torch

import flaggems_vllm

from . import base

pytestmark = pytest.mark.qsa_select_paged_prefill

ASCEND_PAGE_SIZE = 192
ASCEND_MAX_PAGES = 88
ASCEND_HEAD_DIM = 128
ASCEND_NUM_HEADS = 4
ASCEND_TOKEN_TOPK = 2048
ASCEND_COMPRESS_RATIO = 4
ASCEND_BLOCKS = 2712
ASCEND_BLOCK_TOPK = ASCEND_TOKEN_TOPK // ASCEND_COMPRESS_RATIO

# (num_requests, decode_query_len, compressed columns).  ``columns`` is bounded
# by the page-table capacity (88 * 192 = 16896 in the deployment trace).
ASCEND_CASES = [
    (1, 1, 8192),
    (1, 1, 16896),
    (8, 1, 8192),
    (8, 1, 16896),
    (32, 1, 8192),
    (32, 1, 16384),
    (64, 1, 8192),
    (64, 1, 16896),
    (128, 1, 8192),
    (128, 1, 16896),
    (256, 1, 8192),
    (256, 1, 16896),
    (512, 1, 8192),
    (512, 1, 16896),
    (64, 4, 8192),  # packed multi-token requests
    # Multi-token requests deep enough for the grouped (16-row) score tile.
    (16, 16, 8192),
    (16, 64, 8192),
    (8, 64, 16896),
]


def _ascend_inputs(config, dtype, device):
    num_requests, dql, columns = config
    rows = num_requests * dql
    capacity = ASCEND_MAX_PAGES * ASCEND_PAGE_SIZE
    columns = min(columns, capacity)
    q = torch.randn(
        rows, ASCEND_NUM_HEADS, ASCEND_HEAD_DIM, device=device, dtype=torch.bfloat16
    )
    k_cache = torch.randn(
        ASCEND_BLOCKS,
        ASCEND_PAGE_SIZE,
        1,
        ASCEND_HEAD_DIM,
        device=device,
        dtype=torch.bfloat16,
    )
    scales = ()
    if dtype == torch.int8:
        # Ascend int8 variant: quantized q/k plus CANN's per-token-head and
        # per-column dequant scales (fp16).
        q = (q * 32).round().clamp(-127, 127).to(torch.int8)
        k_cache = (k_cache * 32).round().clamp(-127, 127).to(torch.int8)
        q_scale = (torch.rand(rows, ASCEND_NUM_HEADS, device=device) * 0.01 + 0.001).to(
            torch.float16
        )
        k_scale = (
            torch.rand(ASCEND_BLOCKS, ASCEND_PAGE_SIZE, 1, device=device) * 0.01 + 0.001
        ).to(torch.float16)
        scales = (q_scale, k_scale)
    else:
        q = q.to(dtype)
        k_cache = k_cache.to(dtype)
    flat = torch.randperm(ASCEND_BLOCKS, device=device)
    entry = torch.arange(num_requests * ASCEND_MAX_PAGES, device=device)
    page_table = (
        flat[entry % ASCEND_BLOCKS].view(num_requests, ASCEND_MAX_PAGES).to(torch.int32)
    )
    starts = torch.arange(num_requests + 1, device=device, dtype=torch.int32) * dql
    low = max(ASCEND_BLOCK_TOPK + 1, columns // 2)
    visible = torch.randint(low, columns + 1, (rows,), device=device, dtype=torch.int32)
    block_indices = torch.empty(
        (rows, ASCEND_BLOCK_TOPK), dtype=torch.int32, device=device
    )
    return (
        q,
        k_cache,
        page_table,
        starts,
        visible,
        ASCEND_TOKEN_TOPK,
        ASCEND_COMPRESS_RATIO,
        dql,
        block_indices,
        columns * ASCEND_COMPRESS_RATIO,
        *scales,
    )


class QSAPrefillAscendBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = ASCEND_CASES
        self.shape_desc = "(num_requests, decode_query_len, compressed_columns)"

    def get_input_iter(self, dtype):
        for config in self.shapes:
            yield _ascend_inputs(config, dtype, self.device)


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend NPU required")
def test_ascend_prefill_vs_cann_bf16():
    from .qsa_cann_ascend_baseline import cann_qsa_select_paged_prefill

    bench = QSAPrefillAscendBenchmark(
        op_name="qsa_select_paged_prefill_ascend_bf16",
        torch_op=cann_qsa_select_paged_prefill,
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(flaggems_vllm.qsa_select_paged_prefill)
    bench.run()


@pytest.mark.qsa_select_paged_prefill
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="Ascend NPU required")
def test_ascend_prefill_vs_cann_int8():
    from .qsa_cann_ascend_baseline import cann_qsa_select_paged_prefill

    bench = QSAPrefillAscendBenchmark(
        op_name="qsa_select_paged_prefill_ascend_int8",
        torch_op=cann_qsa_select_paged_prefill,
        dtypes=[torch.int8],
    )
    bench.set_gems(flaggems_vllm.qsa_select_paged_prefill)
    bench.run()
