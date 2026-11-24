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

from . import base

try:
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
        qsa_select_paged_decode as _baseline_op,
    )
except Exception:
    try:
        # Ascend: the official CANN lightning-indexer op (vllm-ascend's
        # production path).  Needs ASCEND_CUSTOM_OPP_PATH to point at the
        # opp tree that ships the kernel, e.g.
        # /usr/local/Ascend/cann-9.0.0-beta.2/opp
        from .qsa_cann_ascend_baseline import (
            cann_qsa_select_paged_decode as _baseline_op,
        )
    except Exception:
        # last resort: the vendored vllm-ascend triton implementation
        from .qsa_vllm_ascend_baseline import (
            vllm_ascend_qsa_select_paged_decode as _baseline_op,
        )


# --- Fixed production constants (Qwen3.8-Flash-Next-FP8-p32768d1024) ---
HEAD_DIM = 128
NUM_HEADS = 4
TOKEN_TOPK = 2048
COMPRESS_RATIO = 4
DECODE_QUERY_LEN = 1
# The NVIDIA deployment trace uses page_size=196; vllm-ascend allocates the
# compressed cache with page_size=192 (CANN lightning indexer requires a
# multiple of 16).
PAGE_SIZE = 196 if flaggems_vllm.device == "cuda" else 192
MAX_PAGES = 88
MIN_VISIBLE = 8192  # = 32768 / compress_ratio
COLUMNS = MAX_PAGES * PAGE_SIZE  # 17248 on NVIDIA, 16896 on Ascend
NUM_BLOCKS_SHARED = 2712
NUM_BLOCKS_SMALL = 512

# Representative subset of the Qwen3.8-Flash-Next-FP8-p32768d1024 shape trace.
# The trace contains 149 unique shapes; every one shares page_size=196,
# max_pages=88 (=> columns = 17248), heads=4, head_dim=128, token_topk=2048,
# compress_ratio=4 (=> block_topk=512) and decode_query_len=1.  Only
# (num_requests, num_blocks) varies, over two physical block-pool layouts:
# a shared pool of 2712 blocks and a small pool of 512 blocks.
QSA_DECODE_SCENARIOS_FP8 = [
    # --- 2712-block pool: row-count sweep ---
    (1, NUM_BLOCKS_SHARED),
    (8, NUM_BLOCKS_SHARED),
    (32, NUM_BLOCKS_SHARED),
    (53, NUM_BLOCKS_SHARED),
    (56, NUM_BLOCKS_SHARED),
    (64, NUM_BLOCKS_SHARED),
    (128, NUM_BLOCKS_SHARED),
    (256, NUM_BLOCKS_SHARED),
    (320, NUM_BLOCKS_SHARED),
    (512, NUM_BLOCKS_SHARED),
    # --- 512-block pool: small-pool layout ---
    (32, NUM_BLOCKS_SMALL),
    (128, NUM_BLOCKS_SMALL),
    (256, NUM_BLOCKS_SMALL),
    (512, NUM_BLOCKS_SMALL),
]


class QsaSelectPagedDecodeBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = QSA_DECODE_SCENARIOS_FP8
        self.shape_desc = "num_requests, num_blocks"

    def get_input_iter(self, dtype):
        for config in self.shapes:
            yield self.qsa_input_fn(config, dtype, self.device)

    def qsa_input_fn(self, config, dtype, device):
        num_requests, num_blocks = config
        rows = num_requests * DECODE_QUERY_LEN
        block_topk = TOKEN_TOPK // COMPRESS_RATIO

        q = torch.randn(rows, NUM_HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
        k_cache = torch.randn(
            num_blocks,
            PAGE_SIZE,
            1,
            HEAD_DIM,
            device=device,
            dtype=torch.bfloat16,
        )
        scales = ()
        if dtype == torch.int8:
            # int8 variant (Ascend): quantized q/k with per-token-head fp16
            # dequant scales (CANN QuantLightningIndexer contract)
            q = (q * 32).round().clamp(-127, 127).to(torch.int8)
            k_cache = (k_cache * 32).round().clamp(-127, 127).to(torch.int8)
            q_scale = (
                torch.randn(rows, NUM_HEADS, device=device).abs() * 0.01 + 0.001
            ).to(torch.float16)
            k_scale = (
                torch.randn(num_blocks, PAGE_SIZE, 1, device=device).abs() * 0.01
                + 0.001
            ).to(torch.float16)
            scales = (q_scale, k_scale)
        else:
            q = q.to(dtype)
            k_cache = k_cache.to(dtype)

        flat = torch.randperm(num_blocks, device=device)
        entry_ids = torch.arange(num_requests * MAX_PAGES, device=device)
        page_table = (
            flat[entry_ids % num_blocks].view(num_requests, MAX_PAGES).to(torch.int32)
        )
        visible_blocks = torch.randint(
            MIN_VISIBLE,
            COLUMNS + 1,
            (rows,),
            device=device,
            dtype=torch.int32,
        )
        block_indices = torch.empty(
            (rows, block_topk), dtype=torch.int32, device=device
        )
        return (
            q,
            k_cache,
            page_table,
            visible_blocks,
            TOKEN_TOPK,
            COMPRESS_RATIO,
            DECODE_QUERY_LEN,
            block_indices,
            *scales,
        )


# fp8 cast kernels are missing on torch_npu/910B — the fp8 benchmark runs
# on NVIDIA only (int8 is the Ascend stand-in, see the int8 entry).
@pytest.mark.skipif(
    flaggems_vllm.device != "cuda", reason="fp8 cast unsupported off NVIDIA"
)
@pytest.mark.qsa_select_paged_decode
def test_qsa_select_paged_decode_perf_fp8():
    bench = QsaSelectPagedDecodeBenchmark(
        op_name="qsa_select_paged_decode",
        torch_op=_baseline_op,
        dtypes=[torch.float8_e4m3fn],
    )
    bench.set_gems(flaggems_vllm.qsa_select_paged_decode)
    bench.run()


@pytest.mark.qsa_select_paged_decode
def test_qsa_select_paged_decode_perf_bf16():
    bench = QsaSelectPagedDecodeBenchmark(
        op_name="qsa_select_paged_decode",
        torch_op=_baseline_op,
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(flaggems_vllm.qsa_select_paged_decode)
    bench.run()


# int8 (with dequant scales) is the Ascend stand-in for fp8, whose cast
# kernels are missing on torch_npu/910B.
@pytest.mark.skipif(flaggems_vllm.device != "npu", reason="int8 variant is Ascend-only")
@pytest.mark.qsa_select_paged_decode
def test_qsa_select_paged_decode_perf_int8():
    bench = QsaSelectPagedDecodeBenchmark(
        op_name="qsa_select_paged_decode",
        torch_op=_baseline_op,
        dtypes=[torch.int8],
    )
    bench.set_gems(flaggems_vllm.qsa_select_paged_decode)
    bench.run()
