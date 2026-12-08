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

"""Experimental TensorView row-gather score kernel for QSA decode.

The production kernel treats every K page as a scalar and issues per-lane
addressing for the paged K load.  Ascend DMA can gather discrete rows when the
row pattern is regular, which is what TensorView exposes:

    flat cache: [num_pages * page_size, head_dim]
    view:       sparse_dim=[0], tile=[BLOCK_COLS, head_dim]

For a 256-column logical tile we build the physical row id of every logical
column (``physical_page * page_size + page_offset``), then a single
``tle.tile_load`` brings the entire [256, head_dim] tile into UB.  The tile is
used directly by ``tl.dot(q, K^T)``, so page boundaries do not create scalar
per-lane gathers in the Triton IR.

Scope: bf16, contiguous paged cache, experimental only.  int8 and non-flat
cache layouts fall back to the production implementation.
"""

import logging

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle as tle

    _TV_OK = True
except Exception:  # pragma: no cover - depends on the FlagTree build
    tle = None
    _TV_OK = False

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode import (
    _SCORE_NUM_WARPS,
    _SCORE_PAD_HEADS,
    _get_logits,
    _score_programs,
    _select_topk,
    qsa_select_paged_decode as _fallback,
)

logger = logging.getLogger(__name__)

_BLOCK_COLS = 256


@triton.jit
def _qsa_score_tensorview_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_table_req,
    stride_logits_row,
    columns,
    num_rows,
    num_pages,
    decode_query_len,
    block_topk,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAD_HEADS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    heads = tl.arange(0, PAD_HEADS)
    dims = tl.arange(0, BLOCK_D)
    cols_off = tl.arange(0, BLOCK_COLS)
    tile_stride = tl.num_programs(1)
    lane_tile = tl.program_id(1)
    n_tiles = tl.cdiv(columns, BLOCK_COLS)
    ub = tle.dsa.alloc(
        [BLOCK_COLS, HEAD_DIM], k_cache_ptr.dtype.element_ty, tle.dsa.ascend.UB
    )
    l1 = tle.dsa.alloc(
        [BLOCK_COLS, HEAD_DIM], k_cache_ptr.dtype.element_ty, tle.dsa.ascend.L1
    )

    # Flattened [page, page_offset] -> row view of the paged cache.  The cache
    # is contiguous along head_dim (validated on the host).
    view = tle.make_gather_scatter_view(
        k_cache_ptr,
        shape=[num_pages * PAGE_SIZE, HEAD_DIM],
        strides=[HEAD_DIM, 1],
        tile=[BLOCK_COLS, HEAD_DIM],
        sparse_dim=[0],
        padding_value="zero",
        bounds_check=True,
    )

    for row in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        visible = tl.load(visible_blocks_ptr + row)
        if visible > block_topk:
            request = row // decode_query_len
            qt = tl.load(
                q_ptr
                + row * stride_q_row
                + heads[:, None] * stride_q_head
                + dims[None, :],
                mask=heads[:, None] < NUM_HEADS,
                other=0.0,
            )
            for tile in tl.range(lane_tile, n_tiles, tile_stride):
                cols = tile * BLOCK_COLS + cols_off
                logical_page = tl.minimum(cols // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
                physical = tl.load(
                    page_table_ptr + request * stride_table_req + logical_page,
                    mask=cols < columns,
                    other=-1,
                ).to(tl.int32)
                rows = physical * PAGE_SIZE + (cols % PAGE_SIZE)
                rows = tl.where(cols < columns, rows, -1).to(tl.int32)
                kv_ub = tle.tile_load(
                    view,
                    index=(rows, 0),
                    dst_space=tle.language.dsa.ascend.UB,
                )
                tle.dsa.to_buffer(kv_ub, bind_buffer=ub)
                tle.dsa.copy(ub, l1, [BLOCK_COLS, HEAD_DIM])
                kv = tle.dsa.to_tensor(l1, writable=False)
                prod = tl.dot(qt, tl.trans(kv), out_dtype=tl.float32)
                score = tl.sum(tl.maximum(prod, 0.0), axis=0)
                tl.store(
                    logits_ptr + row * stride_logits_row + cols,
                    score / score_divisor,
                    mask=(cols < columns) & (cols < visible),
                )


def qsa_select_paged_decode_tensorview(
    q,
    k_cache,
    page_table,
    visible_blocks,
    token_topk,
    compress_ratio,
    decode_query_len,
    block_indices,
    q_scale=None,
    k_scale=None,
) -> None:
    """Experimental TensorView row-gather score path (bf16)."""
    if (
        not _TV_OK
        or q.dtype != torch.bfloat16
        or k_cache.dtype != torch.bfloat16
        or q_scale is not None
        or k_scale is not None
        or q.shape[2] != triton.next_power_of_2(q.shape[2])
        or q.shape[1] > _SCORE_PAD_HEADS
        or k_cache.stride(1) != q.shape[2]
        or k_cache.stride(0) != k_cache.shape[1] * q.shape[2]
    ):
        return _fallback(
            q,
            k_cache,
            page_table,
            visible_blocks,
            token_topk,
            compress_ratio,
            decode_query_len,
            block_indices,
            q_scale,
            k_scale,
        )

    rows = q.shape[0]
    if rows == 0:
        return
    head_dim = q.shape[2]
    page_size = k_cache.shape[1]
    block_topk = token_topk // compress_ratio
    columns = page_table.shape[1] * page_size
    logits = _get_logits(rows, columns, q.device, slack=0)
    cores = _score_programs(q.device.index)
    grid0 = min(rows, cores)
    grid1 = max(1, cores // grid0)

    with torch_device_fn.device(q.device):
        _qsa_score_tensorview_kernel[(grid0, grid1)](
            q,
            k_cache,
            page_table,
            visible_blocks,
            logits,
            q.stride(0),
            q.stride(1),
            page_table.stride(0),
            logits.stride(0),
            columns,
            rows,
            k_cache.shape[0],
            decode_query_len,
            block_topk,
            float(head_dim**0.5),
            PAGE_SIZE=page_size,
            PAGE_TABLE_WIDTH=page_table.shape[1],
            NUM_HEADS=q.shape[1],
            HEAD_DIM=head_dim,
            PAD_HEADS=_SCORE_PAD_HEADS,
            BLOCK_COLS=_BLOCK_COLS,
            BLOCK_D=head_dim,
            num_warps=_SCORE_NUM_WARPS,
            multibuffer=False,
        )
        _select_topk(
            logits,
            visible_blocks,
            block_indices,
            rows,
            columns,
            block_topk,
            decode_query_len,
        )


__all__ = ["qsa_select_paged_decode_tensorview"]
