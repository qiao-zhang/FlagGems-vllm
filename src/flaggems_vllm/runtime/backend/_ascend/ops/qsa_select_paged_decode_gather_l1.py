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

"""Experimental QSA decode score via the ``gather_gm_to_l1`` custom op.

``tile_load`` currently only lowers to UB; the registered custom op
``gather_gm_to_l1`` instead gathers row-contiguous GM rows directly into a
4D L1/CBUF tile with ND2NZ, which is exactly what ``tl.dot`` consumes.  The
FlagTree tutorial ``test_custom_ops.py::test_gather_gm_to_l1`` verifies this
with a following ``tl.dot``.

This module builds the logical-column -> physical-row index once per call,
then scores ``BLOCK_COLS`` columns per gather + dot.  It is bf16-only and not
wired into production dispatch.
"""

import logging

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle as tle
    from triton.experimental.tle.language.dsa.ascend import (
        PIPE,
        sync_block_set,
        sync_block_wait,
    )
except Exception:  # pragma: no cover
    tle = None
    PIPE = None
    sync_block_set = None
    sync_block_wait = None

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
_IDX_BLOCK = 1024


@triton.jit
def _qsa_row_index_kernel(
    page_table_ptr,
    idx_ptr,
    n_elements,
    columns,
    num_pages,
    decode_query_len,
    stride_table_req,
    PAGE_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    row = offs // columns
    col = offs % columns
    request = row // decode_query_len
    logical_page = tl.minimum(col // PAGE_SIZE, (columns // PAGE_SIZE) - 1)
    phys = tl.load(
        page_table_ptr + request * stride_table_req + logical_page,
        mask=offs < n_elements,
        other=0,
    ).to(tl.int32)
    safe_phys = tl.minimum(tl.maximum(phys, 0), num_pages - 1)
    idx = safe_phys * PAGE_SIZE + (col % PAGE_SIZE)
    tl.store(idx_ptr + offs, idx, mask=offs < n_elements)


@triton.jit
def _qsa_score_gather_l1_kernel(
    q_ptr,
    k_cache_ptr,
    idx_ptr,
    visible_blocks_ptr,
    logits_ptr,
    raw_ptr,
    stride_q_row,
    stride_q_head,
    stride_logits_row,
    columns,
    num_rows,
    num_pages,
    decode_query_len,
    block_topk,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAD_HEADS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
) -> None:
    heads = tl.arange(0, PAD_HEADS)
    cols_off = tl.arange(0, BLOCK_COLS)
    tile_stride = tl.num_programs(1)
    lane_tile = tl.program_id(1)
    n_tiles = tl.cdiv(columns, BLOCK_COLS)
    program_slot = tl.program_id(0) * tile_stride + lane_tile

    for row in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        visible = tl.load(visible_blocks_ptr + row)
        if visible > block_topk:
            qt = tl.load(
                q_ptr
                + row * stride_q_row
                + heads[:, None] * stride_q_head
                + tl.arange(0, HEAD_DIM)[None, :],
                mask=heads[:, None] < NUM_HEADS,
                other=0.0,
            )
            src = tl.make_block_ptr(
                base=k_cache_ptr,
                shape=(num_pages * PAGE_SIZE, HEAD_DIM),
                strides=(HEAD_DIM, 1),
                offsets=(0, 0),
                block_shape=(BLOCK_COLS, HEAD_DIM),
                order=(1, 0),
            )
            iter_i = 0
            raw_slot = raw_ptr + program_slot * PAD_HEADS * BLOCK_COLS
            for tile in tl.range(lane_tile, n_tiles, tile_stride):
                if iter_i > 0:
                    sync_block_wait("vector", "cube", 20, PIPE.PIPE_MTE3, PIPE.PIPE_S)
                tile_start = tile * BLOCK_COLS
                idx = tl.make_block_ptr(
                    base=idx_ptr + row * columns + tile_start,
                    shape=(BLOCK_COLS, 1),
                    strides=(1, 1),
                    offsets=(0, 0),
                    block_shape=(BLOCK_COLS, 1),
                    order=(1, 0),
                )
                with tle.scope(core_mode="cube"):
                    tile_k = tl.full(
                        (BLOCK_COLS, HEAD_DIM),
                        0,
                        k_cache_ptr.dtype.element_ty,
                    )
                    tile_k = tle.dsa.ascend.raw(
                        "gather_gm_to_l1",
                        src,
                        idx,
                        BLOCK_COLS,
                        HEAD_DIM,
                        out=tile_k,
                    )
                    prod = tl.dot(qt, tl.trans(tile_k), out_dtype=tl.float32)
                    tl.store(
                        raw_slot + heads[:, None] * BLOCK_COLS + cols_off[None, :],
                        prod,
                        mask=heads[:, None] < NUM_HEADS,
                    )
                sync_block_set("cube", "vector", 10, PIPE.PIPE_FIX, PIPE.PIPE_S)
                sync_block_wait("cube", "vector", 10, PIPE.PIPE_FIX, PIPE.PIPE_S)
                with tle.scope(core_mode="vector"):
                    raw_heads = tl.arange(0, NUM_HEADS)
                    prod_prev = tl.load(
                        raw_slot + raw_heads[:, None] * BLOCK_COLS + cols_off[None, :],
                        mask=raw_heads[:, None] < NUM_HEADS,
                        other=0.0,
                        volatile=True,
                    )
                    score = tl.sum(tl.maximum(prod_prev, 0.0), axis=0)
                    cols = tile_start + cols_off
                    tl.store(
                        logits_ptr + row * stride_logits_row + cols,
                        score / score_divisor,
                        mask=(cols < columns) & (cols < visible),
                    )
                sync_block_set("vector", "cube", 20, PIPE.PIPE_MTE3, PIPE.PIPE_S)
                iter_i += 1
            if iter_i > 0:
                sync_block_wait("vector", "cube", 20, PIPE.PIPE_MTE3, PIPE.PIPE_S)


def qsa_select_paged_decode_gather_l1(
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
    """Experimental gather_gm_to_l1 score path (bf16)."""
    if (
        tle is None
        or q.dtype != torch.bfloat16
        or k_cache.dtype != torch.bfloat16
        or q_scale is not None
        or k_scale is not None
        or q.shape[2] != triton.next_power_of_2(q.shape[2])
        or q.shape[1] > _SCORE_PAD_HEADS
        or k_cache.stride(1) != q.shape[2]
        or k_cache.stride(0) != k_cache.shape[1] * q.shape[2]
        or (page_table.shape[1] * k_cache.shape[1]) % _BLOCK_COLS != 0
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
    idx = torch.empty((rows, columns), dtype=torch.int32, device=q.device)
    cores = _score_programs(q.device.index)
    grid0 = min(rows, cores)
    grid1 = max(1, cores // grid0)
    raw = torch.empty(
        (grid0 * grid1, _SCORE_PAD_HEADS, _BLOCK_COLS),
        dtype=torch.float32,
        device=q.device,
    )

    with torch_device_fn.device(q.device):
        _qsa_row_index_kernel[(triton.cdiv(rows * columns, _IDX_BLOCK),)](
            page_table,
            idx,
            rows * columns,
            columns,
            k_cache.shape[0],
            decode_query_len,
            page_table.stride(0),
            PAGE_SIZE=page_size,
            BLOCK=_IDX_BLOCK,
        )
        _qsa_score_gather_l1_kernel[(grid0, grid1)](
            q,
            k_cache,
            idx,
            visible_blocks,
            logits,
            raw,
            q.stride(0),
            q.stride(1),
            logits.stride(0),
            columns,
            rows,
            k_cache.shape[0],
            decode_query_len,
            block_topk,
            float(head_dim**0.5),
            PAGE_SIZE=page_size,
            NUM_HEADS=q.shape[1],
            HEAD_DIM=head_dim,
            PAD_HEADS=_SCORE_PAD_HEADS,
            BLOCK_COLS=_BLOCK_COLS,
            num_warps=_SCORE_NUM_WARPS,
            disable_auto_cv_work_space_manage=True,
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


__all__ = ["qsa_select_paged_decode_gather_l1"]
