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

"""Experimental hand-written Cube/Vector pipeline for QSA decode scoring.

This is a probe implementation modelled on the TLE pipeline structure used by
PR #1114 (paged FlashAttention): explicit ``tle.scope(core_mode=...)`` regions,
L1 buffers filled with ``tle.dsa.copy``, GM staging of the Cube result, and
``sync_block_set``/``sync_block_wait`` handshakes between Cube and Vector.

Scope: bf16 QSA decode only.  int8 and unsupported geometries fall back to the
existing production implementation.  This module is intentionally NOT wired
into the production dispatch; compile/probe it explicitly:

    python tools/dbg_qsa_decode_pipeline_probe.py --rows 1

The current CANN 9.2.1 + FlagTree stack is expected to reject the explicit
``sync_block_*`` lowering (see docs/qsa_tle_sync_block_repro.md); this file is
the basis for fixing that lowering, not a validated fast path yet.

Measured with the bytecode-v4 workaround (910B4, rows=512, bf16): the pipeline
is correct (exact top-k set match).  The current best variant groups two pages
per handshake with two independent L1 K buffers and both copies issued before
the dots; score is about 2.57 ms vs 1.50 ms production, i.e. still slower but
much better than the first single-page version (4.45 ms).  Remaining cost is
the GM staging of Cube scores plus the group handshakes.

Attempted shortcuts that do not lower on this stack:

* Cube -> UB via ``tle.dsa.to_buffer``: ``LLVM ERROR: Unknown PIPE``.
* Cube -> L1 and Vector reads L1: address-space mismatch (cbuf vs ub).
* One L1 buffer rewritten multiple times inside one Cube scope: bishengir
  rejects the re-written subview / matmul pattern.  Two independent K buffers
  (the current variant) avoid this.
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

    _TLE_PIPE_OK = True
except Exception:  # pragma: no cover - depends on the FlagTree build
    tle = None
    PIPE = None
    sync_block_set = None
    sync_block_wait = None
    _TLE_PIPE_OK = False

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._ascend.ops.qsa_select_paged_decode import (
    _SCORE_MAX_BLOCK_N,
    _SCORE_NUM_WARPS,
    _SCORE_PAD_HEADS,
    _get_logits,
    _score_programs,
    _select_topk,
    qsa_select_paged_decode as _fallback,
)

logger = logging.getLogger(__name__)


@triton.jit
def _qsa_mqa_paged_score_pipeline_kernel(
    q_pad_ptr,
    k_cache_ptr,
    page_table_ptr,
    visible_blocks_ptr,
    logits_ptr,
    raw_ptr,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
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
    RAW_HEADS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    """Two-slot Cube/Vector pipeline.

    Per program, page i is computed by Cube into slot ``i & 1`` while Vector
    drains slot ``(i - 1) & 1``.  ``sync_block_set/wait`` provide the handoff;
    the raw Cube result is staged in GM because a dot result cannot cross a
    TLE cube scope as an SSA value (the same restriction PR #1114 works
    around by staging scores in GM before the Vector pass).
    """
    heads = tl.arange(0, PAD_HEADS)
    offs = tl.arange(0, BLOCK_N)
    page_stride = tl.num_programs(1)
    lane_page = tl.program_id(1)
    program_slot = tl.program_id(0) * page_stride + lane_page

    qb = tle.dsa.alloc(
        [PAD_HEADS, BLOCK_D], q_pad_ptr.dtype.element_ty, tle.dsa.ascend.L1
    )
    kb = tle.dsa.alloc(
        [BLOCK_N, BLOCK_D], k_cache_ptr.dtype.element_ty, tle.dsa.ascend.L1
    )

    for row in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        visible = tl.load(visible_blocks_ptr + row)
        if visible > block_topk:
            request = row // decode_query_len
            qp = tl.make_block_ptr(
                q_pad_ptr + row * PAD_HEADS * HEAD_DIM,
                (PAD_HEADS, HEAD_DIM),
                (HEAD_DIM, 1),
                (0, 0),
                (PAD_HEADS, HEAD_DIM),
                (1, 0),
            )
            with tle.scope(core_mode="cube"):
                tle.dsa.copy(qp, qb, [PAD_HEADS, HEAD_DIM])

            n_pages = tl.cdiv(visible, PAGE_SIZE)
            prev_tile = 0
            prev_slot = 0
            slot = 0
            iter_i = 0
            have_prev = False

            for tile in tl.range(lane_page, n_pages, page_stride):
                page = tile
                physical_page = tl.load(
                    page_table_ptr + request * stride_table_req + page
                )
                safe_page = tl.minimum(tl.maximum(physical_page, 0), num_pages - 1).to(
                    tl.int64
                )

                # The slot is reused only after the Vector pass of the page two
                # iterations earlier has consumed it.
                if iter_i >= 2:
                    sync_block_wait(
                        "vector", "cube", 20 + slot, PIPE.PIPE_MTE3, PIPE.PIPE_S
                    )

                with tle.scope(core_mode="cube"):
                    kp = tl.make_block_ptr(
                        k_cache_ptr + safe_page * stride_cache_block,
                        (PAGE_SIZE, HEAD_DIM),
                        (stride_cache_token, 1),
                        (0, 0),
                        (PAGE_SIZE, HEAD_DIM),
                        (1, 0),
                    )
                    kv = tle.dsa.subview(kb, [0, 0], [PAGE_SIZE, HEAD_DIM], [1, 1])
                    tle.dsa.copy(kp, kv, [PAGE_SIZE, HEAD_DIM])
                    query = tle.dsa.to_tensor(qb, writable=False)
                    keys = tle.dsa.to_tensor(kb, writable=False)
                    prod = tl.dot(query, tl.trans(keys), out_dtype=tl.float32)
                    raw_slot = raw_ptr + (program_slot * 2 + slot) * PAD_HEADS * BLOCK_N
                    tl.store(
                        raw_slot + heads[:, None] * BLOCK_N + offs[None, :],
                        prod,
                        mask=heads[:, None] < NUM_HEADS,
                    )
                sync_block_set("cube", "vector", 10 + slot, PIPE.PIPE_FIX, PIPE.PIPE_S)

                # Drain the previous page on Vector while Cube works on this
                # one.  The raw scores are read volatile across the GM handoff.
                if have_prev:
                    prev_cols = prev_tile * PAGE_SIZE + offs
                    prev_phys = tl.load(
                        page_table_ptr + request * stride_table_req + prev_tile
                    )
                    prev_live = (
                        (prev_cols < columns)
                        & (prev_cols < visible)
                        & (offs < PAGE_SIZE)
                        & (prev_phys >= 0)
                        & (prev_phys < num_pages)
                    )
                    sync_block_wait(
                        "cube", "vector", 10 + prev_slot, PIPE.PIPE_FIX, PIPE.PIPE_S
                    )
                    with tle.scope(core_mode="vector"):
                        raw_prev = (
                            raw_ptr
                            + (program_slot * 2 + prev_slot) * PAD_HEADS * BLOCK_N
                        )
                        raw_heads = tl.arange(0, RAW_HEADS)
                        prod_prev = tl.load(
                            raw_prev + raw_heads[:, None] * BLOCK_N + offs[None, :],
                            mask=raw_heads[:, None] < NUM_HEADS,
                            other=0.0,
                            volatile=True,
                        )
                        score = tl.sum(tl.maximum(prod_prev, 0.0), axis=0)
                        tl.store(
                            logits_ptr + row * stride_logits_row + prev_cols,
                            score / score_divisor,
                            mask=prev_live,
                        )
                    sync_block_set(
                        "vector", "cube", 20 + prev_slot, PIPE.PIPE_MTE3, PIPE.PIPE_S
                    )

                prev_tile = tile
                prev_slot = slot
                slot = 1 - slot
                iter_i += 1
                have_prev = True

            if have_prev:
                prev_cols = prev_tile * PAGE_SIZE + offs
                prev_phys = tl.load(
                    page_table_ptr + request * stride_table_req + prev_tile
                )
                prev_live = (
                    (prev_cols < columns)
                    & (prev_cols < visible)
                    & (offs < PAGE_SIZE)
                    & (prev_phys >= 0)
                    & (prev_phys < num_pages)
                )
                sync_block_wait(
                    "cube", "vector", 10 + prev_slot, PIPE.PIPE_FIX, PIPE.PIPE_S
                )
                with tle.scope(core_mode="vector"):
                    raw_prev = (
                        raw_ptr + (program_slot * 2 + prev_slot) * PAD_HEADS * BLOCK_N
                    )
                    raw_heads = tl.arange(0, RAW_HEADS)
                    prod_prev = tl.load(
                        raw_prev + raw_heads[:, None] * BLOCK_N + offs[None, :],
                        mask=raw_heads[:, None] < NUM_HEADS,
                        other=0.0,
                        volatile=True,
                    )
                    score = tl.sum(tl.maximum(prod_prev, 0.0), axis=0)
                    tl.store(
                        logits_ptr + row * stride_logits_row + prev_cols,
                        score / score_divisor,
                        mask=prev_live,
                    )


@triton.jit
def _qsa_mqa_paged_score_pipeline_group2_kernel(
    q_pad_ptr,
    k_cache_ptr,
    page_table_ptr,
    visible_blocks_ptr,
    logits_ptr,
    raw_ptr,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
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
    RAW_HEADS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    GROUP: tl.constexpr,
) -> None:
    """Group two pages per Cube/Vector handshake.

    Every page owns a distinct L1 K buffer, so the bishengir restriction on a
    repeatedly written ``subview`` is avoided.  Cube computes ``GROUP`` pages
    (two separate scopes), then Vector drains the previous parity group while
    the next group is already in flight.  Sync density is one set/wait pair per
    group instead of per page.
    """
    heads = tl.arange(0, PAD_HEADS)
    offs = tl.arange(0, BLOCK_N)
    page_stride = tl.num_programs(1)
    lane_page = tl.program_id(1)
    program_slot = tl.program_id(0) * page_stride + lane_page
    raw_prog = raw_ptr + program_slot * 2 * GROUP * PAD_HEADS * BLOCK_N

    qb = tle.dsa.alloc(
        [PAD_HEADS, BLOCK_D], q_pad_ptr.dtype.element_ty, tle.dsa.ascend.L1
    )
    kb0 = tle.dsa.alloc(
        [BLOCK_N, BLOCK_D], k_cache_ptr.dtype.element_ty, tle.dsa.ascend.L1
    )
    kb1 = tle.dsa.alloc(
        [BLOCK_N, BLOCK_D], k_cache_ptr.dtype.element_ty, tle.dsa.ascend.L1
    )

    for row in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        visible = tl.load(visible_blocks_ptr + row)
        if visible > block_topk:
            request = row // decode_query_len
            qp = tl.make_block_ptr(
                q_pad_ptr + row * PAD_HEADS * HEAD_DIM,
                (PAD_HEADS, HEAD_DIM),
                (HEAD_DIM, 1),
                (0, 0),
                (PAD_HEADS, HEAD_DIM),
                (1, 0),
            )
            with tle.scope(core_mode="cube"):
                tle.dsa.copy(qp, qb, [PAD_HEADS, HEAD_DIM])

            n_pages = tl.cdiv(visible, PAGE_SIZE)
            prev_start = 0
            prev_gp = 0
            gp = 0
            gidx = 0
            have_prev = False

            for g_start in tl.range(lane_page, n_pages, GROUP * page_stride):
                base = gp * GROUP
                if gidx >= 2:
                    sync_block_wait(
                        "vector", "cube", 20 + gp, PIPE.PIPE_MTE3, PIPE.PIPE_S
                    )

                page0 = g_start
                page1 = tl.minimum(g_start + page_stride, n_pages - 1)
                phys0 = tl.load(page_table_ptr + request * stride_table_req + page0)
                phys1 = tl.load(page_table_ptr + request * stride_table_req + page1)
                safe0 = tl.minimum(tl.maximum(phys0, 0), num_pages - 1).to(tl.int64)
                safe1 = tl.minimum(tl.maximum(phys1, 0), num_pages - 1).to(tl.int64)

                with tle.scope(core_mode="cube"):
                    kp0 = tl.make_block_ptr(
                        k_cache_ptr + safe0 * stride_cache_block,
                        (PAGE_SIZE, HEAD_DIM),
                        (stride_cache_token, 1),
                        (0, 0),
                        (PAGE_SIZE, HEAD_DIM),
                        (1, 0),
                    )
                    kp1 = tl.make_block_ptr(
                        k_cache_ptr + safe1 * stride_cache_block,
                        (PAGE_SIZE, HEAD_DIM),
                        (stride_cache_token, 1),
                        (0, 0),
                        (PAGE_SIZE, HEAD_DIM),
                        (1, 0),
                    )
                    kv0 = tle.dsa.subview(kb0, [0, 0], [PAGE_SIZE, HEAD_DIM], [1, 1])
                    kv1 = tle.dsa.subview(kb1, [0, 0], [PAGE_SIZE, HEAD_DIM], [1, 1])
                    tle.dsa.copy(kp0, kv0, [PAGE_SIZE, HEAD_DIM])
                    tle.dsa.copy(kp1, kv1, [PAGE_SIZE, HEAD_DIM])
                    query = tle.dsa.to_tensor(qb, writable=False)
                    keys0 = tle.dsa.to_tensor(kb0, writable=False)
                    prod0 = tl.dot(query, tl.trans(keys0), out_dtype=tl.float32)
                    raw0 = raw_prog + (base + 0) * PAD_HEADS * BLOCK_N
                    tl.store(
                        raw0 + heads[:, None] * BLOCK_N + offs[None, :],
                        prod0,
                        mask=heads[:, None] < NUM_HEADS,
                    )
                    keys1 = tle.dsa.to_tensor(kb1, writable=False)
                    prod1 = tl.dot(query, tl.trans(keys1), out_dtype=tl.float32)
                    raw1 = raw_prog + (base + 1) * PAD_HEADS * BLOCK_N
                    tl.store(
                        raw1 + heads[:, None] * BLOCK_N + offs[None, :],
                        prod1,
                        mask=heads[:, None] < NUM_HEADS,
                    )
                sync_block_set("cube", "vector", 10 + gp, PIPE.PIPE_FIX, PIPE.PIPE_S)

                if have_prev:
                    sync_block_wait(
                        "cube", "vector", 10 + prev_gp, PIPE.PIPE_FIX, PIPE.PIPE_S
                    )
                    prev_base = prev_gp * GROUP
                    with tle.scope(core_mode="vector"):
                        for j in tl.static_range(0, GROUP):
                            page = prev_start + j * page_stride
                            if page < n_pages:
                                cols = page * PAGE_SIZE + offs
                                phys = tl.load(
                                    page_table_ptr + request * stride_table_req + page
                                )
                                live = (
                                    (cols < columns)
                                    & (cols < visible)
                                    & (offs < PAGE_SIZE)
                                    & (phys >= 0)
                                    & (phys < num_pages)
                                )
                                rawj = raw_prog + (prev_base + j) * PAD_HEADS * BLOCK_N
                                raw_heads = tl.arange(0, RAW_HEADS)
                                prod_prev = tl.load(
                                    rawj + raw_heads[:, None] * BLOCK_N + offs[None, :],
                                    mask=raw_heads[:, None] < NUM_HEADS,
                                    other=0.0,
                                    volatile=True,
                                )
                                score = tl.sum(tl.maximum(prod_prev, 0.0), axis=0)
                                tl.store(
                                    logits_ptr + row * stride_logits_row + cols,
                                    score / score_divisor,
                                    mask=live,
                                )
                    sync_block_set(
                        "vector", "cube", 20 + prev_gp, PIPE.PIPE_MTE3, PIPE.PIPE_S
                    )

                prev_start = g_start
                prev_gp = gp
                gp = 1 - gp
                gidx += 1
                have_prev = True

            if have_prev:
                sync_block_wait(
                    "cube", "vector", 10 + prev_gp, PIPE.PIPE_FIX, PIPE.PIPE_S
                )
                prev_base = prev_gp * GROUP
                with tle.scope(core_mode="vector"):
                    for j in tl.static_range(0, GROUP):
                        page = prev_start + j * page_stride
                        if page < n_pages:
                            cols = page * PAGE_SIZE + offs
                            phys = tl.load(
                                page_table_ptr + request * stride_table_req + page
                            )
                            live = (
                                (cols < columns)
                                & (cols < visible)
                                & (offs < PAGE_SIZE)
                                & (phys >= 0)
                                & (phys < num_pages)
                            )
                            rawj = raw_prog + (prev_base + j) * PAD_HEADS * BLOCK_N
                            raw_heads = tl.arange(0, RAW_HEADS)
                            prod_prev = tl.load(
                                rawj + raw_heads[:, None] * BLOCK_N + offs[None, :],
                                mask=raw_heads[:, None] < NUM_HEADS,
                                other=0.0,
                                volatile=True,
                            )
                            score = tl.sum(tl.maximum(prod_prev, 0.0), axis=0)
                            tl.store(
                                logits_ptr + row * stride_logits_row + cols,
                                score / score_divisor,
                                mask=live,
                            )


def qsa_select_paged_decode_pipeline(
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
    """Compile/probe entry point for the hand-written pipeline.

    int8 and geometries outside the pipeline's page<=BLOCK_N / pow2-head_dim
    envelope fall back to the production implementation.
    """
    if (
        not _TLE_PIPE_OK
        or q.dtype != torch.bfloat16
        or k_cache.dtype != torch.bfloat16
        or q_scale is not None
        or k_scale is not None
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
    head_dim = q.shape[2]
    page_size = k_cache.shape[1]
    block_d = triton.next_power_of_2(head_dim)
    if (
        rows == 0
        or q.shape[1] > _SCORE_PAD_HEADS
        or head_dim != block_d
        or page_size > _SCORE_MAX_BLOCK_N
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

    block_topk = token_topk // compress_ratio
    columns = page_table.shape[1] * page_size
    logits = _get_logits(rows, columns, q.device, slack=0)
    block_n = max(16, triton.next_power_of_2(page_size))
    if block_n > _SCORE_MAX_BLOCK_N or block_n < page_size:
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

    q_pad = torch.zeros(
        (rows, _SCORE_PAD_HEADS, head_dim), dtype=q.dtype, device=q.device
    )
    q_pad[:, : q.shape[1]].copy_(q)

    cores = _score_programs(q.device.index)
    grid0 = min(rows, cores)
    grid1 = max(1, cores // grid0)
    programs = grid0 * grid1
    raw = torch.empty(
        (programs, 4, _SCORE_PAD_HEADS, block_n),
        dtype=torch.float32,
        device=q.device,
    )

    with torch_device_fn.device(q.device):
        _qsa_mqa_paged_score_pipeline_group2_kernel[(grid0, grid1)](
            q_pad,
            k_cache,
            page_table,
            visible_blocks,
            logits,
            raw,
            k_cache.stride(0),
            k_cache.stride(1),
            page_table.stride(0),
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
            RAW_HEADS=max(4, triton.next_power_of_2(q.shape[1])),
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            GROUP=2,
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


__all__ = ["qsa_select_paged_decode_pipeline"]
