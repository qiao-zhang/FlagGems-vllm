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

"""QSA decode compressed-block selection (Ascend).

Same operator contract as ``flaggems_vllm.ops.qsa_select_paged_decode``
(see that module's docstring), plus an int8 variant for backends without
fp8: int8 q/k_cache carry per-token-head dequant scales (q_scale
[rows, heads], k_scale [blocks, page_size, 1]) and score per CANN's
QuantLightningIndexer semantics,
``score[c] = sum_h relu(qs_h * ks_c * (q_h . k_c)) / sqrt(head_dim)``.

Ascend specifics: scoring uses a page-tiled, persistent cube kernel
(``tl.dot`` on the AIC side): the physical page is a scalar per work item
so the K tile load is affine (the prerequisite for cube lowering on this
backend), and a small grid (~cube core count) loops over (row, tile) work
items, amortizing the per-tile cube/vector sync.  Shapes that cannot use
the dot path (heads > 16 or non-pow2 head_dim) raise NotImplementedError.
Top-k dispatches between three TLE-custom-op backends when the flagtree
build provides them (e.g. flagtree 0.7.1a1 + bishengir 1.2.0 via PATH):
the PR #6354 sort-based ``topk`` at rows <= 8 (lightest at tiny batches),
``top_k_per_row_decode`` up to 64 rows (its segsort fast route's limit),
the Ascend ``persistent_topk`` beyond — at 65-255 rows the TLE decode
falls into its slower sampled pipeline, and from 256 rows persistent wins
by ~5% anyway (measured on 910B, columns=16896).  Without TLE custom ops
everything uses persistent_topk's radix-histogram route (~300us/row).  The TLE
decode path serves decode_query_len == 1 only; longer speculative queries
stay on persistent_topk.
"""

import logging
import os
import warnings
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.qsa_select_paged_decode import _MAX_BLOCK_TOPK, _get_logits
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._ascend.ops.persistent_topk import persistent_topk

try:
    from flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_decode import (
        _TLE_IMPORT_OK,
    )
    from flaggems_vllm.runtime.backend._ascend.ops.top_k_per_row_decode import (
        top_k_per_row_decode as _tle_top_k_per_row_decode,
    )
except Exception:  # pragma: no cover - depends on the installed FlagTree
    _TLE_IMPORT_OK = False
    _tle_top_k_per_row_decode = None

try:
    from flaggems_vllm.runtime.backend._ascend.ops.topk import topk as _pr_topk

    _PR_TOPK_OK = True
except Exception:  # pragma: no cover - the PR topk may not be present
    _pr_topk = None
    _PR_TOPK_OK = False

logger = logging.getLogger(__name__)

# Ascend supports bf16 (page-aligned compressed cache) and int8 (with
# dequant scales); fp8 cast kernels are missing on torch_npu for 910B.
_ASCEND_QSA_DTYPES = (torch.bfloat16, torch.int8)
_INT8_SCALE_DTYPES = (torch.float16, torch.float32)

_SCORE_BLOCK_N = 128
_SCORE_NUM_WARPS = 4
_SCORE_PAD_HEADS = 16  # tl.dot minimum M

_TOPK_WS_CACHE: dict = {}


@lru_cache(maxsize=None)
def _score_programs(device_index):
    """Persistent grid size: ~cube core count (measured to saturate at 20
    on 910B), with a safe fallback when the property query fails."""
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(device_index)
        for key in ("cube_core_num", "aic_core_num", "num_aicore"):
            count = props.get(key)
            if isinstance(count, int) and count > 0:
                return min(20, count)
    except (AttributeError, RuntimeError, TypeError):
        pass
    return 20


# persistent_topk's radix route batches rows by workspace capacity
# (~17056B/row) and its batch loop does not offset later batches — size the
# workspace so every row fits in one batch.
_TOPK_WS_BYTES_PER_ROW = 20480


def _get_topk_workspace(device, rows: int) -> torch.Tensor:
    key = (device, rows)
    buf = _TOPK_WS_CACHE.get(key)
    if buf is None:
        size = max(1024 * 1024, rows * _TOPK_WS_BYTES_PER_ROW)
        buf = torch.empty((size,), dtype=torch.uint8, device=device)
        _TOPK_WS_CACHE[key] = buf
    return buf


# TLE topk (top_k_per_row_decode) is preferred when the flagtree build
# provides the dsa custom ops (measured ~torch.topk level, i.e. hundreds of
# us instead of persistent_topk's ~300us/row radix route).  Only
# decode_query_len == 1 maps onto its (next_n, seq_lens) contract without
# extra compute: row i then covers exactly [0, visible_blocks[i]).
# FLAGGEMS_ASCEND_QSA_TOPK=persistent forces the fallback (debug/benchmark).
_TLE_TOPK_ENABLED = _TLE_IMPORT_OK
_TLE_TOPK_ENV = "FLAGGEMS_ASCEND_QSA_TOPK"
_TLE_TOPK_BAD_VOCAB: set = set()  # per-vocab compile failures (UB overflow)

# Probed failure zones of the TLE pipeline (flagtree 0.7.1a1 + bishengir
# 1.2.0, tools/dbg_ascend_tle_topk_probe.py) — route around them until the
# upstream op is fixed:
#   * vocab an exact multiple of 4096 with >= 4 full segments (16384,
#     32768): the segsort merge SILENTLY drops ~12% of the true top-k
#   * vocab > 32768: outside the probed scope
#   * rowsort UB-overflows at vocab 5632-6144 (and possibly lower): those
#     raise at compile time and are caught per-vocab into _TLE_TOPK_BAD_VOCAB
_TLE_TOPK_SEG = 4096

# Rows split between the two TLE-capable topk backends (both compile the
# dsa custom ops now; measured on 910B, columns=16896, bf16/int8):
# top_k_per_row_decode wins at small batches, and its segsort fast route
# only covers rows <= 64 — at 65-255 rows it falls into the sampled
# pipeline and costs ~3-4x persistent_topk (stage profile: 1534us vs ~400us
# at 128 rows).  Above 256 rows persistent_topk's persistent-segmerge route
# wins by ~5%.  So TLE decode only serves rows <= 64.
_TLE_TOPK_MAX_ROWS = 64


def _tle_topk_safe(columns: int) -> bool:
    if columns > 32768:
        return False
    return not (columns % _TLE_TOPK_SEG == 0 and columns // _TLE_TOPK_SEG >= 4)


@triton.jit
def _pr_topk_fixup_kernel(vals, idx, out, numel, BLOCK: tl.constexpr):
    # PR topk selects -inf columns when a row is underfilled; our contract
    # pads those slots with -1 instead
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < numel
    v = tl.load(vals + offs, mask=m)
    i = tl.load(idx + offs, mask=m)
    tl.store(out + offs, tl.where(v == -float("inf"), -1, i), mask=m)


def _select_topk(
    logits,
    visible_blocks,
    block_indices,
    rows,
    columns,
    block_topk,
    decode_query_len,
) -> None:
    mode = os.environ.get(_TLE_TOPK_ENV, "auto").lower()
    if (mode == "pr" or (mode == "auto" and rows <= 8)) and _PR_TOPK_OK:
        # PR #6354's Ascend topk (sort-based, TLE custom ops): returns
        # (values, int32 indices); copy indices into our output buffer
        vals, idx = _pr_topk(logits, k=block_topk)
        _pr_topk_fixup_kernel[(triton.cdiv(idx.numel(), 1024),)](
            vals, idx, block_indices, idx.numel(), BLOCK=1024
        )
        return
    if (
        _TLE_TOPK_ENABLED
        and mode != "persistent"
        and decode_query_len == 1
        and rows < _TLE_TOPK_MAX_ROWS
        and columns not in _TLE_TOPK_BAD_VOCAB
        and _tle_topk_safe(columns)
    ):
        try:
            _tle_top_k_per_row_decode(
                logits,
                1,
                visible_blocks,
                block_indices,
                rows,
                logits.stride(0),
                logits.stride(1),
                block_topk,
            )
            return
        except Exception as exc:
            # route-specific compile failure (e.g. rowsort UB overflow):
            # blacklist this vocab only — other vocab sizes stay on TLE
            _TLE_TOPK_BAD_VOCAB.add(columns)
            warnings.warn(
                "[flaggems_vllm] Ascend TLE top_k_per_row_decode failed for "
                f"columns={columns} ({type(exc).__name__}); that vocab size "
                "falls back to persistent_topk",
                stacklevel=2,
            )
    persistent_topk(
        logits,
        visible_blocks,
        block_indices,
        _get_topk_workspace(logits.device, rows),
        k=block_topk,
        max_seq_len=columns,
    )


@triton.jit
def _qsa_mqa_paged_score_dot_kernel(
    q_ptr,
    k_cache_ptr,
    q_scale_ptr,
    k_scale_ptr,
    page_table_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_kscale_block,
    stride_table_req,
    stride_logits_row,
    columns,
    num_rows,
    num_pages,
    decode_query_len,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    TILES_PER_PAGE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAD_HEADS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WITH_SCALE: tl.constexpr,
    NUM_TILES: tl.constexpr,
) -> None:
    """Cube score kernel, persistent: a small grid (~cube core count)
    loops over (row, tile) work items.  Page-tiled so the physical page is
    a scalar per work item and the K tile load is affine — the prerequisite
    for tl.dot to lower to the cube unit on this backend (a per-lane gather
    scalarizes it, per the fused_moe playbook).  K is read (BLOCK_N,
    HEAD_DIM) contiguous and transposed via tl.trans (folded into mmadL1).
    The 4 indexer heads are zero-padded to PAD_HEADS (tl.dot minimum M);
    padded heads contribute zero score.  int8 (WITH_SCALE) dots natively to
    int32 — exact — then applies the dequant scales in fp32.

    The persistent structure is what pays: the dot path's per-tile
    cube/vector sync and launch overheads amortize across the work loop
    (measured ~4-8x vs the per-tile-program form at decode shapes).
    """
    heads = tl.arange(0, PAD_HEADS)
    dims = tl.arange(0, BLOCK_D)
    for work in range(tl.program_id(0), num_rows * NUM_TILES, tl.num_programs(0)):
        row = work // NUM_TILES
        tile = work % NUM_TILES
        page = tile // TILES_PER_PAGE
        offs = (tile % TILES_PER_PAGE) * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = page * PAGE_SIZE + offs
        visible = tl.load(visible_blocks_ptr + row)
        if page * PAGE_SIZE < visible:
            request = row // decode_query_len
            physical_page = tl.load(page_table_ptr + request * stride_table_req + page)
            live = (
                (cols < columns)
                & (cols < visible)
                & (offs < PAGE_SIZE)
                & (physical_page >= 0)
                & (physical_page < num_pages)
            )
            qt = tl.load(
                q_ptr
                + row * stride_q_row
                + heads[:, None] * stride_q_head
                + dims[None, :],
                mask=heads[:, None] < NUM_HEADS,
                other=0.0,
            )
            safe_page = tl.maximum(physical_page, 0).to(tl.int64)
            keys = tl.load(
                k_cache_ptr
                + safe_page * stride_cache_block
                + offs[:, None] * stride_cache_token
                + dims[None, :],
                mask=offs[:, None] < PAGE_SIZE,
                other=0.0,
            )
            if WITH_SCALE:
                qs = tl.load(
                    q_scale_ptr + row * NUM_HEADS + heads,
                    mask=heads < NUM_HEADS,
                    other=0.0,
                ).to(tl.float32)
                ks = tl.load(
                    k_scale_ptr + safe_page * stride_kscale_block + offs,
                    mask=offs < PAGE_SIZE,
                    other=0.0,
                ).to(tl.float32)
                prod = (
                    tl.dot(qt, tl.trans(keys), out_dtype=tl.int32).to(tl.float32)
                    * qs[:, None]
                    * ks[None, :]
                )
            else:
                prod = tl.dot(qt, tl.trans(keys), out_dtype=tl.float32)
            # Padded q rows are exactly zero -> their dot rows are zero and
            # relu keeps them zero; no head mask needed on the output.
            score = tl.sum(tl.maximum(prod, 0.0), axis=0)
            # Store -inf for non-live columns too: consumers that scan the
            # whole row (e.g. the PR topk, which has no visible-length
            # input) must not see uninitialized garbage there.
            tl.store(
                logits_ptr + row * stride_logits_row + cols,
                tl.where(live, score / score_divisor, -float("inf")),
                mask=(cols < columns) & (cols < (page + 1) * PAGE_SIZE),
            )
        else:
            # tiles fully beyond visible are skipped by the guard above;
            # store -inf for them too so no garbage remains in the buffer
            tl.store(
                logits_ptr + row * stride_logits_row + cols,
                tl.full((BLOCK_N,), -float("inf"), dtype=tl.float32),
                mask=(cols < columns) & (cols < (page + 1) * PAGE_SIZE),
            )


def qsa_select_paged_decode(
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
    """See the generic module's docstring for the operator contract.

    int8 variant (Ascend): ``q`` int8 [rows, heads, head_dim] with
    ``q_scale`` [rows, heads] and ``k_cache`` int8 [blocks, page_size, 1,
    head_dim] with ``k_scale`` [blocks, page_size, 1] dequant scales
    (fp16 or fp32); scores follow the CANN QuantLightningIndexer formula.
    """
    logger.debug("GEMS_ASCEND QSA_SELECT_PAGED_DECODE")
    if q.dtype != k_cache.dtype:
        raise ValueError("QSA decode: q and k_cache must have the same dtype")
    if q.dtype not in _ASCEND_QSA_DTYPES:
        raise NotImplementedError(
            f"QSA decode: unsupported dtype {q.dtype}; "
            f"supported: {_ASCEND_QSA_DTYPES}"
        )
    is_int8 = q.dtype == torch.int8
    if is_int8 != (q_scale is not None and k_scale is not None):
        raise ValueError(
            "QSA decode: int8 q/k_cache require q_scale and k_scale; "
            "scales are only valid together with int8 inputs"
        )
    if is_int8:
        if q_scale.dtype not in _INT8_SCALE_DTYPES:
            raise ValueError(
                f"QSA decode: q_scale must be fp16/fp32, got {q_scale.dtype}"
            )
        if k_scale.dtype not in _INT8_SCALE_DTYPES:
            raise ValueError(
                f"QSA decode: k_scale must be fp16/fp32, got {k_scale.dtype}"
            )
    if q.ndim != 3:
        raise ValueError("QSA decode: q must be [rows, heads, head_dim]")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError("QSA decode: k_cache must be [blocks, page_size, 1, dim]")
    if page_table.ndim != 2 or page_table.dtype != torch.int32:
        raise ValueError("QSA decode: page_table must be int32 [requests, pages]")
    if visible_blocks.dtype != torch.int32:
        raise NotImplementedError(
            f"QSA decode: visible_blocks must be int32, got " f"{visible_blocks.dtype}"
        )
    if block_indices.dtype != torch.int32:
        raise TypeError("QSA decode: block_indices must be int32")
    if (
        q.stride(-1) != 1
        or k_cache.stride(-1) != 1
        or page_table.stride(-1) != 1
        or visible_blocks.stride(0) != 1
        or block_indices.stride(-1) != 1
    ):
        raise ValueError(
            "QSA decode: tensors must be contiguous in their innermost dim"
        )
    if compress_ratio <= 0 or token_topk % compress_ratio != 0:
        raise ValueError("QSA decode: token_topk must be a multiple of ratio")
    block_topk = token_topk // compress_ratio
    if block_topk < 1 or block_topk > _MAX_BLOCK_TOPK:
        raise NotImplementedError(
            f"QSA decode: block_topk must be in [1, {_MAX_BLOCK_TOPK}], "
            f"got {block_topk}"
        )
    rows = q.shape[0]
    if decode_query_len <= 0 or rows % decode_query_len != 0:
        raise ValueError("QSA decode: rows must be a multiple of query len")
    num_requests = rows // decode_query_len
    if page_table.shape[0] != num_requests:
        raise ValueError("QSA decode: page_table rows must equal num_requests")
    if visible_blocks.shape != (rows,):
        raise ValueError("QSA decode: visible_blocks must match query rows")
    if block_indices.shape != (rows, block_topk):
        raise ValueError(
            f"QSA decode: block_indices must be {(rows, block_topk)}, "
            f"got {tuple(block_indices.shape)}"
        )
    if is_int8:
        if q_scale.shape != (rows, q.shape[1]):
            raise ValueError(
                f"QSA decode: q_scale must be {(rows, q.shape[1])}, "
                f"got {tuple(q_scale.shape)}"
            )
        if k_scale.shape != k_cache.shape[:3]:
            raise ValueError(
                f"QSA decode: k_scale must be {tuple(k_cache.shape[:3])}, "
                f"got {tuple(k_scale.shape)}"
            )
        if q_scale.stride(-1) != 1 or q_scale.stride(0) != q.shape[1]:
            raise ValueError("QSA decode: q_scale must be contiguous")
        if k_scale.stride(-1) != 1 or k_scale.stride(1) != 1:
            raise ValueError("QSA decode: k_scale must be contiguous")
    if rows == 0:
        return

    columns = page_table.shape[1] * k_cache.shape[1]
    logits = _get_logits(rows, columns, q.device)
    head_dim = q.shape[2]
    block_d = max(16, triton.next_power_of_2(head_dim))
    # The dot path needs exact-pow2 head_dim (no K-dim masking in the dot)
    # and heads within the M=16 pad; anything else is unsupported.
    if q.shape[1] > _SCORE_PAD_HEADS or head_dim != block_d:
        raise NotImplementedError(
            f"QSA decode: unsupported geometry heads={q.shape[1]} "
            f"head_dim={head_dim}; the Ascend score kernel supports "
            f"heads<=16 and pow2 head_dim"
        )

    with torch_device_fn.device(q.device):
        tiles_per_page = triton.cdiv(k_cache.shape[1], _SCORE_BLOCK_N)
        tiles = page_table.shape[1] * tiles_per_page
        # persistent grid: ~cube core count, capped by total work items
        grid = (min(_score_programs(q.device.index), rows * tiles),)
        _qsa_mqa_paged_score_dot_kernel[grid](
            q,
            k_cache,
            q_scale if is_int8 else q,
            k_scale if is_int8 else q,
            page_table,
            visible_blocks,
            logits,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_scale.stride(0) if is_int8 else 0,
            page_table.stride(0),
            logits.stride(0),
            columns,
            rows,
            k_cache.shape[0],
            decode_query_len,
            float(head_dim**0.5),
            PAGE_SIZE=k_cache.shape[1],
            TILES_PER_PAGE=tiles_per_page,
            NUM_HEADS=q.shape[1],
            HEAD_DIM=head_dim,
            PAD_HEADS=_SCORE_PAD_HEADS,
            BLOCK_N=_SCORE_BLOCK_N,
            BLOCK_D=block_d,
            WITH_SCALE=is_int8,
            NUM_TILES=tiles,
            num_warps=_SCORE_NUM_WARPS,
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


__all__ = ["qsa_select_paged_decode"]
