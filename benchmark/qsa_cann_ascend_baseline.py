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

"""CANN lightning-indexer baseline for qsa_select_paged_decode on Ascend.

Wraps the official CANN ops the same way vllm-ascend production does
(``vllm_ascend/models/qwen4_exp/lightning_indexer.py``):

- bf16: ``npu_lightning_indexer`` — supports the QSA head count (4) directly.
- int8: ``npu_quant_lightning_indexer`` — this CANN build only accepts
  Q_N=64 (verified by ``tools/dbg_ascend_qli_probe.py``), so the 4 indexer
  heads are padded to 64 with zero weights, which contributes nothing to
  the score: score = sum_h W_h * relu(qs_h * ks * (q_h . k)).

Both ops require the PA_BSND block_size to be a multiple of 16; the Ascend
QSA deployment uses page_size=192 (unlike the 196 of the NVIDIA trace).

The ops ship in the cann-9.0.0-beta.2 opp tree, so the container needs:
    export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann-9.0.0-beta.2/opp
Without it every call fails with "error code is 561002".
"""

import math

import torch
import torch_npu  # noqa: F401

_PADDED_HEADS_INT8 = 64


def _row_block_table(page_table, rows, decode_query_len):
    if decode_query_len == 1:
        return page_table
    token_to_req = (
        torch.arange(rows, device=page_table.device, dtype=torch.int64)
        // decode_query_len
    )
    return page_table[token_to_req]


def _check_contract(k_cache, page_table, block_topk):
    page_size = k_cache.shape[1]
    if page_size % 16 != 0:
        raise ValueError(
            f"CANN lightning indexer requires page_size % 16 == 0, "
            f"got {page_size} (Ascend QSA deployments use 192)"
        )
    if k_cache.shape[2] != 1 or k_cache.shape[3] != 128:
        raise ValueError(
            f"CANN lightning indexer requires a [pages, ps, 1, 128] cache, "
            f"got {tuple(k_cache.shape)}"
        )
    if not 1 <= block_topk <= 2048:
        raise ValueError(f"sparse_count must be in [1, 2048], got {block_topk}")
    if page_table.ndim != 2:
        raise ValueError("page_table must be two-dimensional")


def _cann_bf16(q, k_cache, page_table, visible_blocks, block_topk, decode_query_len):
    rows = q.shape[0]
    weights = torch.full(
        (rows, q.shape[1]),
        1.0 / math.sqrt(q.shape[2]),
        dtype=torch.float32,
        device=q.device,
    )
    groups, _ = torch.ops.npu.npu_lightning_indexer.default(
        q,
        k_cache,
        weights,
        actual_seq_lengths_query=torch.arange(
            1, rows + 1, dtype=torch.int32, device=q.device
        ),
        actual_seq_lengths_key=visible_blocks,
        block_table=_row_block_table(page_table, rows, decode_query_len),
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=block_topk,
        sparse_mode=0,
        pre_tokens=9223372036854775807,
        next_tokens=9223372036854775807,
        return_value=False,
    )
    return groups.squeeze(1)


def _cann_int8(
    q,
    q_scale,
    k_cache,
    k_scale,
    page_table,
    visible_blocks,
    block_topk,
    decode_query_len,
):
    rows, heads = q.shape[0], q.shape[1]
    if heads > _PADDED_HEADS_INT8:
        raise ValueError(f"CANN quant indexer supports at most 64 heads, got {heads}")
    score_weight = 1.0 / math.sqrt(q.shape[2])
    weights = torch.zeros(
        (rows, _PADDED_HEADS_INT8), dtype=torch.float16, device=q.device
    )
    weights[:, :heads] = score_weight
    if heads < _PADDED_HEADS_INT8:
        q_padded = torch.zeros(
            (rows, _PADDED_HEADS_INT8, q.shape[2]),
            dtype=q.dtype,
            device=q.device,
        )
        q_padded[:, :heads] = q
        scale_padded = torch.ones(
            (rows, _PADDED_HEADS_INT8), dtype=torch.float16, device=q.device
        )
        scale_padded[:, :heads] = q_scale.to(torch.float16)
    else:
        q_padded = q
        scale_padded = q_scale.to(torch.float16)

    groups = torch_npu.npu_quant_lightning_indexer(
        q_padded,
        k_cache,
        weights,
        scale_padded,
        k_scale.to(torch.float16),
        actual_seq_lengths_query=torch.arange(
            1, rows + 1, dtype=torch.int32, device=q.device
        ),
        actual_seq_lengths_key=visible_blocks,
        block_table=_row_block_table(page_table, rows, decode_query_len),
        query_quant_mode=0,
        key_quant_mode=0,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=block_topk,
        sparse_mode=0,
    )
    return groups.squeeze(1)


def cann_qsa_select_paged_decode(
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
    """CANN-op baseline with the (Ascend) qsa_select_paged_decode contract.

    bf16 inputs route to npu_lightning_indexer; int8 inputs (with q_scale
    [rows, heads] and k_scale [blocks, page_size, 1]) route to
    npu_quant_lightning_indexer with zero-weight head padding to 64.
    """
    rows = q.shape[0]
    if rows == 0:
        return
    block_topk = token_topk // compress_ratio
    _check_contract(k_cache, page_table, block_topk)
    if q.dtype == torch.int8:
        if q_scale is None or k_scale is None:
            raise ValueError("int8 inputs require q_scale and k_scale")
        groups = _cann_int8(
            q,
            q_scale,
            k_cache,
            k_scale,
            page_table,
            visible_blocks,
            block_topk,
            decode_query_len,
        )
    else:
        groups = _cann_bf16(
            q,
            k_cache,
            page_table,
            visible_blocks,
            block_topk,
            decode_query_len,
        )
    block_indices.copy_(groups)


def _packed_owners(query_start_loc, rows):
    """Row -> request index for packed prefill (offsets may start above zero)."""
    ends = (query_start_loc[1:] - query_start_loc[0]).to(torch.int64)
    row = torch.arange(rows, device=query_start_loc.device, dtype=torch.int64)
    owners = (row[:, None] >= ends[None, :]).sum(1)
    return owners.clamp_max(ends.numel() - 1)


def cann_qsa_select_paged_prefill(
    q,
    k_cache,
    page_table,
    query_start_loc,
    visible_blocks,
    token_topk,
    compress_ratio,
    max_query_len,
    block_indices,
    max_seq_len,
    q_scale=None,
    k_scale=None,
) -> None:
    """CANN-op baseline with the (Ascend) ``qsa_select_paged_prefill`` contract.

    Every query row is scored against its request's physical pages with the
    row's own visible count, so the fused indexer call is the same shape as the
    decode baseline; only the per-row block table differs (packed requests come
    from ``query_start_loc``).  BF16 routes to ``npu_lightning_indexer``; int8
    (with ``q_scale`` [rows, heads] and ``k_scale`` [pages, page_size, 1])
    routes to ``npu_quant_lightning_indexer`` through ``_cann_int8``.
    """
    del max_query_len, max_seq_len
    rows = q.shape[0]
    if rows == 0:
        return
    block_topk = token_topk // compress_ratio
    _check_contract(k_cache, page_table, block_topk)
    owners = _packed_owners(query_start_loc, rows)
    row_table = page_table.index_select(0, owners).contiguous()
    if q.dtype == torch.int8:
        if q_scale is None or k_scale is None:
            raise ValueError("int8 inputs require q_scale and k_scale")
        groups = _cann_int8(
            q,
            q_scale,
            k_cache,
            k_scale,
            row_table,
            visible_blocks,
            block_topk,
            1,
        )
        block_indices.copy_(groups)
        return
    weights = torch.full(
        (rows, q.shape[1]),
        1.0 / math.sqrt(q.shape[2]),
        dtype=torch.float32,
        device=q.device,
    )
    groups, _ = torch.ops.npu.npu_lightning_indexer.default(
        q,
        k_cache,
        weights,
        actual_seq_lengths_query=torch.arange(
            1, rows + 1, dtype=torch.int32, device=q.device
        ),
        actual_seq_lengths_key=visible_blocks,
        block_table=row_table,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=block_topk,
        sparse_mode=0,
        pre_tokens=9223372036854775807,
        next_tokens=9223372036854775807,
        return_value=False,
    )
    block_indices.copy_(groups.squeeze(1))


__all__ = ["cann_qsa_select_paged_decode", "cann_qsa_select_paged_prefill"]
