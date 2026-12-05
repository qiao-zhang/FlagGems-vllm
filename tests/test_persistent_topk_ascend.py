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

"""Exactness of the Ascend persistent_topk routes, including the k>1024 half route.

``tests/test_persistent_topk.py`` is gated on ``tl.histogram`` having a mask
parameter (a generic-route requirement) and is skipped on the Ascend builders,
which is how the k>1024 half route could return wrong rows for 5..8 segments
without a test failure.  This file exercises the vendor entry directly and
compares the selected *index set* per row against ``torch.topk``.
"""

import pytest
import torch

import flaggems_vllm

persistent_topk = flaggems_vllm.persistent_topk
device = flaggems_vllm.device
vendor_name = flaggems_vllm.vendor_name

pytestmark = pytest.mark.skipif(
    vendor_name != "ascend"
    or not hasattr(torch, "npu")
    or not torch.npu.is_available(),
    reason="Ascend persistent_topk routes only",
)

# (rows, columns, k):
#   k=2048 / cols=16896  -> 5 segments, k>1024 half route
#   k=2048 / cols=32768  -> 8 segments, k>1024 half route
#   k=512  / 8..128 rows -> full-segment route (wide grid only from 128 rows)
CASES = [
    (32, 16896, 2048),
    (32, 32768, 2048),
    (8, 16896, 512),
    (128, 16896, 512),
    (32, 32768, 512),
]


@pytest.mark.persistent_topk
@pytest.mark.parametrize("rows,cols,k", CASES)
@torch.inference_mode()
def test_persistent_topk_ascend_exact(rows, cols, k):
    torch.manual_seed(20261205)
    logits = torch.randn(rows, cols, device=device, dtype=torch.float32)
    lengths = torch.randint(
        cols // 2, cols + 1, (rows,), device=device, dtype=torch.int32
    )
    out = torch.full((rows, k), -1, device=device, dtype=torch.int32)
    ws = torch.empty(max(1 << 20, rows * 20480), dtype=torch.uint8, device=device)

    persistent_topk(logits, lengths, out, ws, k=k, max_seq_len=cols)
    torch.npu.synchronize()

    for r in range(rows):
        n = int(lengths[r].item())
        want = torch.topk(logits[r, :n], k).indices.sort().values
        got = out[r].sort().values
        assert torch.equal(got, want), (
            f"rows={rows} cols={cols} k={k}: row {r} selection differs from "
            f"torch.topk"
        )
