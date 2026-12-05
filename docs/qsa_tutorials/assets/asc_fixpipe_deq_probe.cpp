// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/*
 * Compile-only probe: emit a VDEQF16 fixpipe (int32 L0C -> half with a
 * per-channel dequant scale + relu) from a ccec custom op.
 *
 * Why: the hardware and AscendC support it, but the compiler Triton uses
 * (bishengir/HIVM) has no such pre_quant mode, so the only route is a
 * @dialect(name="cann", file=...) custom op compiled by ccec.
 *
 * Build (910B / CANN 9.2.1):
 *   ccec -O2 -x cce --cce-auto-sync=off --cce-aicore-only \
 *       --cce-generic-addrspace=off -mllvm -disable-llvm-optzns \
 *       --cce-aicore-arch=dav-c220-cube -std=c++17 \
 *       -I <AscendNPU-IR>/bishengir/lib/Template/include \
 *       asc_fixpipe_deq_probe.cpp -emit-llvm -c -o /tmp/probe.bc
 *
 * Result on this image: compiles (one harmless __aicore__ redefinition
 * warning).  The Template library also exposes ready-made MLIR wrappers
 * (_mlir_ciface_mma_tile_* and _mlir_ciface_fixpipe_*), so the production
 * custom op can call those instead of staging L1/L0 by hand.
 */

// Compile-only probe: can a ccec custom op emit a VDEQF16 fixpipe?
#include "Fixpipe/FixpipeUtils.h"

extern "C" __aicore__ void _mlir_ciface_probe_fixpipe_deq(
    memref_t<__cc__ int32_t, 2> *src, memref_t<__gm__ half, 2> *dst,
    memref_t<__cbuf__ float, 1> *scale) {
  __cbuf__ float *fp = scale->aligned + scale->offset;
  uint64_t deq_addr = ((uint64_t)fp >> 7) << 8;
  set_fpc(deq_addr);
  pipe_barrier(PIPE_FIX);
  copy_matrix_cc_to_gm_intrin_args<int32_t, half> args{
      dst->aligned + dst->offset,
      src->aligned + src->offset,
      0,
      (uint16_t)dst->sizes[1],
      (uint16_t)dst->sizes[0],
      (uint32_t)dst->strides[0],
      (uint16_t)src->sizes[1],
      0,
      QuantMode_t::VDEQF16,
      1,
      false,
      true};
  copy_matrix_cc_to_gm_intrin<int32_t, half>(args);
}
