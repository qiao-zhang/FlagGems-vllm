#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run a script with ``triton-mlir-opt --emit-bytecode-version=4``.

This is a diagnostic helper for the CANN 9.2.1 bytecode-parser mismatch
documented in chapter 09 of the QSA guide.  It monkeypatches
``triton.backends.ascend.compiler.linalg_to_bc_by_triton_mlir_opt`` in the
current process only; it does not modify the installed FlagTree.

Usage:
    PATCH_V4=1 python docs/qsa_guide/assets/run_with_bytecode_patch.py \
        docs/qsa_guide/assets/tle_dot_sort_coexist_repro.py
"""

import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

import triton.backends.ascend.compiler as _compiler

if os.environ.get("PATCH_V4") == "1":

    def _linalg_to_bc_v4(linalg, metadata, opt):
        with tempfile.TemporaryDirectory() as tmpdir:
            ttadapter_path = os.path.join(tmpdir, "kernel.ttadapter.mlir")
            bc_path = os.path.join(tmpdir, "kernel.mlirbc")
            Path(ttadapter_path).write_text(linalg)
            triton_mlir_opt_path = _compiler._get_triton_mlir_opt_path()
            subprocess.run(
                [
                    triton_mlir_opt_path,
                    ttadapter_path,
                    "--emit-bytecode",
                    "--emit-bytecode-version=4",
                    "-o",
                    bc_path,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            with open(bc_path, "rb") as f:
                return f.read()

    _compiler.linalg_to_bc_by_triton_mlir_opt = _linalg_to_bc_v4
    print("[runner] patched bytecode version=4")

script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
