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

"""One-shot correctness + performance report for qsa_select_paged_decode.

Runs the three checks that together answer "did the change help, and is it
still correct?", then prints a self-contained report that can be pasted back
as-is.  Written in Python rather than shell so it survives a CRLF checkout.

Usage (repo root, inside the Ascend container):

    python tools/dbg_ascend_qsa_decode_check.py
    python tools/dbg_ascend_qsa_decode_check.py --profile
    python tools/dbg_ascend_qsa_decode_check.py --skip-tests --tail 30

Checks:
  1. tests/ --quick           both top-k backends (tle + persistent) on NPU
  2. benchmark --mode=kernel  device kernel time (the acceptance metric)
  3. benchmark --mode=operator end-to-end, i.e. including host overhead
  4. --profile                score vs top-k split, via the profile helper
"""

import argparse
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(cmd, tail, keep_everything):
    """Run `cmd`, print its last `tail` lines, return the exit code."""
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", "src")
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    lines = proc.stdout.rstrip().splitlines()
    shown = lines if keep_everything else lines[-tail:]
    for line in shown:
        print(line)
    status = "OK" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
    print(f"[exit {proc.returncode} - {status}]")
    return proc.returncode


def _section(title):
    print(f"\n===== {title} =====", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="also run the score/top-k split helper",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="performance only, no correctness run",
    )
    parser.add_argument(
        "--tail",
        type=int,
        default=22,
        help="lines kept from each command's output (default 22)",
    )
    args = parser.parse_args()

    section("env")
    _run(
        [sys.executable, "-c", "import torch; print('torch', torch.__version__)"],
        3,
        True,
    )
    _run([sys.executable, "-c", "import torch_npu; print('torch_npu ok')"], 3, True)
    print(f"cwd={REPO_ROOT}")

    failures = []
    if not args.skip_tests:
        section("1/3 correctness: tests --quick (tle + persistent top-k)")
        rc = _run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "tests/test_qsa_select_paged_decode.py",
                "--quick",
            ],
            args.tail,
            False,
        )
        if rc != 0:
            failures.append("tests")

    bench = "benchmark/test_qsa_select_paged_decode.py"

    section("2/3 perf: benchmark --mode=kernel (device time)")
    if _run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            bench,
            "--level",
            "core",
            "--mode=kernel",
            "--iter",
            "1",
            "--warmup",
            "1",
        ],
        args.tail + 6,
        False,
    ):
        failures.append("benchmark-kernel")

    section("3/3 perf: benchmark --mode=operator (incl. host overhead)")
    if _run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            bench,
            "--level",
            "core",
            "--mode=operator",
            "--iter",
            "1",
            "--warmup",
            "1",
        ],
        args.tail + 6,
        False,
    ):
        failures.append("benchmark-operator")

    if args.profile:
        section("4/4 profile: score vs top-k split")
        _run(
            [
                sys.executable,
                "tools/dbg_ascend_qsa_decode_profile.py",
                "--rows",
                "1",
                "64",
                "128",
                "512",
                "--blocks",
                "2712",
                "--no-cann",
            ],
            args.tail,
            False,
        )

    section("done")
    if failures:
        print("FAILED sections: " + ", ".join(failures))
        return 1
    print("all sections passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
