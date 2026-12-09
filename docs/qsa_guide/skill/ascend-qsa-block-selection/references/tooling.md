# Tooling notes (triton-ascend on 910B, CANN 9.2.1)

## The bytecode-v4 runner (required for `sync_block`)

`sort_1d_pack` + `sync_block_*` + `tl.dot` make the compiler emit v6 bytecode that
the installed bishengir cannot parse. The workaround monkeypatches
`linalg_to_bc_by_triton_mlir_opt` to pass `--emit-bytecode-version=4`, for the
current process only:

```python
if os.environ.get("PATCH_V4") == "1":
    def _linalg_to_bc_v4(linalg, metadata, opt):
        ... subprocess.run([triton_mlir_opt, tt, "--emit-bytecode",
                            "--emit-bytecode-version=4", "-o", bc], check=True)
        return open(bc, "rb").read()
    _compiler.linalg_to_bc_by_triton_mlir_opt = _linalg_to_bc_v4
```

Run everything (tests, benches) through it:

```bash
PATCH_V4=1 ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=src \
  python docs/qsa_guide/assets/run_with_bytecode_patch.py <script.py> ...
```

In production code, scope the swap to the one kernel's compilation (save/restore
the function) and fall back to the auto-sync form if it fails.

## Error signatures and what they mean

| message | meaning | action |
| --- | --- | --- |
| `LLVM ERROR: Unknown PIPE!` | dot + TLE op in one kernel | split kernels |
| `Incorrect schedule: Stop profiler while state RECORD` | profiler stop/start mismatch | ignore in benches; parse still works |
| `vector core exception`, `EE9999`, `rtDeviceSynchronizeWithTimeout` | illegal vector op / OOB / bad grid | isolate the case; check grid and UB |
| `ERR00100 PTA call acl api failed` | device-side failure surfaced at sync | same as above |
| `persistent_topk asserts k in (512,1024,2048)` | contract violation | gate block_topk |

## Host-side caching you should keep

- `TRITON_CACHE_DIR` per experiment: avoids mixing kernels built from different
  trees (a source change invalidates the hash and triggers recompiles).
- `_get_logits`: cache keyed on `(pow2 row bucket, width, slack, device)` + byte
  budget; row counts change every step, exact keys thrash.
- `_get_topk_workspace`: `max(1 MiB, rows × 20480 B)`, offset bug in the shared
  radix route means "one batch per call".
- `_get_row_starts`: all-zero int32 buffer; `torch.zeros` is a launch (~137 us).
- scratch pools are bucketed by 64 rows and bounded; exact-row keys were a leak.
- grouped caches: `ws`, `props`, `got`, keyed by (rows, geometry).

## Profiling / timing

- `do_bench_npu(fn, warmup=5, active=30)` from
  `triton.backends.ascend.testing`; kernel mode sums kernel durations, operator
  mode includes dispatch. State which one you quote.
- When `mspti` is missing, profiling falls back to `torch_npu.profiler`: correct
  but slow (seconds per shape). Do not interleave with timing loops.
- For kernel breakdown, parse `op_summary_*.csv`: `aicore_time`/`aiv_time` are
  per-core averages; `*_ratio` uses that window and pipes overlap.
- The CANN AscendC baseline compiles per shape on first call; budget minutes per
  new (shape, dtype) and do not compare timings across processes.

## Environment switches used for diagnosis

| switch | effect |
| --- | --- |
| `PATCH_V4=1` | v4 bytecode (needed by grouped manual sync) |
| `FLAGGEMS_ASCEND_QSA_GROUPED_SYNC=0` | disable hand-written sync (auto-sync grouped) |
| `FLAGGEMS_ASCEND_QSA_TOPK=persistent` | force the persistent top-k fallback |
| `VLLM_QSA_NO_GROUP=1` | force prefill's per-row kernel |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | chunk budget (default 512) |
| `FLAGGEMS_QSA_SCRATCH_MB` | scratch cache budget (default 512 MiB, 0 disables) |
| `FLAGGEMS_QSA_GROUPED_WS` | `fp32` (default) or `bf16` (approximate, half memory) |
| `TRITON_ALL_BLOCKS_PARALLEL` | **not ours, but it decides our speed** (below) |

Use pairs of these to prove which route a benchmark actually took.

### `TRITON_ALL_BLOCKS_PARALLEL` is a process-global trap

`flag_gems` exports `TRITON_ALL_BLOCKS_PARALLEL=1` at import; the Ascend backend
then schedules every block in parallel and drops multi-stage pipelining, which
costs the QSA page/group loops ~13%. Whether it is still set when *your* kernel
compiles depends on import order: `deep_gemm_fp8_o_proj` clears it with a
module-level `os.environ.pop(...)`, so any tree that imports its Ascend ops
before `flag_gems` finishes importing silently keeps `=1`.

Always print it right before benchmarking on a new base:

```python
import flaggems_vllm, os
print(os.environ.get("TRITON_ALL_BLOCKS_PARALLEL"))   # None/"0" = pipelined
```

Upstream fixed the leak in `f383bce35c` (PR #6770); the first release with it
is **`v5.5.0.dev1`** (`v5.5.0rc1`/master too — `v5.0.2` and `v5.4.0` still
leak). Check the installed version before blaming an operator.

If you are stuck on an older FlagGems, scope a `pop`/restore around your own
compile+launch window (`docs/qsa_guide/09.10`). Never rely on someone else's
module-level pop, and never pop once at import time.

`enable_auto_blockify=False` (per kernel) is **not** a replacement: the TTIR
pass `add_auto_blockify` reads the env var itself, so the kernel stays
blockified while the launcher does not, which faults with
`vector core exception`. The option only helps by entering `options.hash()`
(the cache key); the pop is what actually changes the code.

## Test harness conventions in FlagGems-vllm

- `tests/test_qsa_select_paged_{decode,prefill}.py`: accuracy vs torch reference,
  capture/set checks, route-geometry tests, workspace tests.
- `tests/qsa_select_paged_prefill_utils.py`: pinned-vLLM in-process reference
  (skips when vLLM is not installed; the isolated adapter was removed because
  its worker script was never committed).
- `benchmark/test_qsa_select_paged_{decode,prefill}.py` with
  `benchmark/qsa_cann_ascend_baseline.py`: same-process A/B vs CANN.
- Profiling dumps (`export_only_prof_dir/`, `extra-info/`) are artifacts; keep
  them out of commits.

## Things that look like tools but are not

- `run_with_bytecode_patch.py` is a *diagnostic runner*, not a compiler fix; the
  real fix belongs upstream (bishengir v6 parsing).
- `tle.dsa.ascend.raw("sort_1d_pack"/"unpack_sort")` are raw TLE intrinsics: no
  type checking, and shape/stride errors surface as device exceptions.
