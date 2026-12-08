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

"""Gate M0 for the QSA decode page-major plan (see
docs/qsa_select_paged_decode_optimization_log.md §14.5 / §15).

Two questions, both answered here:

1. ``--mode stats`` — how many ``(row, logical-page)`` references point at the
   same physical page?  Grouping work by physical page (one K tile load shared
   by every row that references it) pays only when this is >= ~4.
   Benchmark shapes are synthesised exactly like
   ``benchmark/test_qsa_select_paged_decode.py``; a real deployment trace can be
   passed with ``--page-table X.npy --visible Y.npy``.

2. ``--mode bench-index`` — can the inverted index (page -> refs) be built in
   <= 100 us?  Two variants are timed and both are checked against a CPU
   reference:
     * atomic    : zero -> count(atomic_add) -> prefix -> scatter(atomic_add)
     * chunked   : ids -> per-chunk tl.histogram -> meta prefix -> chunk sort +
                   keyed run-length scan (the FlagGems-vllm #963 recipe, with
                   a chunk size large enough to amortise the 2712-bin histogram)
     * fast      : 2D ref enumeration + parallel meta + the same sort/scan
                   scatter (default; ~461us vs 536us for chunked, see the log
                   §18.1 for the per-stage breakdown)

Usage:
    python tools/dbg_qsa_page_reuse.py --mode stats
    python tools/dbg_qsa_page_reuse.py --mode stats \
        --page-table pt.npy --visible vis.npy
    ASCEND_RT_VISIBLE_DEVICES=3 python tools/dbg_qsa_page_reuse.py \
        --mode bench-index --rows 512 --num-pages 2712 --page-size 192
"""

import argparse

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

# benchmark trace constants (keep in sync with the benchmark file)
HEAD_DIM = 128
TOKEN_TOPK = 2048
COMPRESS_RATIO = 4
PAGE_SIZE = 192
MAX_PAGES = 88
MIN_VISIBLE = 8192
POOLS = (2712, 512)
ROW_SWEEP = (1, 8, 32, 53, 56, 64, 128, 256, 320, 512)
SMALL_POOL_ROWS = (32, 128, 256, 512)


# --------------------------------------------------------------------------- #
# index build kernels
# --------------------------------------------------------------------------- #
@triton.jit
def _count_kernel(page_table_ptr, visible_ptr, counts_ptr, total,
                  MAX_PAGES_: tl.constexpr, PAGE_SIZE_: tl.constexpr,
                  stride_table_req, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    inb = idx < total
    r = idx // MAX_PAGES_
    lp = idx % MAX_PAGES_
    vis = tl.load(visible_ptr + r, mask=inb, other=0)
    valid = inb & (lp < tl.cdiv(vis, PAGE_SIZE_))
    pp = tl.load(page_table_ptr + r * stride_table_req + lp, mask=valid, other=0)
    # masked atomic_add(value=1) is broken on this build: add the mask instead
    tl.atomic_add(counts_ptr + pp, valid.to(tl.int32))


@triton.jit
def _zero_kernel(ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(ptr + offs, 0, mask=offs < n)


@triton.jit
def _prefix_kernel(counts_ptr, start_ptr, cursor_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = offs < n
    c = tl.load(counts_ptr + offs, mask=m, other=0)
    s = tl.cumsum(c, axis=0) - c
    tl.store(start_ptr + offs, s, mask=m)
    tl.store(cursor_ptr + offs, s, mask=m)


@triton.jit
def _scatter_kernel(page_table_ptr, visible_ptr, refs_ptr, cursor_ptr, total,
                    MAX_PAGES_: tl.constexpr, PAGE_SIZE_: tl.constexpr,
                    stride_table_req, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    inb = idx < total
    r = idx // MAX_PAGES_
    lp = idx % MAX_PAGES_
    vis = tl.load(visible_ptr + r, mask=inb, other=0)
    valid = inb & (lp < tl.cdiv(vis, PAGE_SIZE_))
    pp = tl.load(page_table_ptr + r * stride_table_req + lp, mask=valid, other=0)
    pos = tl.atomic_add(cursor_ptr + pp, valid.to(tl.int32))
    tl.store(refs_ptr + pos, idx.to(tl.int32), mask=valid)


@triton.jit
def _ref_ids_kernel(page_table_ptr, visible_ptr, ids_ptr, total,
                    MAX_PAGES_: tl.constexpr, PAGE_SIZE_: tl.constexpr,
                    stride_table_req, DROP: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    inb = idx < total
    r = idx // MAX_PAGES_
    lp = idx % MAX_PAGES_
    vis = tl.load(visible_ptr + r, mask=inb, other=0)
    valid = inb & (lp < tl.cdiv(vis, PAGE_SIZE_))
    pp = tl.load(page_table_ptr + r * stride_table_req + lp, mask=valid, other=0)
    tl.store(ids_ptr + idx, tl.where(valid, pp, DROP))


@triton.jit
def _chunk_count_kernel(ids_ptr, chunk_counts_ptr, total, n_bins,
                        NBINS_PAD: tl.constexpr, BLOCK_C: tl.constexpr):
    c = tl.program_id(0)
    offs = c * BLOCK_C + tl.arange(0, BLOCK_C)
    e = tl.arange(0, NBINS_PAD)
    ids = tl.load(ids_ptr + offs, mask=offs < total, other=n_bins - 1).to(tl.int32)
    # tl.histogram has no mask on this build: invalid ids go to the drop bin and
    # bin 0 is corrected by the number of lanes that were out of range.
    hist = tl.histogram(ids, NBINS_PAD)
    hist = tl.where(e == 0, hist - BLOCK_C + tl.sum((offs < total).to(tl.int32)), hist)
    tl.store(chunk_counts_ptr + c * n_bins + e, hist, mask=e < n_bins)


@triton.jit
def _chunk_meta_kernel(chunk_counts_ptr, counts_ptr, row_start_ptr, chunk_offs_ptr,
                       n_bins, num_chunks, BLOCK_E: tl.constexpr):
    offs_e = tl.arange(0, BLOCK_E)
    emask = offs_e < n_bins
    counts = tl.zeros((BLOCK_E,), dtype=tl.int32)
    for c in range(0, num_chunks):
        counts += tl.load(chunk_counts_ptr + c * n_bins + offs_e, mask=emask, other=0)
    tl.store(counts_ptr + offs_e, counts, mask=emask)
    row_start = tl.cumsum(counts, axis=0) - counts
    tl.store(row_start_ptr + offs_e, row_start, mask=emask)
    running = tl.zeros((BLOCK_E,), dtype=tl.int32)
    for c in range(0, num_chunks):
        tl.store(chunk_offs_ptr + c * n_bins + offs_e, row_start + running, mask=emask)
        running += tl.load(chunk_counts_ptr + c * n_bins + offs_e, mask=emask, other=0)


@triton.jit
def _keyed_add(x, y):
    key_mask: tl.constexpr = 0x7FFFF000
    kx = x & key_mask
    ky = y & key_mask
    return tl.where(kx == ky, x + y - kx, y)


@triton.jit
def _chunk_scatter_kernel(ids_ptr, refs_ptr, chunk_offs_ptr, total, n_bins,
                          BLOCK_C: tl.constexpr):
    c = tl.program_id(0)
    offs = c * BLOCK_C + tl.arange(0, BLOCK_C)
    valid = offs < total
    ids = tl.load(ids_ptr + offs, mask=valid, other=n_bins - 1).to(tl.int32)
    kv = ids.to(tl.float32) * 4096.0 + tl.arange(0, BLOCK_C).to(tl.float32)
    kv = tl.where(valid, kv, 1e30)
    kv = al.sort(kv, dim=0)
    kv_i = tl.where(valid, kv, 0.0).to(tl.int32)
    s_page = kv_i >> 12
    s_local = kv_i & 4095
    x = (kv_i & 0x7FFFF000) | 1
    run = tl.associative_scan(x, 0, _keyed_add)
    local_rank = (run - 1) & 4095
    base = tl.load(chunk_offs_ptr + c * n_bins + s_page, mask=valid, other=0)
    keep = valid & (s_page < n_bins - 1)
    ref = (c * BLOCK_C + s_local).to(tl.int32)
    tl.store(refs_ptr + base + local_rank, ref, mask=keep)


def _alloc(dev, n, dtype=torch.int32):
    return torch.empty((n,), dtype=dtype, device=dev)


def build_index_atomic(page_table, visible, num_pages, page_size, block=1024):
    rows, max_pages = page_table.shape
    total = rows * max_pages
    dev = page_table.device
    counts = _alloc(dev, num_pages)
    start = _alloc(dev, num_pages)
    cursor = _alloc(dev, num_pages)
    refs = _alloc(dev, total)
    nblk = triton.cdiv(total, block)

    def run():
        _zero_kernel[(triton.cdiv(num_pages, 1024),)](counts, num_pages, 1024)
        _count_kernel[(nblk,)](page_table, visible, counts, total, max_pages, page_size,
                               page_table.stride(0), block)
        _prefix_kernel[(1,)](counts, start, cursor, num_pages,
                             triton.next_power_of_2(num_pages))
        _scatter_kernel[(nblk,)](page_table, visible, refs, cursor, total, max_pages,
                                 page_size, page_table.stride(0), block)

    run()
    return run, refs, start, counts


def build_index_chunked(page_table, visible, num_pages, page_size, block_c=2048):
    rows, max_pages = page_table.shape
    total = rows * max_pages
    n_bins = num_pages + 1
    n_pad = triton.next_power_of_2(n_bins)
    num_chunks = triton.cdiv(total, block_c)
    dev = page_table.device
    ids = _alloc(dev, total)
    chunk_counts = _alloc(dev, num_chunks * n_bins)
    chunk_offs = _alloc(dev, num_chunks * n_bins)
    counts = _alloc(dev, n_bins)
    start = _alloc(dev, n_bins)
    refs = _alloc(dev, total)

    def run():
        _ref_ids_kernel[(triton.cdiv(total, 1024),)](
            page_table, visible, ids, total, max_pages, page_size,
            page_table.stride(0), n_bins - 1, 1024)
        _chunk_count_kernel[(num_chunks,)](
            ids, chunk_counts, total, n_bins, n_pad, block_c)
        _chunk_meta_kernel[(1,)](chunk_counts, counts, start, chunk_offs, n_bins,
                                 num_chunks, triton.next_power_of_2(n_bins))
        _chunk_scatter_kernel[(num_chunks,)](
            ids, refs, chunk_offs, total, n_bins, block_c)

    run()
    return run, refs, start, counts


# --------------------------------------------------------------------------- #
# fast variant: 2D ref enumeration + parallel meta + compare-matrix rank
# --------------------------------------------------------------------------- #
@triton.jit
def _ref_ids2_kernel(page_table_ptr, visible_ptr, ids_ptr, num_rows,
                     MAX_PAGES_: tl.constexpr, PAGE_SIZE_: tl.constexpr,
                     stride_table_req, DROP: tl.constexpr, ROWS_PER: tl.constexpr,
                     BLOCK_P: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * ROWS_PER + tl.arange(0, ROWS_PER)
    lp = tl.arange(0, BLOCK_P)
    m = (rows[:, None] < num_rows) & (lp[None, :] < MAX_PAGES_)
    vis = tl.load(visible_ptr + rows, mask=rows < num_rows, other=0)
    npg = tl.cdiv(vis, PAGE_SIZE_)
    pp = tl.load(page_table_ptr + rows[:, None] * stride_table_req + lp[None, :],
                 mask=m, other=0)
    keep = lp[None, :] < npg[:, None]
    tl.store(ids_ptr + rows[:, None] * MAX_PAGES_ + lp[None, :],
             tl.where(keep, pp, DROP), mask=m)


@triton.jit
def _meta_totals_kernel(chunk_counts_ptr, counts_ptr, block_tot_ptr, n_bins,
                        num_chunks, BLOCK_E: tl.constexpr):
    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    em = e < n_bins
    tot = tl.zeros((BLOCK_E,), dtype=tl.int32)
    for c in range(0, num_chunks):
        tot += tl.load(chunk_counts_ptr + c * n_bins + e, mask=em, other=0)
    tl.store(counts_ptr + e, tot, mask=em)
    tl.store(block_tot_ptr + pid, tl.sum(tot, axis=0))


@triton.jit
def _meta_block_prefix_kernel(block_tot_ptr, block_off_ptr, n_blk,
                              BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = offs < n_blk
    t = tl.load(block_tot_ptr + offs, mask=m, other=0)
    tl.store(block_off_ptr + offs, tl.cumsum(t, axis=0) - t, mask=m)


@triton.jit
def _meta_offsets_kernel(chunk_counts_ptr, start_ptr, chunk_offs_ptr, block_off_ptr,
                         n_bins, num_chunks, BLOCK_E: tl.constexpr):
    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    em = e < n_bins
    tot = tl.zeros((BLOCK_E,), dtype=tl.int32)
    for c in range(0, num_chunks):
        tot += tl.load(chunk_counts_ptr + c * n_bins + e, mask=em, other=0)
    base = tl.load(block_off_ptr + pid) + tl.cumsum(tot, axis=0) - tot
    tl.store(start_ptr + e, base, mask=em)
    running = tl.zeros((BLOCK_E,), dtype=tl.int32)
    for c in range(0, num_chunks):
        tl.store(chunk_offs_ptr + c * n_bins + e, base + running, mask=em)
        running += tl.load(chunk_counts_ptr + c * n_bins + e, mask=em, other=0)


def build_index_fast(page_table, visible, num_pages, page_size, block_c=512,
                     rank_block=64, rows_per=8):
    rows, max_pages = page_table.shape
    total = rows * max_pages
    n_bins = num_pages + 1
    n_pad = triton.next_power_of_2(n_bins)
    num_chunks = triton.cdiv(total, block_c)
    n_blk = triton.cdiv(n_bins, 256)
    dev = page_table.device
    ids = _alloc(dev, total)
    chunk_counts = _alloc(dev, num_chunks * n_bins)
    chunk_offs = _alloc(dev, num_chunks * n_bins)
    counts = _alloc(dev, n_bins)
    start = _alloc(dev, n_bins)
    block_tot = _alloc(dev, n_blk)
    block_off = _alloc(dev, n_blk)
    refs = _alloc(dev, total)

    def run():
        _ref_ids2_kernel[(triton.cdiv(rows, rows_per),)](
            page_table, visible, ids, rows, max_pages, page_size,
            page_table.stride(0), n_bins - 1, rows_per,
            triton.next_power_of_2(max_pages))
        _chunk_count_kernel[(num_chunks,)](ids, chunk_counts, total, n_bins, n_pad,
                                           block_c)
        _meta_totals_kernel[(n_blk,)](chunk_counts, counts, block_tot, n_bins,
                                      num_chunks, 256)
        _meta_block_prefix_kernel[(1,)](block_tot, block_off, n_blk,
                                        triton.next_power_of_2(n_blk))
        _meta_offsets_kernel[(n_blk,)](chunk_counts, start, chunk_offs, block_off,
                                       n_bins, num_chunks, 256)
        # sort + keyed run-length scan (cheaper than the compare-matrix rank
        # on this stack: ~5.7ns/el vs ~9ns/el)
        _chunk_scatter_kernel[(num_chunks,)](ids, refs, chunk_offs, total, n_bins,
                                             block_c)

    run()
    return run, refs, start, counts


# --------------------------------------------------------------------------- #
# checks / timing
# --------------------------------------------------------------------------- #
def check_index(refs, start, counts, page_table, visible, num_pages, page_size, tag):
    """Every (row, lpage) must appear exactly once, under its own page."""
    pt = page_table.cpu()
    vis = visible.cpu()
    expect = {}
    for r in range(pt.shape[0]):
        npg = (int(vis[r]) + page_size - 1) // page_size
        for lp in range(npg):
            expect.setdefault(int(pt[r, lp]), set()).add(r * pt.shape[1] + lp)
    st = start.cpu()
    cn = counts.cpu()
    rf = refs.cpu()
    bad = 0
    for p, want in expect.items():
        got = set(rf[int(st[p]):int(st[p]) + int(cn[p])].tolist())
        if got != want:
            bad += 1
    extra = int(cn[:num_pages].sum().item()) - sum(len(v) for v in expect.values())
    print(f"  [{tag}] pages={len(expect)} bad={bad} count_delta={extra}")
    return bad == 0


def bench_device(run, iters=20, warmup=5):
    for _ in range(warmup):
        run()
    torch.npu.synchronize()
    t0, t1 = torch.npu.Event(True), torch.npu.Event(True)
    t0.record()
    for _ in range(iters):
        run()
    t1.record()
    torch.npu.synchronize()
    return t0.elapsed_time(t1) / iters


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
def synth_inputs(rows, num_pages, page_size, max_pages, seed=0, device="npu"):
    """Same page_table / visible construction as the benchmark input fn."""
    g = torch.Generator(device=device).manual_seed(seed)
    columns = max_pages * page_size
    flat = torch.randperm(num_pages, generator=g, device=device)
    entry = torch.arange(rows * max_pages, device=device)
    page_table = flat[entry % num_pages].view(rows, max_pages).to(torch.int32)
    visible = torch.randint(MIN_VISIBLE, columns + 1, (rows,), generator=g,
                            device=device, dtype=torch.int32)
    return page_table, visible


def reuse_stats(page_table, visible, page_size):
    pt = page_table.cpu()
    vis = visible.cpu()
    refs_per_page = {}
    for r in range(pt.shape[0]):
        npg = (int(vis[r]) + page_size - 1) // page_size
        for lp in range(npg):
            p = int(pt[r, lp])
            refs_per_page[p] = refs_per_page.get(p, 0) + 1
    total = sum(refs_per_page.values())
    uniq = len(refs_per_page)
    buckets = {"1": 0, "2-3": 0, "4-7": 0, "8+": 0}
    covered = 0
    for n in refs_per_page.values():
        if n == 1:
            buckets["1"] += 1
        elif n <= 3:
            buckets["2-3"] += 1
        elif n <= 7:
            buckets["4-7"] += 1
        else:
            buckets["8+"] += 1
        if n >= 4:
            covered += n
    return {
        "rows": int(pt.shape[0]),
        "refs": total,
        "pages": uniq,
        "refs_per_page": total / max(uniq, 1),
        "coverage4": covered / max(total, 1),
        "buckets": buckets,
        "max_refs": max(refs_per_page.values()) if refs_per_page else 0,
    }


def print_stats(tag, st):
    b = st["buckets"]
    print(f"{tag:22s} rows={st['rows']:4d} refs={st['refs']:6d} pages={st['pages']:5d} "
          f"refs/page={st['refs_per_page']:5.1f} max={st['max_refs']:3d} "
          f"cover(>=4)={st['coverage4'] * 100:5.1f}%  "
          f"pages by refs: 1={b['1']} 2-3={b['2-3']} 4-7={b['4-7']} 8+={b['8+']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("stats", "bench-index"), default="stats")
    ap.add_argument("--page-table", help=".npy int32 [requests, max_pages]")
    ap.add_argument("--visible", help=".npy int32 [rows]")
    ap.add_argument("--page-size", type=int, default=PAGE_SIZE)
    ap.add_argument("--num-pages", type=int, default=2712)
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--block-c", type=int, default=2048)
    ap.add_argument("--variant", choices=("chunked", "fast"), default="fast")
    ap.add_argument(
        "--atomic-bench",
        action="store_true",
        help="also time the atomic variant; on this build back-to-back launches "
        "of the atomic kernels fault (aivec/fixp 0x30020bb), so it is only "
        "checked for correctness by default",
    )
    args = ap.parse_args()

    if args.mode == "stats":
        if args.page_table:
            page_table = torch.from_numpy(__import__("numpy").load(args.page_table))
            visible = torch.from_numpy(__import__("numpy").load(args.visible))
            page_table = page_table.to(torch.int32)
            visible = visible.to(torch.int32)
            print(f"real trace: {tuple(page_table.shape)}")
            st = reuse_stats(page_table, visible, args.page_size)
            print_stats("trace", st)
        else:
            for pool in POOLS:
                row_list = ROW_SWEEP if pool == POOLS[0] else SMALL_POOL_ROWS
                for rows in row_list:
                    pt, vis = synth_inputs(rows, pool, args.page_size, MAX_PAGES,
                                           seed=rows + pool, device="cpu")
                    st = reuse_stats(pt, vis, args.page_size)
                    print_stats(f"bench pool={pool}", st)
        return

    # ---- bench-index
    dev = "npu"
    page_table, visible = synth_inputs(args.rows, args.num_pages, args.page_size,
                                       MAX_PAGES, seed=7, device=dev)
    run_a, refs_a, start_a, counts_a = build_index_atomic(
        page_table, visible, args.num_pages, args.page_size)
    ok_a = check_index(refs_a, start_a, counts_a, page_table, visible,
                       args.num_pages, args.page_size, "atomic")
    t_a = bench_device(run_a) * 1000 if args.atomic_bench else None
    print(f"index build rows={args.rows} pages={args.num_pages} "
          f"page_size={args.page_size}")
    if t_a is None:
        print(f"  atomic         : (correct={ok_a}; bench skipped, see --atomic-bench)")
    else:
        print(f"  atomic         : {t_a:7.1f} us  (ok={ok_a})")
    if args.variant == "chunked":
        run_c, refs_c, start_c, counts_c = build_index_chunked(
            page_table, visible, args.num_pages, args.page_size, args.block_c)
        tag = f"chunked{args.block_c}"
        ok_c = check_index(refs_c, start_c, counts_c, page_table, visible,
                           args.num_pages, args.page_size, tag)
        t_c = bench_device(run_c) * 1000
        print(f"  {tag:14s} : {t_c:7.1f} us  (ok={ok_c})")
        print(f"  gate: <= 100 us? {t_c <= 100}")
    else:
        run_f, refs_f, start_f, counts_f = build_index_fast(
            page_table, visible, args.num_pages, args.page_size, 512, 64, 8)
        ok_f = check_index(refs_f, start_f, counts_f, page_table, visible,
                           args.num_pages, args.page_size, "fast")
        t_f = bench_device(run_f) * 1000
        print(f"  fast           : {t_f:7.1f} us  (ok={ok_f})")
        print(f"  gate: <= 100 us? {t_f <= 100}")


if __name__ == "__main__":
    main()
