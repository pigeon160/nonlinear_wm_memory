"""Offline exact solver (Scanline Bitmask DP) & synthetic dataset generator for C1 distillation.

Implements the user-specified dynamic-active-group scanline bitmask DP with full
backtracking (no rolling overwrite) to recover exact optimal interval selections,
then generates synthetic C1 instances matching the TRAINING split's statistical
distributions (both moderate and extreme regimes) and exports them to CSV.

Strictly uses only `split='train'` statistics; never accesses hidden test data.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import ctypes
import csv
import json
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.workloads import get_train_workloads

_CPP_LIB_PATH = Path(__file__).resolve().parent / "libc1_scanline_dp.so"
_CPP_LIB: ctypes.CDLL | None = None
if _CPP_LIB_PATH.exists():
    _CPP_LIB = ctypes.CDLL(str(_CPP_LIB_PATH))
    _CPP_LIB.solve_c1_dp_cpp.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int64),
    ]
    _CPP_LIB.solve_c1_dp_cpp.restype = ctypes.c_int


def solve_c1_scanline_dp_cpp(
    m: int,
    cap: list[int],
    intervals: list[tuple[int, int, int, int]],
    max_states: int = 2_000_000,
) -> tuple[int, list[int], int] | None:
    """Fast C++17 scanline bitmask DP backend via ctypes."""
    assert _CPP_LIB is not None, f"C++ library not found at {_CPP_LIB_PATH}"
    n_iv = len(intervals)
    if n_iv == 0:
        return 0, [], 1

    cap_arr = (ctypes.c_int64 * m)(*cap)
    l_arr = (ctypes.c_int * n_iv)(*(it[0] for it in intervals))
    r_arr = (ctypes.c_int * n_iv)(*(it[1] for it in intervals))
    w_arr = (ctypes.c_int64 * n_iv)(*(it[2] for it in intervals))
    g_arr = (ctypes.c_int * n_iv)(*(it[3] for it in intervals))
    out_sel = (ctypes.c_int * n_iv)()
    out_peak = ctypes.c_int64(0)

    best_val = _CPP_LIB.solve_c1_dp_cpp(
        m,
        cap_arr,
        n_iv,
        l_arr,
        r_arr,
        w_arr,
        g_arr,
        max_states,
        out_sel,
        ctypes.byref(out_peak),
    )
    if best_val < 0:
        return None
    selected = list(out_sel)
    assert sum(selected) == best_val, f"C++ backtrack mismatch: {sum(selected)} != {best_val}"
    return int(best_val), selected, int(out_peak.value)


def solve_c1_scanline_dp(
    m: int,
    cap: list[int],
    intervals: list[tuple[int, int, int, int]],
    max_states: int = 300_000,
) -> tuple[int, list[int], int] | None:
    """Exact scanline bitmask DP with dynamic active-group compression and path recovery.

    Args:
        m: Number of query positions (0 .. m-1).
        cap: Remaining capacity a_i at each position i (0 <= i < m).
        intervals: List of (l, r, w, group_id), 0 <= l <= r < m.
                   Intervals within the same group_id are mutually disjoint.
        max_states: Safety state-count cap to prevent memory blowup on extreme instances.

    Returns:
        (max_selected_count, selected_flags, peak_states) where selected_flags[idx] is 0 or 1,
        or None if peak_states exceeds max_states.
    """
    n_iv = len(intervals)
    if n_iv == 0:
        return 0, [], 1

    # Pre-filter individually infeasible intervals (w > min_{i in [l, r]} a_i)
    # These can never be selected in any valid solution.
    feasible_indices: list[int] = []
    for idx, (l, r, w, _gid) in enumerate(intervals):
        seg_min = min(cap[l : r + 1])
        if w <= seg_min:
            feasible_indices.append(idx)

    if not feasible_indices:
        return 0, [0] * n_iv, 1

    pts_set: set[int] = set()
    enter: dict[int, list[int]] = defaultdict(list)
    leave: dict[int, list[int]] = defaultdict(list)
    for idx in feasible_indices:
        l, r, _w, _gid = intervals[idx]
        pts_set.add(l)
        pts_set.add(r + 1)
        enter[l].append(idx)
        leave[r + 1].append(idx)

    pts = sorted(pts_set)

    # Precompute bottleneck capacity C_t = min_{i in [x_t, x_{t+1}-1]} a_i
    seg_caps = [min(cap[pts[t] : pts[t + 1]]) for t in range(len(pts) - 1)]

    # active: list of (group_id, w, interval_idx) corresponding to bit positions 0..k-1
    active: list[tuple[int, int, int]] = []

    # dp: dict[mask -> (val, sum_w)]
    dp: dict[int, tuple[int, int]] = {0: (0, 0)}

    # History for exact backtracking (abandon rolling overwrite):
    # Each step appends a dict[new_mask -> (old_mask, chosen_interval_idx_or_None)]
    history: list[dict[int, tuple[int, int | None]]] = []
    peak_states = 1

    for t in range(len(pts) - 1):
        x = pts[t]
        c_t = seg_caps[t]

        # 1. Process all leave events at x (r_j + 1 == x)
        if x in leave:
            leave_set = set(leave[x])
            keep_pos = [pos for pos, item in enumerate(active) if item[2] not in leave_set]
            new_active = [active[pos] for pos in keep_pos]
            new_dp: dict[int, tuple[int, int]] = {}
            back_step: dict[int, tuple[int, int | None]] = {}

            for mask, (val, _sw) in dp.items():
                nmask = 0
                nsw = 0
                for new_pos, old_pos in enumerate(keep_pos):
                    if (mask >> old_pos) & 1:
                        nmask |= 1 << new_pos
                        nsw += active[old_pos][1]
                prev = new_dp.get(nmask)
                if prev is None or val > prev[0]:
                    new_dp[nmask] = (val, nsw)
                    back_step[nmask] = (mask, None)

            active = new_active
            dp = new_dp
            history.append(back_step)

        # 2. Process all enter events at x (l_j == x)
        if x in enter:
            for idx in enter[x]:
                _l, _r, w, gid = intervals[idx]
                bit = 1 << len(active)
                active.append((gid, w, idx))

                new_dp = {}
                back_step = {}
                for mask, (val, sw) in dp.items():
                    # Option 0: do not select interval idx
                    new_dp[mask] = (val, sw)
                    back_step[mask] = (mask, None)
                    # Option 1: select interval idx (only if sum_w + w <= C_t)
                    nsw = sw + w
                    if nsw <= c_t:
                        nmask = mask | bit
                        new_dp[nmask] = (val + 1, nsw)
                        back_step[nmask] = (mask, idx)

                dp = new_dp
                history.append(back_step)
                if len(dp) > peak_states:
                    peak_states = len(dp)
                if len(dp) > max_states:
                    return None

        # 3. Check capacity constraint for basic segment [x_t, x_{t+1}-1]
        if any(sw > c_t for _val, sw in dp.values()):
            dp = {mask: v for mask, v in dp.items() if v[1] <= c_t}

    if not dp:
        return 0, [0] * n_iv, peak_states

    # Pick optimal final state and backtrack through history
    best_mask = max(dp.keys(), key=lambda mk: dp[mk][0])
    best_val = dp[best_mask][0]

    selected = [0] * n_iv
    cur_mask = best_mask
    for step_map in reversed(history):
        prev_mask, chosen_idx = step_map[cur_mask]
        if chosen_idx is not None:
            selected[chosen_idx] = 1
        cur_mask = prev_mask

    assert sum(selected) == best_val, f"Backtrack mismatch: {sum(selected)} != {best_val}"
    return best_val, selected, peak_states


def _bruteforce_verify(
    m: int, cap: list[int], intervals: list[tuple[int, int, int, int]]
) -> int:
    """Exponential brute force for unit-testing solve_c1_scanline_dp on small instances."""
    n = len(intervals)
    best = 0
    for mask in range(1 << n):
        used = [0] * m
        ok = True
        cnt = 0
        for i in range(n):
            if (mask >> i) & 1:
                l, r, w, _gid = intervals[i]
                cnt += 1
                for p in range(l, r + 1):
                    used[p] += w
                    if used[p] > cap[p]:
                        ok = False
                        break
                if not ok:
                    break
        if ok and cnt > best:
            best = cnt
    return best


def verify_solver_correctness() -> None:
    """Run randomized small-instance checks against brute force."""
    rng = random.Random(2026)
    for trial in range(50):
        m = rng.randint(5, 10)
        cap = [rng.randint(8, 30) for _ in range(m)]
        intervals: list[tuple[int, int, int, int]] = []
        n_groups = rng.randint(3, 6)
        for gid in range(n_groups):
            # Generate disjoint intervals within the same group
            pos = sorted(rng.sample(range(m), k=rng.randint(2, min(m, 5))))
            w = rng.randint(4, 16)
            for a, b in zip(pos, pos[1:]):
                if b - a > 1:
                    intervals.append((a + 1, b - 1, w, gid))
        if len(intervals) > 15:
            intervals = intervals[:15]
        res = solve_c1_scanline_dp_cpp(m, cap, intervals) if _CPP_LIB is not None else solve_c1_scanline_dp(m, cap, intervals)
        assert res is not None
        val, sel, _ = res
        bf = _bruteforce_verify(m, cap, intervals)
        assert val == bf, f"Trial {trial}: dp={val} != bf={bf}"
        # Verify feasibility of recovered solution
        used = [0] * m
        for flag, (l, r, w, _gid) in zip(sel, intervals):
            if flag:
                for p in range(l, r + 1):
                    used[p] += w
        assert all(used[p] <= cap[p] for p in range(m))


def extract_train_distributions() -> dict[str, Any]:
    """Extract empirical chunk-size and capacity-tightness distributions from split='train'."""
    chunk_sizes_kb: list[int] = []
    cap_ratios: list[float] = []
    branch_counts: list[int] = []
    window_sizes: list[int] = []

    for w in get_train_workloads(scale="fast"):
        window_sizes.append(w.window_size)
        W = w.window_size
        branches: dict[int, tuple[list[int], int]] = {}
        csize: dict[int, int] = {}
        for op in w.ops:
            tp = op.op_type
            if tp == "init_root":
                branches[op.branch_handle] = ([op.chunk_id], 0)
                csize[op.chunk_id] = op.nbytes
                chunk_sizes_kb.append(op.nbytes // 1024)
            elif tp == "append":
                seq, step = branches[op.branch_handle]
                branches[op.branch_handle] = ((seq + [op.chunk_id])[-W:], step + 1)
                csize[op.chunk_id] = op.nbytes
                chunk_sizes_kb.append(op.nbytes // 1024)
            elif tp == "fork":
                seq, step = branches[op.branch_handle]
                branches[op.new_branch_handle] = (list(seq), step)
            elif tp == "prune":
                del branches[op.branch_handle]
            elif tp == "rollback":
                seq, step = branches[op.branch_handle]
                e = step - len(seq) + 1
                branches[op.branch_handle] = (seq[: op.target_step - e + 1], op.target_step)
            elif tp == "patch":
                seq, step = branches[op.branch_handle]
                e = step - len(seq) + 1
                nseq = list(seq)
                nseq[op.step_idx - e] = op.chunk_id
                branches[op.branch_handle] = (nseq, step)
                csize[op.chunk_id] = op.nbytes
                chunk_sizes_kb.append(op.nbytes // 1024)
            elif tp == "splice":
                s_seq, s_step = branches[op.src_branch_handle]
                s_e = s_step - len(s_seq) + 1
                seg = s_seq[op.start_step - s_e : op.end_step - s_e]
                d_seq, d_step = branches[op.branch_handle]
                branches[op.branch_handle] = ((d_seq + seg)[-W:], d_step + len(seg))
            elif tp == "execute_batch":
                branch_counts.append(len(op.batch_handles))
                for b in op.batch_handles:
                    seq, _ = branches[b]
                    req = sum(csize[cid] for cid in set(seq))
                    cap_ratios.append(req / w.vram_capacity_bytes)

    return {
        "chunk_sizes_kb": chunk_sizes_kb,
        "cap_ratios": cap_ratios,
        "branch_counts": branch_counts,
        "window_sizes": window_sizes,
    }


def generate_synthetic_batch(
    rng: random.Random,
    dist: dict[str, Any],
    regime: str,
    min_sharing_degree: int = 2,
    warm_start: bool = False,
) -> tuple[int, list[int], list[tuple[int, int, int, int]]]:
    """Simulate a DAG timeline matching training-set operation patterns and emit one C1 batch."""
    W = rng.choice(dist["window_sizes"])
    chunk_sizes_kb = dist["chunk_sizes_kb"]

    if regime == "moderate":
        target_branches = rng.randint(8, 14)
        vram_headroom_mult = rng.uniform(1.22, 1.45)
        n_steps = rng.randint(60, 110)
    else:  # extreme
        target_branches = rng.randint(12, 18)
        vram_headroom_mult = rng.uniform(1.03, 1.20)
        n_steps = rng.randint(80, 140)

    next_cid = 1
    next_bid = 1
    csize: dict[int, int] = {}

    def new_chunk() -> int:
        nonlocal next_cid
        cid = next_cid
        next_cid += 1
        csize[cid] = rng.choice(chunk_sizes_kb) * 1024
        return cid

    branches: dict[int, list[int]] = {0: [new_chunk()]}
    # Warm up root
    for _ in range(rng.randint(4, W)):
        branches[0] = (branches[0] + [new_chunk()])[-W:]

    # Simulate realistic mix of fork / append / patch / splice / rollback / prune
    for _ in range(n_steps):
        bids = list(branches.keys())
        r = rng.random()
        if len(bids) < target_branches and r < 0.28:
            src = rng.choice(bids)
            branches[next_bid] = list(branches[src])
            next_bid += 1
        elif len(bids) > max(4, target_branches // 2) and r < 0.36:
            victim = rng.choice(bids)
            del branches[victim]
        elif r < 0.68:
            b = rng.choice(bids)
            branches[b] = (branches[b] + [new_chunk()])[-W:]
        elif r < 0.82:
            b = rng.choice(bids)
            pos = rng.randrange(len(branches[b]))
            branches[b][pos] = new_chunk()
        elif r < 0.94:
            dst = rng.choice(bids)
            src = rng.choice(bids)
            s_seq = branches[src]
            s_len = len(s_seq)
            a = rng.randrange(s_len)
            b_end = rng.randint(a + 1, min(s_len, a + 4))
            seg = s_seq[a:b_end]
            branches[dst] = (branches[dst] + seg)[-W:]
        else:
            b = rng.choice(bids)
            if len(branches[b]) > 2:
                cut = rng.randint(1, len(branches[b]) - 1)
                branches[b] = branches[b][:cut]

    batch_bids = list(branches.keys())
    rng.shuffle(batch_bids)
    if len(batch_bids) > target_branches:
        batch_bids = batch_bids[:target_branches]

    m = len(batch_bids)
    reqs = [sum(csize[cid] for cid in set(branches[b])) for b in batch_bids]
    max_req = max(reqs)
    vram_cap = int(max_req * vram_headroom_mult)
    cap = [vram_cap - req for req in reqs]

    pos_map: dict[int, list[int]] = defaultdict(list)
    for idx, b in enumerate(batch_bids):
        for cid in set(branches[b]):
            pos_map[cid].append(idx)

    warm_cids: set[int] = set()
    if warm_start:
        all_cids = list(pos_map.keys())
        rng.shuffle(all_cids)
        target_fill = int(vram_cap * rng.uniform(0.50, 0.95))
        used_fill = 0
        for cid in all_cids:
            if used_fill + csize[cid] <= target_fill:
                warm_cids.add(cid)
                used_fill += csize[cid]

    intervals: list[tuple[int, int, int, int]] = []
    for cid, ps in pos_map.items():
        w_bytes = csize[cid]
        if warm_start and cid in warm_cids and ps[0] >= 1:
            intervals.append((0, ps[0] - 1, w_bytes, cid))
        if len(ps) < min_sharing_degree:
            continue
        for a, b_idx in zip(ps, ps[1:]):
            if b_idx - a > 1:
                intervals.append((a + 1, b_idx - 1, w_bytes, cid))

    return m, cap, intervals


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate C1 distillation dataset via exact scanline DP")
    parser.add_argument("--num-samples", type=int, default=500, help="Target number of solved samples")
    parser.add_argument("--max-states", type=int, default=2_000_000, help="DP state cap per sample")
    parser.add_argument("--min-sharing", type=int, default=2, help="Minimum sharing degree to include")
    parser.add_argument("--warm-start", action="store_true", help="Simulate non-empty initial VRAM with l=0 intervals")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c1_distill_dataset.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()

    solver_fn = solve_c1_scanline_dp_cpp if _CPP_LIB is not None else solve_c1_scanline_dp
    backend_name = "C++17 (libc1_scanline_dp.so)" if _CPP_LIB is not None else "Python"
    print(f"1. Verifying exact scanline DP [{backend_name}] against brute-force oracle...")
    verify_solver_correctness()
    print("   PASS (50/50 randomized small instances exact match).")

    print("2. Extracting empirical distributions from split='train'...")
    dist = extract_train_distributions()

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    solved_samples = 0
    skipped_empty = 0
    skipped_states = 0
    total_rows = 0
    peaks: list[int] = []
    iv_counts: list[int] = []
    sel_ratios: list[float] = []
    regime_counts = {"moderate": 0, "extreme": 0}

    t0 = time.perf_counter()
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "regime", "m", "l", "r", "w", "group_id", "selected", "a_list"])

        attempts = 0
        max_attempts = args.num_samples * 15
        while solved_samples < args.num_samples and attempts < max_attempts:
            attempts += 1
            regime = "moderate" if (solved_samples % 2 == 0) else "extreme"
            m, cap, intervals = generate_synthetic_batch(
                rng, dist, regime=regime, min_sharing_degree=args.min_sharing, warm_start=args.warm_start
            )
            if not intervals:
                skipped_empty += 1
                continue

            res = solver_fn(m, cap, intervals, max_states=args.max_states)
            if res is None:
                skipped_states += 1
                continue

            best_val, selected, peak_states = res
            a_json = json.dumps(cap)
            for (l, r, w, gid), flag in zip(intervals, selected):
                writer.writerow([solved_samples, regime, m, l, r, w, gid, flag, a_json])
                total_rows += 1

            solved_samples += 1
            regime_counts[regime] += 1
            peaks.append(peak_states)
            iv_counts.append(len(intervals))
            sel_ratios.append(best_val / len(intervals))

    elapsed = time.perf_counter() - t0
    print(f"3. Done in {elapsed:.2f}s -> {args.out_csv}")
    print(f"   Solved samples : {solved_samples} (moderate={regime_counts['moderate']}, extreme={regime_counts['extreme']})")
    print(f"   Skipped        : empty={skipped_empty}, exceeded_max_states={skipped_states}")
    print(f"   Total CSV rows : {total_rows} (intervals/sample: min={min(iv_counts)}, mean={statistics.fmean(iv_counts):.1f}, max={max(iv_counts)})")
    print(f"   DP peak states : min={min(peaks)}, median={statistics.median(peaks):.0f}, max={max(peaks)}")
    print(f"   Selected ratio : mean={statistics.fmean(sel_ratios):.3f}")


if __name__ == "__main__":
    main()
