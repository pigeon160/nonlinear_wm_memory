"""Compute exact supervision statistics across ALL optimal C1 solutions.

Outputs three exact supervision targets per clean sample:
1. Marginal selection frequency per interval: freq_i = #(optima containing i) / #(all optima).
2. Pairwise co-selection strength per interval pair (i, j): cooccur_{ij} = #(optima containing both i and j) / #(all optima).
3. Optimal interval count K* (and total number of optimal solutions).

Exports:
- experiments/c1_optima_nodes.csv
- experiments/c1_optima_pairs.csv
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import ctypes
import json
from pathlib import Path
import random
import statistics
import time

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_CPP_LIB_PATH = Path(__file__).resolve().parent / "libc1_scanline_dp.so"

_LIB = ctypes.CDLL(str(_CPP_LIB_PATH))
_LIB.analyze_c1_optima_dag_cpp.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
]
_LIB.analyze_c1_optima_dag_cpp.restype = ctypes.c_int


def analyze_optima_cpp(
    m: int,
    cap: list[int],
    intervals: list[tuple[int, int, int, int]],
    max_states: int = 2_000_000,
) -> tuple[int, float, list[float], list[float]] | None:
    n_iv = len(intervals)
    out_num_opt = ctypes.c_double(0.0)
    out_iv_freq = (ctypes.c_double * n_iv)()
    out_pair_freq = (ctypes.c_double * (n_iv * n_iv))()

    best_val = _LIB.analyze_c1_optima_dag_cpp(
        m,
        (ctypes.c_int64 * m)(*cap),
        n_iv,
        (ctypes.c_int * n_iv)(*(x[0] for x in intervals)),
        (ctypes.c_int * n_iv)(*(x[1] for x in intervals)),
        (ctypes.c_int64 * n_iv)(*(x[2] for x in intervals)),
        (ctypes.c_int * n_iv)(*(x[3] for x in intervals)),
        max_states,
        ctypes.byref(out_num_opt),
        out_iv_freq,
        out_pair_freq,
    )
    if best_val < 0:
        return None
    return (
        int(best_val),
        float(out_num_opt.value),
        [float(out_iv_freq[i]) for i in range(n_iv)],
        [float(out_pair_freq[i]) for i in range(n_iv * n_iv)],
    )


def verify_against_bruteforce() -> None:
    rng = random.Random(202612)
    for trial in range(50):
        m = rng.randint(5, 9)
        cap = [rng.randint(8, 26) for _ in range(m)]
        ivs: list[tuple[int, int, int, int]] = []
        for gid in range(rng.randint(3, 5)):
            pos = sorted(rng.sample(range(m), k=rng.randint(2, min(m, 5))))
            w = rng.randint(4, 15)
            for a, b in zip(pos, pos[1:]):
                if b - a > 1:
                    ivs.append((a + 1, b - 1, w, gid))
        ivs = ivs[:14]
        n = len(ivs)
        res = analyze_optima_cpp(m, cap, ivs)
        assert res is not None
        dp_val, dp_cnt, dp_freq, dp_pair = res

        opt_masks: list[int] = []
        best = 0
        for mask in range(1 << n):
            used = [0] * m
            ok = True
            cnt = 0
            for i, (l, r, w, _gid) in enumerate(ivs):
                if (mask >> i) & 1:
                    cnt += 1
                    for p in range(l, r + 1):
                        used[p] += w
                        if used[p] > cap[p]:
                            ok = False
                            break
                    if not ok:
                        break
            if ok:
                if cnt > best:
                    best = cnt
                    opt_masks = [mask]
                elif cnt == best:
                    opt_masks.append(mask)

        assert dp_val == best, f"Trial {trial}: val {dp_val} != {best}"
        assert abs(dp_cnt - len(opt_masks)) < 1e-6, f"Trial {trial}: cnt {dp_cnt} != {len(opt_masks)}"
        for i in range(n):
            bf_f = sum(1 for mk in opt_masks if (mk >> i) & 1) / len(opt_masks)
            assert abs(dp_freq[i] - bf_f) < 1e-9, f"Trial {trial} iv {i}: {dp_freq[i]} != {bf_f}"
            for j in range(i + 1, n):
                bf_p = sum(1 for mk in opt_masks if ((mk >> i) & 1) and ((mk >> j) & 1)) / len(opt_masks)
                assert abs(dp_pair[i * n + j] - bf_p) < 1e-9, (
                    f"Trial {trial} pair ({i},{j}): {dp_pair[i*n+j]} != {bf_p}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute exact multi-optima statistics on clean C1 CSV")
    parser.add_argument(
        "--in-csv",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c1_distill_clean.csv",
    )
    parser.add_argument(
        "--out-nodes",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c1_optima_nodes.csv",
    )
    parser.add_argument(
        "--out-pairs",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c1_optima_pairs.csv",
    )
    parser.add_argument("--max-states", type=int, default=2_000_000)
    args = parser.parse_args()

    print("1. Verifying C++ optimal-DAG marginal & pairwise statistics against brute force...")
    verify_against_bruteforce()
    print("   PASS (50/50 exact match on opt_val, num_optima, select_freq, and cooccur_freq).")

    samples: dict[int, list[dict[str, str]]] = defaultdict(list)
    with args.in_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            samples[int(row["sample_id"])].append(row)

    t0 = time.perf_counter()
    node_rows = 0
    pair_rows = 0
    skipped = 0

    freq_always_1 = 0
    freq_always_0 = 0
    freq_ambiguous = 0
    opt_vals: list[int] = []

    args.out_nodes.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.out_nodes.open("w", newline="", encoding="utf-8") as fn,
        args.out_pairs.open("w", newline="", encoding="utf-8") as fp,
    ):
        wn = csv.writer(fn)
        wp = csv.writer(fp)
        wn.writerow([
            "sample_id", "regime", "iv_idx", "m_disc", "l_disc", "r_disc",
            "w", "group_id", "opt_val", "num_optima", "select_freq", "c_list",
        ])
        wp.writerow([
            "sample_id", "iv_a", "iv_b", "freq_a", "freq_b", "cooccur_freq", "num_optima",
        ])

        for sid in sorted(samples.keys()):
            rows = samples[sid]
            regime = rows[0]["regime"]
            m = int(rows[0]["m_disc"])
            c_json = rows[0]["c_list"]
            cap = json.loads(c_json)
            ivs = [
                (int(r["l_disc"]), int(r["r_disc"]), int(r["w"]), int(r["group_id"]))
                for r in rows
            ]
            n_iv = len(ivs)
            res = analyze_optima_cpp(m, cap, ivs, max_states=args.max_states)
            if res is None:
                skipped += 1
                continue
            opt_val, num_opt, freqs, pair_freqs = res
            opt_vals.append(opt_val)

            for i, (ld, rd, w, gid) in enumerate(ivs):
                fr = freqs[i]
                wn.writerow([
                    sid, regime, i, m, ld, rd, w, gid, opt_val, f"{num_opt:.0f}", f"{fr:.8f}", c_json
                ])
                node_rows += 1
                if fr >= 1.0 - 1e-9:
                    freq_always_1 += 1
                elif fr <= 1e-9:
                    freq_always_0 += 1
                else:
                    freq_ambiguous += 1

            for i in range(n_iv):
                for j in range(i + 1, n_iv):
                    co = pair_freqs[i * n_iv + j]
                    wp.writerow([
                        sid, i, j, f"{freqs[i]:.8f}", f"{freqs[j]:.8f}", f"{co:.8f}", f"{num_opt:.0f}"
                    ])
                    pair_rows += 1

    elapsed = time.perf_counter() - t0
    print(f"2. Done in {elapsed:.2f}s (skipped={skipped})")
    print(f"   Nodes CSV : {args.out_nodes} ({node_rows} rows)")
    print(f"   Pairs CSV : {args.out_pairs} ({pair_rows} rows)")
    print(f"   opt_val   : min={min(opt_vals)}, mean={statistics.fmean(opt_vals):.2f}, max={max(opt_vals)}")
    print(
        f"   Interval frequency breakdown (n={node_rows}): "
        f"always_1={freq_always_1} ({freq_always_1/node_rows:.1%}), "
        f"always_0={freq_always_0} ({freq_always_0/node_rows:.1%}), "
        f"fractional(0<f<1)={freq_ambiguous} ({freq_ambiguous/node_rows:.1%})"
    )


if __name__ == "__main__":
    main()
