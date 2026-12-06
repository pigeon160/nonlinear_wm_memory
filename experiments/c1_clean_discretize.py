"""Clean and coordinate-discretize the C1 distillation CSV dataset.

Operations performed (strictly preserving exact problem semantics):
1. Remove individually infeasible intervals (w > min_{i in [l, r]} a_i) that can never be selected.
2. Remove trivial samples with zero capacity conflict (where selecting all feasible intervals
   already satisfies every position's capacity constraint).
3. Coordinate-discretize remaining intervals per sample:
   - Collect all l_j and (r_j + 1), sort & deduplicate -> x_0 < x_1 < ... < x_P.
   - Basic segment t (0 <= t < P) has bottleneck capacity C_t = min_{i in [x_t, x_{t+1}-1]} a_i.
   - Map each interval [l_j, r_j] to discretized closed segment range [l'_j, r'_j].
4. Export cleaned & discretized dataset to CSV.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def clean_and_discretize(in_csv: Path, out_csv: Path) -> None:
    samples: dict[int, list[dict[str, str]]] = defaultdict(list)
    with in_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            samples[int(row["sample_id"])].append(row)

    total_samples = len(samples)
    total_rows_in = sum(len(v) for v in samples.values())

    kept_samples = 0
    dropped_no_conflict = 0
    dropped_empty_after_filter = 0
    dropped_infeasible_iv = 0
    total_rows_out = 0
    sel_1 = 0
    sel_0 = 0

    m_before_list: list[int] = []
    m_after_list: list[int] = []

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["sample_id", "regime", "m_disc", "l_disc", "r_disc", "w", "group_id", "selected", "c_list"]
        )

        for sid in sorted(samples.keys()):
            rows = samples[sid]
            regime = rows[0]["regime"]
            m_orig = int(rows[0]["m"])
            a_list: list[int] = json.loads(rows[0]["a_list"])

            # 1. Filter out individually infeasible intervals
            feasible_rows: list[tuple[int, int, int, int, int]] = []
            for r in rows:
                l = int(r["l"])
                rr = int(r["r"])
                w = int(r["w"])
                gid = int(r["group_id"])
                sel = int(r["selected"])
                if w > min(a_list[l : rr + 1]):
                    assert sel == 0, f"Infeasible interval marked selected in sample {sid}"
                    dropped_infeasible_iv += 1
                    continue
                feasible_rows.append((l, rr, w, gid, sel))

            if not feasible_rows:
                dropped_empty_after_filter += 1
                continue

            # 2. Drop trivial zero-conflict samples (all feasible intervals fit simultaneously)
            load = [0] * m_orig
            for l, rr, w, _gid, _sel in feasible_rows:
                for p in range(l, rr + 1):
                    load[p] += w
            if all(load[p] <= a_list[p] for p in range(m_orig)):
                dropped_no_conflict += 1
                continue

            # 3. Coordinate discretization on feasible intervals
            pts = sorted({x for l, rr, _w, _gid, _sel in feasible_rows for x in (l, rr + 1)})
            pt_to_idx = {x: idx for idx, x in enumerate(pts)}
            m_disc = len(pts) - 1
            c_list = [min(a_list[pts[t] : pts[t + 1]]) for t in range(m_disc)]

            # Sanity check: selected intervals still satisfy discretized capacities
            sel_load = [0] * m_disc
            disc_rows: list[tuple[int, int, int, int, int]] = []
            for l, rr, w, gid, sel in feasible_rows:
                ld = pt_to_idx[l]
                rd = pt_to_idx[rr + 1] - 1
                disc_rows.append((ld, rd, w, gid, sel))
                if sel == 1:
                    for t in range(ld, rd + 1):
                        sel_load[t] += w
            assert all(sel_load[t] <= c_list[t] for t in range(m_disc)), (
                f"Discretized capacity violated in sample {sid}"
            )

            c_json = json.dumps(c_list)
            for ld, rd, w, gid, sel in disc_rows:
                writer.writerow([kept_samples, regime, m_disc, ld, rd, w, gid, sel, c_json])
                total_rows_out += 1
                if sel == 1:
                    sel_1 += 1
                else:
                    sel_0 += 1

            m_before_list.append(m_orig)
            m_after_list.append(m_disc)
            kept_samples += 1

    print(f"Input  : {in_csv} ({total_samples} samples, {total_rows_in} intervals)")
    print(f"Output : {out_csv} ({kept_samples} samples, {total_rows_out} intervals)")
    print(f"Cleaned:")
    print(f"  - Dropped individually infeasible intervals : {dropped_infeasible_iv}")
    print(f"  - Dropped empty-after-filter samples        : {dropped_empty_after_filter}")
    print(f"  - Dropped trivial zero-conflict samples     : {dropped_no_conflict}")
    if kept_samples > 0:
        print(
            f"Discretization: m_orig mean={statistics.fmean(m_before_list):.2f} -> "
            f"m_disc mean={statistics.fmean(m_after_list):.2f} (max={max(m_after_list)})"
        )
        print(
            f"Label balance : selected=1: {sel_1} ({sel_1 / total_rows_out:.3f}), "
            f"selected=0: {sel_0} ({sel_0 / total_rows_out:.3f})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and discretize C1 distillation CSV")
    parser.add_argument(
        "--in-csv",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c1_distill_dataset.csv",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c1_distill_clean.csv",
    )
    args = parser.parse_args()
    clean_and_discretize(args.in_csv, args.out_csv)


if __name__ == "__main__":
    main()
