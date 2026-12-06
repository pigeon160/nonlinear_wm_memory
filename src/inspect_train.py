"""Read-only data analysis tool for inspecting the transparent TRAINING split.

Helps you explore operation frequencies, chunk size distributions, batch sizes,
and VRAM oversubscription ratios on the training workloads before designing your
memory manager. Strictly operates on `split='train'` only.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.workloads import Scale, WorkloadSpec, get_train_workloads


def analyze_train_workload(w: WorkloadSpec) -> dict[str, Any]:
    """Compute objective statistical summaries for a single training workload."""
    op_counts: Counter[str] = Counter()
    chunk_sizes_kb: list[float] = []
    batch_sizes: list[int] = []
    self_splice_count = 0
    cross_splice_count = 0
    live_branches = 0
    peak_live_branches = 0

    for op in w.ops:
        op_counts[op.op_type] += 1
        if op.nbytes is not None:
            chunk_sizes_kb.append(op.nbytes / 1024.0)
        if op.op_type in ("init_root", "fork"):
            live_branches += 1
            peak_live_branches = max(peak_live_branches, live_branches)
        elif op.op_type == "prune":
            live_branches -= 1
        elif op.op_type == "splice":
            if op.branch_handle == op.src_branch_handle:
                self_splice_count += 1
            else:
                cross_splice_count += 1
        elif op.op_type == "execute_batch" and op.batch_handles is not None:
            batch_sizes.append(len(op.batch_handles))

    sorted_kb = sorted(chunk_sizes_kb)
    p90_kb = sorted_kb[int(0.90 * (len(sorted_kb) - 1))] if sorted_kb else 0.0

    return {
        "name": w.name,
        "scale": w.scale,
        "window_size": w.window_size,
        "total_ops": len(w.ops),
        "op_counts": dict(op_counts),
        "cross_splice_count": cross_splice_count,
        "self_splice_count": self_splice_count,
        "peak_live_branches": peak_live_branches,
        "batch_count": len(batch_sizes),
        "avg_batch_size": round(statistics.fmean(batch_sizes), 2) if batch_sizes else 0.0,
        "max_batch_size": max(batch_sizes) if batch_sizes else 0,
        "chunk_size_kb": {
            "min": round(min(sorted_kb), 1) if sorted_kb else 0.0,
            "median": round(statistics.median(sorted_kb), 1) if sorted_kb else 0.0,
            "mean": round(statistics.fmean(sorted_kb), 1) if sorted_kb else 0.0,
            "p90": round(p90_kb, 1),
            "max": round(max(sorted_kb), 1) if sorted_kb else 0.0,
        },
        "vram_capacity_mb": round(w.vram_capacity_bytes / (1024.0 * 1024.0), 3),
        "max_single_branch_mb": round(w.max_single_branch_bytes / (1024.0 * 1024.0), 3),
        "peak_unique_ws_mb": round(w.peak_unique_working_set_bytes / (1024.0 * 1024.0), 3),
        "peak_naive_ws_mb": round(w.peak_naive_working_set_bytes / (1024.0 * 1024.0), 3),
        "unique_oversubscription_x": round(
            w.peak_unique_working_set_bytes / w.vram_capacity_bytes, 2
        ),
        "naive_oversubscription_x": round(
            w.peak_naive_working_set_bytes / w.vram_capacity_bytes, 2
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze the transparent TRAINING workload split")
    parser.add_argument(
        "--scale",
        choices=["fast", "heavy"],
        default="fast",
        help="Training workload scale to inspect.",
    )
    parser.add_argument(
        "--dump-json",
        type=Path,
        default=None,
        help="Optional path to export detailed training stats as JSON.",
    )
    args = parser.parse_args()

    scale: Scale = args.scale
    workloads = get_train_workloads(scale=scale)
    profiles = [analyze_train_workload(w) for w in workloads]

    print(f"=== Training Split Profile (scale={scale}) ===\n")
    for p in profiles:
        cs = p["chunk_size_kb"]
        print(f"[{p['name']}]  window_size={p['window_size']} | total_ops={p['total_ops']}")
        print(
            f"  Capacity   : VRAM={p['vram_capacity_mb']:.3f} MB | "
            f"MaxSingleBranch={p['max_single_branch_mb']:.3f} MB | "
            f"UniqueWS={p['peak_unique_ws_mb']:.3f} MB ({p['unique_oversubscription_x']:.2f}x VRAM) | "
            f"UnsharedWS={p['peak_naive_ws_mb']:.3f} MB ({p['naive_oversubscription_x']:.2f}x VRAM)"
        )
        print(
            f"  Chunk Size : min={cs['min']} KB, median={cs['median']} KB, "
            f"mean={cs['mean']} KB, P90={cs['p90']} KB, max={cs['max']} KB"
        )
        print(
            f"  Branches   : peak_live={p['peak_live_branches']} | "
            f"batches={p['batch_count']} (avg={p['avg_batch_size']}, max={p['max_batch_size']}) | "
            f"splice(cross={p['cross_splice_count']}, self={p['self_splice_count']})"
        )
        print(f"  Op Counts  : {p['op_counts']}\n")

    if args.dump_json is not None:
        args.dump_json.parent.mkdir(parents=True, exist_ok=True)
        args.dump_json.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Exported training profile JSON to: {args.dump_json}")


if __name__ == "__main__":
    main()
