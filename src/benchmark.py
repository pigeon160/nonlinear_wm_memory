"""Benchmark runner and visualizer for two-tier variable-size nonlinear DAG memory managers.

Supports both:
    - `--split train` (default): transparent training set with full diagnostics and curves.
    - `--split test`: blind evaluation against opaque `data/hidden_test_{scale}.bin` bundles.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import sys
from typing import Literal, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure `src.*` imports resolve when invoked directly as `python nonlinear_wm_memory/src/benchmark.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.baseline_naive import NaiveLinearWindowManager
from src.baseline_strong import StrongHeuristicWindowManager
from src.hardware import HardwareSimulator
from src.interfaces import BaseWindowManager
from src.solver_template import MyNonlinearMemoryManager
from src.verifier import WorkloadRunResult, run_workload_with_verification
from src.workloads import Scale, Split, WorkloadSpec, get_all_workloads


def _create_manager(
    solver: Literal["naive", "strong", "custom"],
    hw: HardwareSimulator,
    window_size: int,
) -> BaseWindowManager:
    if solver == "naive":
        return NaiveLinearWindowManager(hw=hw, window_size=window_size)
    if solver == "strong":
        return StrongHeuristicWindowManager(hw=hw, window_size=window_size)
    if solver == "custom":
        return MyNonlinearMemoryManager(hw=hw, window_size=window_size)
    raise ValueError(f"Unknown solver: {solver!r}")


def _latency_stats_p999(samples: list[float]) -> tuple[float, float]:
    """Return (mean_us, p99_9_us) for a list of microsecond latency samples."""
    if not samples:
        return 0.0, 0.0
    mean_val = statistics.fmean(samples)
    sorted_vals = sorted(samples)
    idx = min(len(sorted_vals) - 1, int(0.999 * (len(sorted_vals) - 1)))
    p999_val = sorted_vals[idx]
    return mean_val, p999_val


def _mb(nbytes: int) -> float:
    return nbytes / (1024.0 * 1024.0)


def _ratio_str(base_val: float, cur_val: float, is_baseline: bool) -> str:
    if is_baseline:
        return "1.00x (baseline)"
    if cur_val <= 0:
        return "inf" if base_val > 0 else "1.00x"
    ratio = base_val / cur_val
    pct = (1.0 - cur_val / base_val) * 100.0 if base_val > 0 else 0.0
    return f"{ratio:.2f}x ({pct:+.1f}%)"


def _save_plots(
    results: list[WorkloadRunResult],
    baseline_results: list[WorkloadRunResult],
    solver: str,
    scale: str,
    split: Split,
    results_dir: Path,
) -> tuple[Path, Optional[Path]]:
    results_dir.mkdir(parents=True, exist_ok=True)

    names = [r.workload_name for r in results]
    x = list(range(len(names)))
    width = 0.36

    # 1. Multi-metric Comparison Bar Chart
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax_pcie, ax_e2e, ax_ram, ax_wa = axes.flatten()

    def _bar_pair(
        ax: plt.Axes,
        base_vals: list[float],
        cur_vals: list[float],
        ylabel: str,
        title: str,
    ) -> None:
        if solver == "custom":
            ax.bar([i - width / 2 for i in x], base_vals, width, label="Naive Baseline", color="#94a3b8")
            ax.bar([i + width / 2 for i in x], cur_vals, width, label="Custom Solver", color="#2563eb")
        else:
            ax.bar(x, cur_vals, width=0.5, label="Naive Baseline", color="#475569")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=16, ha="right", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    tag = f"{solver}, {split}/{scale}"
    _bar_pair(
        ax_pcie,
        [_mb(b.pcie_total_bytes) for b in baseline_results],
        [_mb(r.pcie_total_bytes) for r in results],
        "Total PCIe Traffic (MB)",
        f"Total PCIe H2D+D2H Traffic ({tag})",
    )
    _bar_pair(
        ax_e2e,
        [b.e2e_total_time_ms for b in baseline_results],
        [r.e2e_total_time_ms for r in results],
        "E2E Time: HW + CPU (ms)",
        f"End-to-End Total Time ({tag})",
    )
    _bar_pair(
        ax_ram,
        [_mb(b.peak_ram_bytes) for b in baseline_results],
        [_mb(r.peak_ram_bytes) for r in results],
        "Peak Host RAM (MB)",
        f"Peak Host RAM Usage ({tag})",
    )
    _bar_pair(
        ax_wa,
        [b.vram_write_amplification for b in baseline_results],
        [r.vram_write_amplification for r in results],
        "Write Amplification (copy / ingest)",
        f"VRAM Internal Write Amplification ({tag})",
    )

    fig.tight_layout()
    bar_filename = "benchmark_comparison.png" if split == "train" else "test_comparison.png"
    bar_path = results_dir / bar_filename
    fig.savefig(bar_path, dpi=150)
    plt.close(fig)

    # 2. Per-step trajectories are ONLY plotted for the transparent training split
    if split == "test":
        return bar_path, None

    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 9))
    for idx, (r, b) in enumerate(zip(results, baseline_results)):
        ax = axes2.flatten()[idx]
        steps = list(range(1, len(r.pcie_trace_mb) + 1))
        if solver == "custom":
            b_steps = list(range(1, len(b.pcie_trace_mb) + 1))
            ax.plot(b_steps, b.pcie_trace_mb, label="Baseline PCIe (MB)", color="#94a3b8", linestyle="--")
            ax.plot(steps, r.pcie_trace_mb, label="Custom PCIe (MB)", color="#2563eb", linewidth=1.8)
        else:
            ax.plot(steps, r.pcie_trace_mb, label="Cumulative PCIe (MB)", color="#0f172a", linewidth=1.6)

        ax2 = ax.twinx()
        ax2.plot(steps, r.ram_trace_mb, label="Host RAM (MB)", color="#10b981", alpha=0.75, linewidth=1.3)
        ax2.set_ylabel("Host RAM (MB)", color="#059669", fontsize=8)

        status_tag = "PASS" if r.passed else "FAIL"
        ax.set_title(
            f"{r.workload_name} [{status_tag}] (VRAM={_mb(r.vram_capacity_bytes):.2f}MB)",
            fontsize=10,
        )
        ax.set_xlabel("Operation Step")
        ax.set_ylabel("Cumulative PCIe (MB)")
        ax.grid(True, linestyle="--", alpha=0.4)

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5)

    fig2.suptitle(f"Training Split PCIe Traffic & Host RAM Trajectories ({tag})", fontsize=12)
    fig2.tight_layout()
    curve_path = results_dir / "traffic_and_ram_curves.png"
    fig2.savefig(curve_path, dpi=150)
    plt.close(fig2)

    return bar_path, curve_path


def _write_summary_markdown(
    results: list[WorkloadRunResult],
    baseline_results: list[WorkloadRunResult],
    workloads: list[WorkloadSpec],
    solver: str,
    scale: str,
    split: Split,
    results_dir: Path,
) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / f"benchmark_summary_{split}.md"
    is_base = solver == "naive"
    is_blind = split == "test"

    lines: list[str] = [
        f"# Benchmark Summary (`solver={solver}`, `split={split}`, `scale={scale}`)",
        "",
        "## 1. Hardware Traffic, Timing & Memory Efficiency",
        "",
    ]

    if is_blind:
        lines.extend(
            [
                "> **Blind Evaluation Mode**: internal hidden test trace parameters (VRAM/working-set layout and step trajectories) are omitted.",
                "",
                "| Hidden Case | Status | PCIe H2D / D2H / Total (MB) | PCIe Reduction | Sim HW (ms) | CPU Sched (ms) | E2E Total (ms) | VRAM Write Amp | Peak RAM (MB) | RAM Compression |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
    else:
        lines.extend(
            [
                "| Workload | Status | VRAM Cap / Unique WS (MB) | PCIe H2D / D2H / Total (MB) | PCIe Reduction | Sim HW (ms) | CPU Sched (ms) | E2E Total (ms) | VRAM Write Amp | Peak RAM (MB) | RAM Compression |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )

    for r, b, w in zip(results, baseline_results, workloads):
        pcie_red = _ratio_str(float(b.pcie_total_bytes), float(r.pcie_total_bytes), is_base)
        ram_comp = _ratio_str(float(b.peak_ram_bytes), float(r.peak_ram_bytes), is_base)
        if is_blind:
            lines.append(
                f"| `{r.workload_name}` | {'PASS' if r.passed else 'FAIL'} | "
                f"{_mb(r.pcie_h2d_bytes):.2f} / {_mb(r.pcie_d2h_bytes):.2f} / {_mb(r.pcie_total_bytes):.2f} | "
                f"{pcie_red} | {r.simulated_hw_time_ms:.2f} | {r.cpu_schedule_time_ms:.2f} | "
                f"{r.e2e_total_time_ms:.2f} | {r.vram_write_amplification:.3f} | {_mb(r.peak_ram_bytes):.2f} | {ram_comp} |"
            )
        else:
            lines.append(
                f"| `{r.workload_name}` | {'PASS' if r.passed else 'FAIL'} ({r.completed_ops}/{r.total_ops}) | "
                f"{_mb(w.vram_capacity_bytes):.2f} / {_mb(w.peak_unique_working_set_bytes):.2f} | "
                f"{_mb(r.pcie_h2d_bytes):.2f} / {_mb(r.pcie_d2h_bytes):.2f} / {_mb(r.pcie_total_bytes):.2f} | "
                f"{pcie_red} | {r.simulated_hw_time_ms:.2f} | {r.cpu_schedule_time_ms:.2f} | "
                f"{r.e2e_total_time_ms:.2f} | {r.vram_write_amplification:.3f} | {_mb(r.peak_ram_bytes):.2f} | {ram_comp} |"
            )

    lines.extend(
        [
            "",
            "## 2. Core Operation Latency — Mean / P99.9 (microseconds)",
            "",
            "| Workload | `append` | `fork` | `prune` | `rollback` | `patch` | `splice` | `execute_batch` |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    op_keys = ("append", "fork", "prune", "rollback", "patch", "splice", "execute_batch")
    for r in results:
        cells = []
        for key in op_keys:
            m, p999 = _latency_stats_p999(r.latencies_us[key])
            cells.append(f"{m:.1f} / {p999:.1f}")
        lines.append(f"| `{r.workload_name}` | " + " | ".join(cells) + " |")

    errors = [(r.workload_name, r.error_message) for r in results if r.error_message]
    if errors:
        lines.extend(["", "## 3. Failures / Diagnostics", ""])
        for name, msg in errors:
            lines.append(f"- **`{name}`**: {msg}")

    lines.extend(["", "## 4. Generated Plots", ""])
    if is_blind:
        lines.append(
            "- `test_comparison.png`: Blind test aggregate comparison across PCIe traffic, E2E time, peak Host RAM, and VRAM write amplification."
        )
    else:
        lines.append(
            "- `benchmark_comparison.png`: Training split comparison across PCIe traffic, E2E time, peak Host RAM, and VRAM write amplification."
        )
        lines.append(
            "- `traffic_and_ram_curves.png`: Training split cumulative PCIe traffic and Host RAM trajectories over operation steps."
        )
    lines.append("")

    content = "\n".join(lines)
    summary_path.write_text(content, encoding="utf-8")
    if split == "train":
        # Keep default results/benchmark_summary.md synced with the latest training run
        (results_dir / "benchmark_summary.md").write_text(content, encoding="utf-8")
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Two-Tier Variable-Size Nonlinear DAG Memory Management Benchmark"
    )
    parser.add_argument(
        "--solver",
        choices=["naive", "strong", "custom"],
        default="naive",
        help="Which memory manager implementation to evaluate.",
    )
    parser.add_argument(
        "--split",
        choices=["train", "test"],
        default="train",
        help="Workload split: transparent 'train' (default) or blind 'test'.",
    )
    parser.add_argument(
        "--scale",
        choices=["fast", "heavy"],
        default="fast",
        help="Workload scale: 'fast' (quick iteration) or 'heavy' (high-volume stress).",
    )
    args = parser.parse_args()

    scale: Scale = args.scale
    split: Split = args.split
    workloads = get_all_workloads(scale=scale, split=split)
    results: list[WorkloadRunResult] = []
    baseline_results: list[WorkloadRunResult] = []

    print(f"Running benchmark: solver={args.solver}, split={split}, scale={scale}")
    for w in workloads:
        hw = HardwareSimulator(
            vram_capacity_bytes=w.vram_capacity_bytes,
            ram_capacity_bytes=w.ram_capacity_bytes,
        )
        manager = _create_manager(args.solver, hw, w.window_size)
        res = run_workload_with_verification(manager, hw, w)
        results.append(res)

        if args.solver == "naive":
            baseline_results.append(res)
        else:
            base_hw = HardwareSimulator(
                vram_capacity_bytes=w.vram_capacity_bytes,
                ram_capacity_bytes=w.ram_capacity_bytes,
            )
            base_mgr = _create_manager("naive", base_hw, w.window_size)
            base_res = run_workload_with_verification(base_mgr, base_hw, w)
            baseline_results.append(base_res)

        status = "PASS" if res.passed else "FAIL"
        if split == "test":
            print(
                f"  [{status}] {w.name:<22} | "
                f"PCIe={_mb(res.pcie_total_bytes):.2f}MB | HW={res.simulated_hw_time_ms:.2f}ms | "
                f"CPU={res.cpu_schedule_time_ms:.2f}ms | E2E={res.e2e_total_time_ms:.2f}ms | "
                f"PeakRAM={_mb(res.peak_ram_bytes):.2f}MB"
            )
        else:
            print(
                f"  [{status}] {w.name:<22} | ops={res.completed_ops}/{res.total_ops} | "
                f"VRAM={_mb(w.vram_capacity_bytes):.2f}MB (WS={_mb(w.peak_unique_working_set_bytes):.2f}MB) | "
                f"PCIe={_mb(res.pcie_total_bytes):.2f}MB | HW={res.simulated_hw_time_ms:.2f}ms | "
                f"CPU={res.cpu_schedule_time_ms:.2f}ms | E2E={res.e2e_total_time_ms:.2f}ms | "
                f"PeakRAM={_mb(res.peak_ram_bytes):.2f}MB"
            )
        if res.error_message:
            print(f"         -> {res.error_message}")

    results_dir = _PROJECT_ROOT / "results"
    summary_path = _write_summary_markdown(
        results, baseline_results, workloads, args.solver, scale, split, results_dir
    )
    bar_path, curve_path = _save_plots(
        results, baseline_results, args.solver, scale, split, results_dir
    )
    print(f"\nSaved summary: {summary_path}")
    if curve_path is not None:
        print(f"Saved plots:   {bar_path}, {curve_path}")
    else:
        print(f"Saved plot:    {bar_path}")


if __name__ == "__main__":
    main()
