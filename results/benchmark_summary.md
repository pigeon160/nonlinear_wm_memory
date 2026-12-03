# Benchmark Summary (`solver=naive`, `scale=fast`)

## 1. Hardware Traffic, Timing & Memory Efficiency

| Workload | Status | VRAM Cap / Unique WS (MB) | PCIe H2D / D2H / Total (MB) | PCIe Reduction | Sim HW Time (ms) | CPU Sched (ms) | VRAM Write Amp | Peak RAM (MB) | RAM Compression |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fanout_thrash` | PASS (628/628) | 0.70 / 2.78 | 93.65 / 38.58 / 132.23 | 1.00x (baseline) | 97.32 | 14.92 | 0.000 | 6.79 | 1.00x (baseline) |
| `fragmentation_torture` | PASS (676/676) | 0.92 / 3.27 | 94.22 / 47.50 / 141.72 | 1.00x (baseline) | 72.11 | 12.12 | 0.000 | 6.32 | 1.00x (baseline) |
| `dag_splice_chaos` | PASS (438/438) | 0.77 / 2.94 | 102.14 / 28.55 / 130.69 | 1.00x (baseline) | 70.28 | 13.86 | 0.000 | 8.06 | 1.00x (baseline) |
| `nightmare_combo` | PASS (608/608) | 0.61 / 2.02 | 87.34 / 31.86 / 119.20 | 1.00x (baseline) | 72.74 | 11.42 | 0.000 | 6.03 | 1.00x (baseline) |

## 2. Core Operation Latency — Mean / P99.9 (microseconds)

| Workload | `append` | `fork` | `prune` | `rollback` | `patch` | `splice` | `execute_batch` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fanout_thrash` | 1.6 / 20.1 | 67.1 / 192.0 | 4.5 / 27.4 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 614.9 / 672.4 |
| `fragmentation_torture` | 1.6 / 7.5 | 71.2 / 246.8 | 3.3 / 6.6 | 0.0 / 0.0 | 1.8 / 12.2 | 0.0 / 0.0 | 506.6 / 664.8 |
| `dag_splice_chaos` | 1.3 / 8.3 | 80.9 / 229.4 | 5.9 / 10.0 | 2.8 / 6.6 | 2.0 / 16.0 | 17.3 / 155.2 | 684.1 / 804.3 |
| `nightmare_combo` | 1.4 / 16.6 | 42.1 / 99.5 | 3.0 / 6.8 | 2.6 / 7.3 | 1.5 / 2.6 | 13.3 / 29.2 | 366.9 / 627.2 |

## 4. Generated Plots

- `benchmark_comparison.png`: PCIe total traffic, simulated hardware stall time, peak Host RAM, and VRAM write amplification across workloads.
- `traffic_and_ram_curves.png`: Cumulative PCIe traffic and Host RAM trajectories over operation steps.
