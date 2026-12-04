# Benchmark Summary (`solver=naive`, `scale=fast`)

## 1. Hardware Traffic, Timing & Memory Efficiency

| Workload | Status | VRAM Cap / Unique WS (MB) | PCIe H2D / D2H / Total (MB) | PCIe Reduction | Sim HW (ms) | CPU Sched (ms) | E2E Total (ms) | VRAM Write Amp | Peak RAM (MB) | RAM Compression |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fanout_thrash` | PASS (628/628) | 0.70 / 2.78 | 93.65 / 38.58 / 132.23 | 1.00x (baseline) | 97.32 | 20.22 | 117.54 | 0.000 | 6.79 | 1.00x (baseline) |
| `fragmentation_torture` | PASS (676/676) | 0.92 / 3.27 | 94.22 / 47.50 / 141.72 | 1.00x (baseline) | 72.11 | 15.57 | 87.68 | 0.000 | 6.32 | 1.00x (baseline) |
| `dag_splice_chaos` | PASS (438/438) | 0.77 / 2.94 | 102.14 / 28.55 / 130.69 | 1.00x (baseline) | 70.28 | 17.75 | 88.04 | 0.000 | 8.06 | 1.00x (baseline) |
| `nightmare_combo` | PASS (608/608) | 0.61 / 2.02 | 87.34 / 31.86 / 119.20 | 1.00x (baseline) | 72.74 | 13.45 | 86.19 | 0.000 | 6.03 | 1.00x (baseline) |

## 2. Core Operation Latency — Mean / P99.9 (microseconds)

| Workload | `append` | `fork` | `prune` | `rollback` | `patch` | `splice` | `execute_batch` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fanout_thrash` | 2.0 / 19.6 | 93.3 / 409.4 | 6.4 / 55.6 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 816.8 / 973.9 |
| `fragmentation_torture` | 2.9 / 15.9 | 81.8 / 188.5 | 4.4 / 8.3 | 0.0 / 0.0 | 2.8 / 19.4 | 0.0 / 0.0 | 655.3 / 840.5 |
| `dag_splice_chaos` | 3.1 / 49.3 | 128.3 / 333.4 | 6.6 / 11.5 | 3.4 / 7.0 | 2.4 / 13.2 | 17.6 / 53.4 | 895.4 / 1022.0 |
| `nightmare_combo` | 1.4 / 8.1 | 51.1 / 152.9 | 3.1 / 8.0 | 3.7 / 9.0 | 2.8 / 6.1 | 13.0 / 26.9 | 441.9 / 885.8 |

## 4. Generated Plots

- `benchmark_comparison.png`: PCIe total traffic, simulated hardware stall time, peak Host RAM, and VRAM write amplification across workloads.
- `traffic_and_ram_curves.png`: Cumulative PCIe traffic and Host RAM trajectories over operation steps.
