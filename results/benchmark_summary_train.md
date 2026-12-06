# Benchmark Summary (`solver=naive`, `split=train`, `scale=fast`)

## 1. Hardware Traffic, Timing & Memory Efficiency

| Workload | Status | VRAM Cap / Unique WS (MB) | PCIe H2D / D2H / Total (MB) | PCIe Reduction | Sim HW (ms) | CPU Sched (ms) | E2E Total (ms) | VRAM Write Amp | Peak RAM (MB) | RAM Compression |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fanout_thrash` | PASS (628/628) | 0.70 / 2.78 | 93.65 / 38.58 / 132.23 | 1.00x (baseline) | 97.32 | 17.24 | 114.55 | 0.000 | 6.79 | 1.00x (baseline) |
| `fragmentation_torture` | PASS (676/676) | 0.92 / 3.27 | 94.22 / 47.50 / 141.72 | 1.00x (baseline) | 72.11 | 13.57 | 85.68 | 0.000 | 6.32 | 1.00x (baseline) |
| `dag_splice_chaos` | PASS (438/438) | 0.77 / 2.94 | 102.14 / 28.55 / 130.69 | 1.00x (baseline) | 70.28 | 12.83 | 83.11 | 0.000 | 8.06 | 1.00x (baseline) |
| `nightmare_combo` | PASS (608/608) | 0.61 / 2.02 | 87.34 / 31.86 / 119.20 | 1.00x (baseline) | 72.74 | 11.05 | 83.79 | 0.000 | 6.03 | 1.00x (baseline) |

## 2. Core Operation Latency — Mean / P99.9 (microseconds)

| Workload | `append` | `fork` | `prune` | `rollback` | `patch` | `splice` | `execute_batch` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fanout_thrash` | 1.7 / 30.8 | 83.7 / 283.8 | 6.1 / 55.7 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 659.6 / 812.7 |
| `fragmentation_torture` | 1.8 / 18.5 | 79.0 / 314.5 | 5.9 / 12.3 | 0.0 / 0.0 | 2.3 / 16.7 | 0.0 / 0.0 | 554.7 / 697.4 |
| `dag_splice_chaos` | 1.5 / 9.1 | 67.1 / 121.9 | 4.6 / 7.1 | 2.4 / 3.9 | 1.8 / 13.2 | 14.9 / 48.4 | 698.2 / 885.7 |
| `nightmare_combo` | 1.8 / 52.2 | 43.5 / 70.6 | 2.3 / 4.8 | 2.6 / 7.7 | 1.7 / 3.0 | 13.4 / 32.6 | 342.8 / 671.7 |

## 4. Generated Plots

- `benchmark_comparison.png`: Training split comparison across PCIe traffic, E2E time, peak Host RAM, and VRAM write amplification.
- `traffic_and_ram_curves.png`: Training split cumulative PCIe traffic and Host RAM trajectories over operation steps.
