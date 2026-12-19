# Benchmark Summary (`solver=custom`, `split=train`, `scale=fast`)

## 1. Hardware Traffic, Timing & Memory Efficiency

| Workload | Status | VRAM Cap / Unique WS (MB) | PCIe H2D / D2H / Total (MB) | PCIe Reduction | Sim HW (ms) | CPU Sched (ms) | E2E Total (ms) | VRAM Write Amp | Peak RAM (MB) | RAM Compression |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fanout_thrash` | PASS (628/628) | 0.70 / 2.78 | 21.70 / 8.77 / 30.47 | 4.34x (+77.0%) | 14.78 | 22.34 | 37.12 | 2.701 | 2.50 | 2.72x (+63.2%) |
| `fragmentation_torture` | PASS (676/676) | 0.92 / 3.27 | 25.88 / 13.45 / 39.32 | 3.60x (+72.3%) | 12.21 | 18.14 | 30.35 | 1.700 | 3.00 | 2.11x (+52.5%) |
| `dag_splice_chaos` | PASS (438/438) | 0.77 / 2.94 | 24.88 / 5.21 / 30.08 | 4.34x (+77.0%) | 12.48 | 13.89 | 26.37 | 4.505 | 2.35 | 3.43x (+70.9%) |
| `nightmare_combo` | PASS (608/608) | 0.61 / 2.02 | 16.15 / 7.11 / 23.26 | 5.13x (+80.5%) | 10.66 | 16.85 | 27.51 | 2.499 | 1.82 | 3.32x (+69.9%) |

## 2. Core Operation Latency — Mean / P99.9 (microseconds)

| Workload | `append` | `fork` | `prune` | `rollback` | `patch` | `splice` | `execute_batch` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fanout_thrash` | 13.8 / 113.3 | 1.7 / 5.0 | 5.3 / 12.4 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 1287.2 / 1578.5 |
| `fragmentation_torture` | 13.0 / 90.0 | 1.7 / 4.1 | 6.3 / 12.3 | 0.0 / 0.0 | 15.3 / 93.5 | 0.0 / 0.0 | 873.3 / 946.6 |
| `dag_splice_chaos` | 12.0 / 68.8 | 1.7 / 3.8 | 4.9 / 9.4 | 3.5 / 6.5 | 15.4 / 48.3 | 1.6 / 10.3 | 912.1 / 1062.7 |
| `nightmare_combo` | 13.7 / 97.2 | 1.8 / 7.2 | 4.5 / 9.8 | 4.8 / 9.7 | 17.9 / 66.1 | 2.3 / 8.0 | 621.9 / 1125.6 |

## 4. Generated Plots

- `benchmark_comparison.png`: Training split comparison across PCIe traffic, E2E time, peak Host RAM, and VRAM write amplification.
- `traffic_and_ram_curves.png`: Training split cumulative PCIe traffic and Host RAM trajectories over operation steps.
