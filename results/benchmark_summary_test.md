# Benchmark Summary (`solver=naive`, `split=test`, `scale=fast`)

## 1. Hardware Traffic, Timing & Memory Efficiency

> **Blind Evaluation Mode**: internal hidden test trace parameters (VRAM/working-set layout and step trajectories) are omitted.

| Hidden Case | Status | PCIe H2D / D2H / Total (MB) | PCIe Reduction | Sim HW (ms) | CPU Sched (ms) | E2E Total (ms) | VRAM Write Amp | Peak RAM (MB) | RAM Compression |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `hidden_eval_01` | PASS | 84.69 / 31.48 / 116.18 | 1.00x (baseline) | 56.46 | 12.06 | 68.52 | 0.000 | 6.26 | 1.00x (baseline) |
| `hidden_eval_02` | PASS | 120.93 / 29.62 / 150.55 | 1.00x (baseline) | 68.97 | 17.55 | 86.52 | 0.000 | 12.75 | 1.00x (baseline) |
| `hidden_eval_03` | PASS | 71.08 / 20.47 / 91.55 | 1.00x (baseline) | 42.47 | 8.40 | 50.86 | 0.000 | 9.25 | 1.00x (baseline) |
| `hidden_eval_04` | PASS | 91.55 / 36.17 / 127.72 | 1.00x (baseline) | 77.45 | 12.95 | 90.39 | 0.000 | 7.25 | 1.00x (baseline) |

## 2. Core Operation Latency — Mean / P99.9 (microseconds)

| Workload | `append` | `fork` | `prune` | `rollback` | `patch` | `splice` | `execute_batch` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `hidden_eval_01` | 1.7 / 5.2 | 97.4 / 245.8 | 3.4 / 7.0 | 0.0 / 0.0 | 1.7 / 6.6 | 15.4 / 57.4 | 537.9 / 597.1 |
| `hidden_eval_02` | 1.4 / 7.1 | 143.5 / 451.6 | 3.2 / 5.9 | 3.4 / 8.0 | 0.0 / 0.0 | 0.0 / 0.0 | 664.7 / 1060.5 |
| `hidden_eval_03` | 1.8 / 5.2 | 89.8 / 98.8 | 0.0 / 0.0 | 3.6 / 15.0 | 2.2 / 4.0 | 16.0 / 62.9 | 512.0 / 569.6 |
| `hidden_eval_04` | 1.6 / 15.0 | 57.9 / 108.8 | 3.7 / 8.1 | 2.8 / 4.4 | 2.6 / 5.0 | 20.4 / 37.9 | 749.7 / 899.9 |

## 4. Generated Plots

- `test_comparison.png`: Blind test aggregate comparison across PCIe traffic, E2E time, peak Host RAM, and VRAM write amplification.
