# Benchmark Summary (`solver=custom`, `split=test`, `scale=fast`)

## 1. Hardware Traffic, Timing & Memory Efficiency

> **Blind Evaluation Mode**: internal hidden test trace parameters (VRAM/working-set layout and step trajectories) are omitted.

| Hidden Case | Status | PCIe H2D / D2H / Total (MB) | PCIe Reduction | Sim HW (ms) | CPU Sched (ms) | E2E Total (ms) | VRAM Write Amp | Peak RAM (MB) | RAM Compression |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `hidden_eval_01` | PASS | 21.80 / 6.75 / 28.54 | 4.07x (+75.4%) | 9.78 | 12.54 | 22.32 | 3.279 | 2.50 | 2.51x (+60.1%) |
| `hidden_eval_02` | PASS | 20.65 / 6.11 / 26.76 | 5.63x (+82.2%) | 10.36 | 13.53 | 23.89 | 3.353 | 2.23 | 5.72x (+82.5%) |
| `hidden_eval_03` | PASS | 16.38 / 3.44 / 19.82 | 4.62x (+78.4%) | 5.47 | 7.98 | 13.45 | 0.869 | 2.00 | 4.63x (+78.4%) |
| `hidden_eval_04` | PASS | 19.04 / 7.70 / 26.74 | 4.78x (+79.1%) | 10.91 | 14.20 | 25.11 | 2.561 | 2.25 | 3.22x (+68.9%) |

## 2. Core Operation Latency — Mean / P99.9 (microseconds)

| Workload | `append` | `fork` | `prune` | `rollback` | `patch` | `splice` | `execute_batch` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `hidden_eval_01` | 13.1 / 71.9 | 1.5 / 3.7 | 4.6 / 8.1 | 0.0 / 0.0 | 13.5 / 64.9 | 2.4 / 9.4 | 819.1 / 964.0 |
| `hidden_eval_02` | 12.9 / 78.0 | 1.6 / 5.1 | 4.0 / 6.9 | 5.1 / 9.7 | 0.0 / 0.0 | 0.0 / 0.0 | 603.4 / 932.8 |
| `hidden_eval_03` | 11.1 / 44.9 | 1.6 / 3.0 | 0.0 / 0.0 | 3.6 / 7.7 | 21.3 / 76.3 | 1.4 / 6.4 | 613.8 / 707.6 |
| `hidden_eval_04` | 14.6 / 90.2 | 1.6 / 4.9 | 4.4 / 12.0 | 4.2 / 6.8 | 11.6 / 23.8 | 2.6 / 6.8 | 976.0 / 1246.3 |

## 4. Generated Plots

- `test_comparison.png`: Blind test aggregate comparison across PCIe traffic, E2E time, peak Host RAM, and VRAM write amplification.
