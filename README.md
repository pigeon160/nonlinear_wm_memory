# nonlinear_wm_memory

## 简介

学习交互式视频世界模型（Rolling KV Cache）时，借助 AI 协作搭建的一个本地模拟练习项目，用来直观理解多分支时间线（分叉、回档、改写、剪接）以及双层显存/内存换页、变长块碎片整理等问题。项目目前为纯本地模拟，未接入真实视频模型。

## 主要做了什么

- **时间线状态与按需换页**：在多分支共享与自剪接下用延迟引用计数做精确回收；显存和内存之间采用按需懒备份（每块最多写回内存一次），按微秒期望传输代价决定新块留在显存还是直接进内存。
- **批处理重排与小模型蒸馏尝试**：在 `execute_batch` 中先用 2-opt 模拟退火按分支共享块数重排顺序，再将跨步留存与无备份块锁定分别用 C++17 扫描线 DP 和 BMDA 离线算出参考解，蒸馏为两个轻量 Transformer（并补做暖启动数据缓解冷暖启动分布偏移），保留在 `my_solver_backup/solver_v2.py`。
- **变长块连续分配与局部紧缩**：针对 1x-16x 变长块碎片，在放不下时用滑动窗口找搬移字节最少的局部区间紧缩，既避免 OOM，也把显存内部写放大从全量左紧缩的 12x 左右压到 3x 以内。
- **纯 Python 规则版对照**：对照实现了不跑神经网络的纯 Python 启发式版本（`src/solver_template.py`，结合 PCIe 耗时重叠矩阵、前瞻淘汰和 Best-Fit Decreasing），用来和蒸馏版直接对比硬件收益与 CPU 调度开销。

更详细的思路演进与实验记录见 [SOLUTION_LOG.md](SOLUTION_LOG.md)。

## 主要文件

- `src/hardware.py`、`src/interfaces.py`：基于 Python `bytearray` 和 `dict` 实现的双层显存/内存模拟器与基础接口，按线性公式估算传输和读写耗时。
- `src/baseline_naive.py`、`src/baseline_strong.py`：两个用于对照的基础实现（独立副本朴素版、引用计数与常见启发式版）。
- `src/solver_template.py`：纯 Python 启发式实现（`pytest` 与 `benchmark.py --solver custom` 默认入口）；`my_solver_backup/solver_v2.py` 保留了此前尝试的 PyTorch 小模型蒸馏版本。
- `src/workloads.py`、`src/verifier.py`、`src/benchmark.py`：合成测试场景、逐字节正确性校验脚本以及统计出图脚本。
- `src/video_model_hook.py`：使用随机张量演示接口调用的示例脚本，未连接真实模型。

## 运行方式

```bash
# 运行单元测试（--solver 可选 naive 或 custom）
.venv/bin/pytest -v --solver custom tests/test_framework.py

# 运行模拟测试（--solver 可选 naive / strong / custom；--split 可选 train / test；--scale 可选 fast / heavy）
.venv/bin/python src/benchmark.py --solver custom --split train --scale fast
```

## 实测对比（`fast` 规模，4 场景均值）

以下为同一环境下 4 套实现全部通过逐字节校验后的均值对比（单场景明细见 [results/benchmark_summary_train.md](results/benchmark_summary_train.md) 与 [results/benchmark_summary_test.md](results/benchmark_summary_test.md)）：

| 数据集 | 方案 | PCIe 总流量 (MB) | 模拟硬件耗时 (ms) | CPU 调度耗时 (ms) | 总耗时 E2E (ms) | VRAM 写放大 | 峰值 RAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train / fast` | `Naive` | 130.96 | 78.11 | 10.56 | 88.68 | 0.00 | 6.80 |
| | `Strong` | 30.63 | 18.06 | 23.33 | 41.40 | 12.49 | 2.53 |
| | `solver_v2` (小模型蒸馏) | 30.55 | 13.00 | 160.73 | 173.73 | 3.07 | 2.43 |
| | `custom` (纯 Py 启发式) | 30.78 | 12.53 | 17.81 | 30.34 | 2.85 | 2.42 |
| `test / fast` | `Naive` | 121.50 | 61.34 | 11.90 | 73.23 | 0.00 | 8.88 |
| | `Strong` | 25.41 | 13.56 | 17.79 | 31.35 | 11.65 | 2.41 |
| | `solver_v2` (小模型蒸馏) | 24.94 | 9.72 | 89.73 | 99.44 | 2.79 | 2.32 |
| | `custom` (纯 Py 启发式) | 25.47 | 9.13 | 12.06 | 21.19 | 2.52 | 2.25 |

![train 对比图](results/benchmark_comparison.png)
![train 累计流量与内存曲线](results/traffic_and_ram_curves.png)
![test 对比图](results/test_comparison.png)

## 不足与反思

1. **CPU 调度开销盖过硬件收益（分析与侧重失误）**：前期设计时产生了认知偏差，误以为算法复杂度更重要，没有充分考虑调度器自身的运行时间。`solver_v2` 在模拟硬件耗时和写放大上确实压过了 `Strong`，但在 CPU 上跑两段 PyTorch 小模型前向花了 90-161 ms，远超省下的几毫秒模拟传输时间，总耗时反而比 `Naive` 还慢。调度器只要落在同步主路径上，自身开销就必须压得极低。
2. **当前尺度下小模型不如简单规则划算**：前期花了不少精力写 C++ DP、BMDA 并蒸馏出两个约 23 万参数的 Transformer，结果在当前 KB 级小块模拟下，纯 Python 的 `src/solver_template.py` 只靠 PCIe 耗时重叠矩阵、前瞻淘汰和 Best-Fit 规则，就能在模拟硬件耗时上追平甚至略微反超，同时 CPU 耗时低得多。除非单块达到真实视频几十 MB 量级、或调度能异步隐藏在 GPU 计算后面，否则重型调度很难回本。
3. **离线蒸馏的分布偏移踩坑**：早期模型只在“初始空显存”的合成数据上训练，放到“显存里已有残留块”的暖启动场景时，精确最优率从 94.1% 掉到 87.6%；后来补了暖启动数据并加上结构注意力偏置才拉回 94.1%。离线合成分布和线上闭环状态之间的细微差异很容易被放大。
4. **纯模拟层离真实推理还很远**：`src/hardware.py` 只是单线程同步的 Python 字节数组，没有建模真实 GPU 的 Pinned Memory、CUDA Stream 异步拷贝重叠，也没有做 PagedAttention 类非连续分页访存；`src/video_model_hook.py` 也只是用随机张量走通接口的演示，尚未接入真实视频模型，也没处理回档或剪接后的位置编码（RoPE）一致性问题。

## 致谢

感谢 Gemini 在本项目的思路讨论、模拟环境搭建、实验验证与仓库整理过程中提供的协作帮助。
