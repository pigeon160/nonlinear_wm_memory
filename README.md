# nonlinear_wm_memory

## 1. 项目说明

这是一个在学习交互式视频世界模型（如 Self-Forcing 的 Rolling KV Cache）时，顺手搭建并折腾的**个人仿真练手项目**。项目在纯 Python 仿真环境里模拟了一个简化但受限的存储与调度场景：**双层异构存储**（容量受限的一维连续字节池 VRAM + 大容量句柄式 Host RAM，二者经由带固定 15 us 启动延迟与 32 GB/s 带宽的 PCIe 通道换页）、**1x-16x 变长 `KVChunk`**，以及多分支**非线性 DAG 时间线操作**（`fork`、`rollback`、`patch_chunk`、`splice`、`execute_batch`），要求在单条分支放得下 VRAM 时保证零 OOM、写隔离与精确字节一致。它**不是**生产级推理引擎，也不是论文原型，主要用来练习内存管理、批处理调度与离线算法蒸馏的思路验证；完整的探索与踩坑过程记录在 [SOLUTION_LOG.md](SOLUTION_LOG.md)。

---

## 2. 实现思路简述

仓库内保留了 4 套可互相印证的求解器实现，各自定位如下：

1. **朴素基线（`Naive`，[src/baseline_naive.py](src/baseline_naive.py)）**：
   每条分支在 Host RAM 中维护完全独立的深拷贝；`execute_batch` 时按原顺序把每条分支从 VRAM 偏移 0 顺序流式 `pcie_h2d` 搬入，不做跨分支共享与复用。
2. **经典启发式强基线（`Strong`，[src/baseline_strong.py](src/baseline_strong.py)）**：
   采用常见系统启发式组合：引用计数 DAG 共享 + 贪心最近邻按共享字节数重排批内分支 + Belady 最远下一次使用淘汰 + 懒备份（首次换出才 D2H）+ First-Fit 分配与全量左紧缩兜底。
3. **神经蒸馏探索版（`solver_v2`，[my_solver_backup/solver_v2.py](my_solver_backup/solver_v2.py)）——主力探索方案**：
   将问题按四层拆解，沿“离线精确/近优 Oracle → 轻量结构化 Transformer 蒸馏”路线展开：
   - **子问题 A（逻辑时间线与延迟回收）**：为每个 `KVChunk` 维护引用计数，所有窗口编辑与增减计数结束后再统一回收归零块，避免自剪接中的“先减后加误释放”。
   - **子问题 B（新块落地与按需懒备份）**：每个块至多进一次 Host RAM；按微秒期望 PCIe 收益比较新块与桌面待踢块，无备份且仍存活的块仅在被迫离开 VRAM 时才现场 `pcie_d2h`。
   - **子问题 C（批处理调度 + 离线蒸馏）**：先用 2-opt 模拟退火（以当前 VRAM 驻留集合为虚拟起点）求分支间共享块数的最长哈密尔顿路径；再把固定顺序下的跨步留存建为带点容量约束的区间选择问题，用 C++17 扫描线状压 DP（[experiments/c1_scanline_dp.cpp](experiments/c1_scanline_dp.cpp)）生成离线最优解与边际/共现统计，蒸馏出 `StructC1Transformer`（`experiments/c1_distill_warm_struct.pt`）；对无 RAM 备份块的“全程锁定省 D2H”问题，用 Chow-Liu Tree BMDA（[experiments/c2_bmda_oracle.py](experiments/c2_bmda_oracle.py)）生成离线精英解并蒸馏出 `JointStructTransformer`（`experiments/c2_joint_1200.pt`），线上配合单次阈值校验兜底。
   - **子问题 D（连续字节分配与局部紧缩）**：按真实 `nbytes` 从左往右 First-Fit 紧贴摆放；当外部碎片导致放不下时，用滑动窗口寻找包含足够空闲且内部已占字节最少的区间做局部 `vram_memmove` 紧缩，兼顾零 OOM 与写放大。
4. **纯 Python 确定性启发式对照版（`custom`，[src/solver_template.py](src/solver_template.py)）**：
   作为对照实现的纯 Python 确定性版本（当前 `src/benchmark.py --solver custom` 与 `tests/conftest.py` 直接导入该文件）：包含 `append/patch` 预释放 dying chunk、基于精确 PCIe 耗时（含 15 us 启动延迟）的重叠矩阵 + 贪心/确定性 2-opt 排序、统一前瞻时空密度淘汰、Best-Fit Decreasing 分配与滑窗局部最小拷贝紧缩。

---

## 3. 实测结果（`fast` 规模）

以下数据均在同一台机器、同一套 `.venv`（CPU PyTorch）下实测得到，所有 4 套方案在 `train/fast` 与 `test/fast` 全部用例上均 **PASS**（字节级校验通过）。其中 `custom`（`src/solver_template.py`）的完整明细与图表已同步刷新至 [results/benchmark_summary_train.md](results/benchmark_summary_train.md) 和 [results/benchmark_summary_test.md](results/benchmark_summary_test.md)。

### 3.1 训练集 `train / fast` 四方案对照

| 场景 | 方案 | PCIe 总流量 (MB) | `Sim HW` (ms) | `CPU Sched` (ms) | `E2E Total` (ms) | VRAM Write Amp | Peak RAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fanout_thrash` | `Naive` | 132.23 | 97.32 | 11.57 | 108.89 | 0.000 | 6.79 |
| | `Strong` | 30.89 | 20.94 | 25.48 | 46.42 | 10.918 | 2.57 |
| | `solver_v2` (神经蒸馏) | **30.43** | 14.85 | 217.77 | 232.62 | 3.266 | 2.52 |
| | `custom` (纯 Py 启发式) | 30.47 | **14.78** | **22.34** | **37.12** | **2.701** | **2.50** |
| `fragmentation_torture` | `Naive` | 141.72 | 72.11 | 10.49 | 82.60 | 0.000 | 6.32 |
| | `Strong` | 40.34 | 21.29 | 27.11 | 48.40 | 8.522 | 3.10 |
| | `solver_v2` (神经蒸馏) | **39.08** | 12.73 | 230.90 | 243.63 | 2.150 | **2.95** |
| | `custom` (纯 Py 启发式) | 39.32 | **12.21** | **18.14** | **30.35** | **1.700** | 3.00 |
| `dag_splice_chaos` | `Naive` | 130.69 | 70.28 | 10.67 | 80.95 | 0.000 | 8.06 |
| | `Strong` | **29.20** | 15.83 | 22.52 | 38.36 | 20.411 | 2.59 |
| | `solver_v2` (神经蒸馏) | 29.68 | 13.15 | 100.80 | 113.95 | **4.377** | 2.41 |
| | `custom` (纯 Py 启发式) | 30.08 | **12.48** | **13.89** | **26.37** | 4.505 | **2.35** |
| `nightmare_combo` | `Naive` | 119.20 | 72.74 | 9.51 | 82.26 | 0.000 | 6.03 |
| | `Strong` | **22.09** | 14.19 | 18.22 | 32.40 | 10.090 | 1.86 |
| | `solver_v2` (神经蒸馏) | 23.00 | 11.27 | 93.46 | 104.73 | **2.491** | **1.82** |
| | `custom` (纯 Py 启发式) | 23.26 | **10.66** | **16.85** | **27.51** | 2.499 | **1.82** |

### 3.2 盲测集 `test / fast` 四方案对照

| 隐藏用例 | 方案 | PCIe 总流量 (MB) | `Sim HW` (ms) | `CPU Sched` (ms) | `E2E Total` (ms) | VRAM Write Amp | Peak RAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hidden_eval_01` | `Naive` | 116.18 | 56.46 | 12.30 | 68.76 | 0.000 | 6.26 |
| | `Strong` | 28.01 | 14.60 | 17.82 | 32.42 | 13.267 | 2.59 |
| | `solver_v2` (神经蒸馏) | **27.91** | 11.13 | 117.84 | 128.97 | 3.502 | 2.60 |
| | `custom` (纯 Py 启发式) | 28.54 | **9.78** | **12.54** | **22.32** | **3.279** | **2.50** |
| `hidden_eval_02` | `Naive` | 150.55 | 68.97 | 17.17 | 86.13 | 0.000 | 12.75 |
| | `Strong` | 26.36 | 14.86 | 21.40 | 36.26 | 15.233 | 2.39 |
| | `solver_v2` (神经蒸馏) | **26.22** | 10.54 | 104.53 | 115.07 | 4.149 | 2.39 |
| | `custom` (纯 Py 启发式) | 26.76 | **10.36** | **13.53** | **23.89** | **3.353** | **2.23** |
| `hidden_eval_03` | `Naive` | 91.55 | 42.47 | 7.24 | 49.70 | 0.000 | 9.25 |
| | `Strong` | 20.25 | 9.24 | 9.53 | 18.78 | 8.708 | 2.25 |
| | `solver_v2` (神经蒸馏) | **19.41** | 5.68 | 54.84 | 60.52 | 1.018 | **2.00** |
| | `custom` (纯 Py 启发式) | 19.82 | **5.47** | **7.98** | **13.45** | **0.869** | **2.00** |
| `hidden_eval_04` | `Naive` | 127.72 | 77.45 | 10.89 | 88.34 | 0.000 | 7.25 |
| | `Strong` | 27.01 | 15.53 | 22.39 | 37.92 | 9.409 | 2.40 |
| | `solver_v2` (神经蒸馏) | **26.21** | 11.51 | 81.69 | 93.20 | **2.482** | 2.27 |
| | `custom` (纯 Py 启发式) | 26.74 | **10.91** | **14.20** | **25.11** | 2.561 | **2.25** |

![Training Split Comparison](results/benchmark_comparison.png)
![Training Split Trajectories](results/traffic_and_ram_curves.png)
![Test Split Comparison](results/test_comparison.png)

---

## 4. 不足与复盘

1. **CPU 关键路径开销反噬端到端耗时（Amdahl 定律教训）**：
   `solver_v2` 在硬件侧确实抓住了 15 us PCIe 固定启动延迟，并用滑窗局部紧缩把 `VRAM Write Amp` 从 `Strong` 的 `8.5~20.4` 压到 `1.0~4.4`，`Sim HW` 也比 `Strong` 稳定少 25%-40%。但每次 `execute_batch` 在 CPU 侧跑两段 PyTorch Transformer 前向与张量构造累计花费 `55~231 ms`，远远盖过省下的 `3~8 ms` 模拟 PCIe 时间，导致端到端 `E2E Total` 反而比 `Strong` 和 `custom` 慢了 3-8 倍（甚至比不做复用的 `Naive` 还慢）。调度器本身如果落在同步关键路径上，算得再准也无法回本。
2. **学习型调度 vs 解析启发式的奥卡姆剃刀反思**：
   前期投入大量精力写了 C++17 扫描线 DP 与 BMDA 离线搜索器，并蒸馏出两个约 23 万参数的 Transformer；结果在同一套仿真尺度下，纯 Python 的 `src/solver_template.py` 仅靠“精确 PCIe 耗时重叠矩阵 + 确定性 2-opt + 前瞻时空密度公式 + Best-Fit Decreasing”，就在 `Sim HW` 上追平甚至小幅反超 `solver_v2`，同时把 `CPU Sched` 压到 `8~22 ms`。这说明在当前 KB 级小块仿真尺度下，解析启发式就已经很接近收益上限；只有在单块达到真实视频几十 MB 量级、或者能把重型调度器异步放到后台线程/GPU 计算流后面隐藏延迟时，学习型调度才可能体现出净收益。
3. **离线蒸馏中的分布偏移（OOD）踩坑**：
   早期 C1 蒸馏模型只在“空桌面冷启动”合成数据上训练，验证集精确最优率能到 `94.1%`，但一放到“初始桌面非空”的暖启动测试集，精确最优率立刻掉到 `87.6%`。后来通过在 Oracle 中补齐暖启动样本（将初始驻留块映射为前缀区间），并在注意力里加入 `Structural Attention Bias` 与瓶颈比值特征，才把暖启动精确最优率拉回 `94.1%`（详见 `SOLUTION_LOG.md` 第 5.1 节）。离线合成分布与线上真实状态分布之间的微小差异，很容易在闭环调度里被放大。
4. **纯仿真层的局限边界**：
   当前的 [src/hardware.py](src/hardware.py) 只是一个单线程 Python `bytearray` 同步模拟器，用线性公式估算 PCIe 和 HBM 耗时，既没有建模真实 GPU 的 Pinned Memory、双通道 DMA 与 CUDA Stream 异步拷贝重叠，也没有采用 PagedAttention 类的算子级非连续页表访存（强制要求单块物理连续）。此外，[src/video_model_hook.py](src/video_model_hook.py) 目前只是一个用随机张量串起接口的虚拟演示，尚未接入真实视频世界模型，也未处理非线性 `rollback / splice / patch` 场景下 RoPE 位置编码重算与注意力语义一致性问题。

---

## 5. 运行方式

```bash
# 1. 创建虚拟环境并安装依赖（若只需跑纯 Python 求解器，可只装 matplotlib/numpy/pytest）
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. 运行单元与契约测试（默认测试 naive，--solver custom 测试 src/solver_template.py）
.venv/bin/pytest -v --solver custom tests/test_framework.py

# 3. 运行基准评测并刷新 results/ 报告与图表
# --solver 可选: naive | strong | custom
# --split  可选: train | test
# --scale  可选: fast | heavy
.venv/bin/python src/benchmark.py --solver custom --split train --scale fast
.venv/bin/python src/benchmark.py --solver custom --split test --scale fast
```
