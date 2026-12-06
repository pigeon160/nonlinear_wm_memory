# 我的行动清单（TODO）

> **不知道怎么开始？按下面 5 步从上往下打勾即可。**
> 整个项目你只需要重点关注 4 个文件：
> - 看懂硬件动作：[src/hardware.py](src/hardware.py)
> - 看懂接口规矩：[src/interfaces.py](src/interfaces.py)
> - 看懂最笨但能跑通的参照物：[src/baseline_naive.py](src/baseline_naive.py)
> - 动手写你的解法：[src/solver_template.py](src/solver_template.py)

---

## 第 1 步：花 10 分钟看懂规则与朴素基线

- [ ] 精读 [README.md](README.md) 第 1~2 节，重点把那个 **8 步完整操作示例**（含 `patch_chunk`、`splice` 跨分支/自剪接、`rollback`、`execute_batch`）走通。
- [ ] 通读 [src/hardware.py](src/hardware.py)（不到 180 行）：搞清楚 6 个硬件原语各自接受什么参数、什么情况会抛越界/句柄异常、以及 PCIe 流量与硬件耗时是怎么算出来的。
- [ ] 通读 [src/baseline_naive.py](src/baseline_naive.py)（约 150 行）：
  - 看它是怎么在完全不碰 `chunk._payload` 的前提下完成所有接口的；
  - 直观感受它为什么会跑出 `120~140 MB` PCIe 流量、`70~97 ms` 模拟硬件停顿和 `6~8 MB` Host RAM 峰值。
- [ ] （可选）如果你希望用 AI Agent 辅助分析数据或检验思路，请先将 [AI_ASSISTANT_PROMPT.md](AI_ASSISTANT_PROMPT.md) 中的提示词发给 AI，确保其进入“防剧透陪跑模式”且严禁查看隐藏测试集。
- [ ] 运行训练集数据分析工具与朴素基线评测，先摸清**训练集（`train`）**的块大小分布、操作比例与工作集倍数：
  ```bash
  nonlinear_wm_memory/.venv/bin/python nonlinear_wm_memory/src/inspect_train.py --scale fast
  nonlinear_wm_memory/.venv/bin/pytest -v nonlinear_wm_memory/tests/test_framework.py
  nonlinear_wm_memory/.venv/bin/python nonlinear_wm_memory/src/benchmark.py --solver naive --split train --scale fast
  ```

---

## 第 2 步：动笔前，在草稿纸上想透 5 个核心问题

不要急着直接敲代码，先把下面 5 个问题在纸上画清楚（你的设计要同时回答它们）：

- [ ] **问题 1（数据份数与 Host RAM 压缩）**：
  当多条分支通过 `fork` 或 `splice` 共享相同历史块时，怎样避免把同一份字节在 Host RAM 和 VRAM 里重复存很多份，把 `peak_ram_bytes` 压下来？
- [ ] **问题 2（非线性 DAG 隔离与回收）**：
  当存在 `fork`、`rollback`、变尺寸 `patch_chunk`、跨分支 `splice` 以及 `dst == src` 自剪接时：
  - 怎么保证改写一条分支的某个位置绝不影响其它分支（甚至不影响同一分支里重复出现的其它位置）？
  - 怎么准确判断一块数据已经“彻底没有任何活跃分支还需要它”，并在 `prune`/`rollback`/`patch`/滑窗淘汰时立刻释放？
- [ ] **问题 3（双层换页与 `execute_batch` 调度）**：
  所有活跃分支合起来是 VRAM 的 3~5 倍，根本装不下：
  - 新块进来时放在 VRAM 还是 Host RAM？VRAM 满时该把谁请出去？
  - `execute_batch(branch_ids, consumer_fn)` 允许你**任意重排消费顺序**，怎么排顺序才能让已经在 VRAM 桌面上的数据被后面要跑的分支反复复用，把 PCIe H2D/D2H 流量砍到最低？
- [ ] **问题 4（变长连续字节 VRAM 与碎片处理）**：
  块大小在 `1x ~ 16x` 之间剧烈波动，桌面是一维连续字节 `[0, vram_capacity_bytes)`：
  - 怎么给新进来的变长块找空闲偏移位置？
  - 当总空闲字节够大、但被碎裂成很多小空洞导致一块大块放不进去时，怎么保证**单分支必可装入（零 OOM）**，同时尽量压低 `vram_internal_copy_bytes`（写放大）？
- [ ] **问题 5（CPU 调度开销）**：
  确保你的元数据维护与调度逻辑足够轻快，避免为了省一点 PCIe 流量而把 `cpu_schedule_time_ms` 或 P99.9 延迟拖垮。

---

## 第 3 步：在 `solver_template.py` 实现 v1 并打绿全套单测

- [ ] 打开 [src/solver_template.py](src/solver_template.py)，实现 `MyNonlinearMemoryManager` 的全部 9 个方法（`__init__`、`init_root`、`append_chunk`、`fork`、`prune`、`rollback`、`patch_chunk`、`splice`、`execute_batch`、`get_stats`）。
- [ ] 运行自定义求解器全套单元测试：
  ```bash
  nonlinear_wm_memory/.venv/bin/pytest -v --solver custom nonlinear_wm_memory/tests/test_framework.py
  ```
- [ ] **通关标准**：全部测试通过（8 PASSED + 1 SKIPPED）。如果某个用例挂了，对照下表直接定位：

| 挂掉的测试用例 | 重点排查方向 |
| :--- | :--- |
| `test_sliding_window_and_consecutive_rollback` | 滑窗长度截断、连续 `rollback` 后 `current_step` / `earliest_step` 更新、或回滚后重新 `append` 的步数复用 |
| `test_patch_chunk_variable_sizes_and_isolation` | 变大/变小 `patch_chunk` 后的字节长度更新、越界 `ValueError` 检查、或误污染父/兄弟分支 |
| `test_splice_cross_branch_and_self_splice_isolation` | `dst == src` 自剪接是否在修改前做了快照、拼接超 `window_size` 时的头部淘汰、或剪接后对重复块局部 `patch` 串味 |
| `test_tight_vram_zero_oom_batch_execution_and_reclamation` | 5x 超卖 VRAM 下的批处理换出/搬入是否越界覆盖正在使用的切片，或全量 `prune` 后是否有未释放的 `ram_handle` |
| `test_all_adversarial_workloads_fast_scale` | 看报错中的 `Step xxx`、具体分支与字节偏移：通常是碎片整理覆盖了活跃切片、误释放了仍被共享的块，或 `execute_batch` 漏/重调用了 `consumer_fn` |

---

## 第 4 步：在训练集调优，最后在隐藏测试集盲测验收

单测全绿后，先在**训练集（`--split train`）**上反复调优，切忌针对单个随机种子硬编码；等方案定型后，再用**隐藏测试集（`--split test`）**检验真实泛化能力：

- [ ] 在训练集上跑 `fast` 与 `heavy` 规模基准评测：
  ```bash
  nonlinear_wm_memory/.venv/bin/python nonlinear_wm_memory/src/benchmark.py --solver custom --split train --scale fast
  nonlinear_wm_memory/.venv/bin/python nonlinear_wm_memory/src/benchmark.py --solver custom --split train --scale heavy
  ```
- [ ] 方案定型后，在隐藏盲测集上运行最终验收（结果输出至 `results/benchmark_summary_test.md` 与 `results/test_comparison.png`）：
  ```bash
  nonlinear_wm_memory/.venv/bin/python nonlinear_wm_memory/src/benchmark.py --solver custom --split test --scale fast
  nonlinear_wm_memory/.venv/bin/python nonlinear_wm_memory/src/benchmark.py --solver custom --split test --scale heavy
  ```
- [ ] 打开 [results/benchmark_summary.md](results/benchmark_summary.md)、[results/benchmark_comparison.png](results/benchmark_comparison.png) 与 [results/traffic_and_ram_curves.png](results/traffic_and_ram_curves.png)，记录每轮迭代数据：

| 迭代版本 | `fanout_thrash` PCIe / HW时间 | `fragmentation_torture` PCIe / 写放大 | `dag_splice_chaos` PCIe / PeakRAM | `nightmare_combo` PCIe / HW时间 | CPU 调度总耗时 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Naive Baseline (`fast`) | 132.23 MB / 97.32 ms | 141.72 MB / 0.000 | 130.69 MB / 8.06 MB | 119.20 MB / 72.74 ms | 11~15 ms |
| Custom v1 (`fast`) | | | | | |
| Custom v2 (`fast`) | | | | | |
| Custom Final (`heavy`) | | | | | |

- [ ] 观察 4 个场景各自的短板（例如 `fanout_thrash` 看批内调度与换页、`fragmentation_torture` 看写放大与碎片、`dag_splice_chaos` 看 RAM 压缩比、`nightmare_combo` 看综合极限），有针对性地迭代优化。

---

## 第 5 步：接入虚拟与真实视频世界模型

- [ ] 打开 [src/video_model_hook.py](src/video_model_hook.py)，把 `NaiveLinearWindowManager` 替换成你的 `MyNonlinearMemoryManager`，运行验证：
  ```bash
  nonlinear_wm_memory/.venv/bin/python nonlinear_wm_memory/src/video_model_hook.py
  ```
- [ ] 后续对接真实开源因果视频模型（如 CausVid / Self-Forcing）的 KV Cache，将模拟的字节池替换为真实 GPU 显存块与异步 PCIe 拷贝流进行实机验证。
