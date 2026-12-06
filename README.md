# 多分支交互式视频世界模型：双层存储 + 变长字节池 + 非线性 DAG 记忆管理

> **先用一句话看懂你要干什么**：
> 你只需要修改**一个文件**——[src/solver_template.py](src/solver_template.py) 里的 `MyNonlinearMemoryManager`。
> 你的任务是当好“显存与内存大管家”：手里只有一张**容量很小的连续显存桌面（VRAM）**和一个**大文件柜（Host RAM）**，却要同时服务十几条会**分叉、回档、改历史、剪接拼贴**的时间线，而且在每次批量推理时，把每条时间线的记忆块完整摆上桌面供模型读取。
> **你不需要先懂视频扩散模型**，可以完全把它当作一道硬核的“系统 + 算法 + 内存管理”综合题来做。

---

## 1. 大白话讲清这套系统到底在模拟什么

### ① 什么是 `KVChunk`？为什么大小不一样？
- 视频世界模型每推演 1 步，都会吐出一块历史记忆切片，叫做 **`KVChunk`**。
- 为了生成下一步，模型必须回头看这条时间线**最近最多 `window_size` 块**记忆（叫做**活跃窗口**），更老的块会自动滑出窗口。
- 在这个升级版里，每个 `KVChunk` 的字节数不再相同，而是在 **`1x ~ 16x` 之间剧烈波动**（比如 `fast` 模式下从 `4 KB` 到 `64 KB` 不等）。
- **防作弊规则**：`KVChunk` 对外只给你看 `chunk.chunk_id`（编号）和 `chunk.nbytes`（字节数），真正的原始字节被锁在私有属性 `_payload` 里——**禁止你在 Python 里偷看或私存 `_payload`**，所有真实字节只能通过硬件模拟器 `self.hw` 存取。

### ② 什么是“双层异构存储”？（桌面 vs 文件柜）
框架通过 [src/hardware.py](src/hardware.py) 模拟了真实显卡的两级存储：
- **VRAM（显存桌面）**：一段固定长度的一维连续字节数组 `[0, vram_capacity_bytes)`。**极快**（1000 GB/s），但**很小**——单条分支的活跃窗口肯定放得下，但所有活跃分支加起来是它的 **3 ~ 5 倍**，全摊在桌面上绝对放不下！
- **Host RAM（主机内存文件柜）**：容量很大，通过整数句柄 `ram_handle` 存取。缺点是和桌面之间隔着一条 **PCIe 通道**（32 GB/s + 每次传输 15 us 固定启动延迟），搬数据很贵。

你手里能操作真实字节的**全部 6 个物理动作**都在 `self.hw` 上：

| 你可以调用的硬件动作 | 大白话含义 | 硬件怎么计费 |
| :--- | :--- | :--- |
| `hw.ingest_to_vram(chunk, vram_offset)` | 把刚生成的新块直接放到桌面的 `[vram_offset, vram_offset + nbytes)` 位置（越界抛 `VRAMOutOfBoundsError`） | 只计 HBM 写入耗时（不走 PCIe） |
| `hw.ingest_to_ram(chunk) -> ram_handle` | 把刚生成的新块直接塞进文件柜，拿到一个提取句柄 `ram_handle` | 计入 **PCIe D2H 流量与延迟** + Host RAM 占用 |
| `hw.pcie_d2h(vram_offset, nbytes) -> ram_handle` | 把桌面上某段字节抄一份存进文件柜，拿到新句柄 | 计入 **PCIe D2H 流量与延迟** + Host RAM 占用 |
| `hw.pcie_h2d(ram_handle, vram_offset)` | 把文件柜里的某块数据搬回桌面的 `vram_offset` 处 | 计入 **PCIe H2D 流量与延迟** |
| `hw.ram_free(ram_handle)` | 把文件柜里不再需要的块扔掉，释放 Host RAM 占用 | 立即扣减当前 RAM 字节数 |
| `hw.vram_memmove(src_offset, dst_offset, nbytes)` | 把桌面上的一段字节挪到另一个偏移位置（区间重叠也能安全处理） | 计入 HBM 耗时 + **VRAM 内部搬移字节（写放大）** |

> 另外还有一个 `hw.read_vram_raw(offset, nbytes)`，它仅供校验器验货和模型演示使用，求解器不需要调它。

### ③ 什么是“非线性 DAG 时间线”？
相比普通的“分叉 + 回档”，升级版支持了更自由的时间线编辑操作：
- `fork`：把一条时间线克隆出一条平行分支；
- `rollback`：让分支退回到窗口内早先的某一步；
- `prune`：销毁不再需要的分支；
- **`patch_chunk`（局部改写历史）**：直接替换某条分支窗口里历史第 `step_idx` 步的记忆块，而且**新块可以比旧块大很多或小很多**（比如把 4 KB 替换成 64 KB）；
- **`splice`（跨分支/自剪接）**：像视频剪辑一样，把源分支 `src` 窗口里 `[start_step, end_step)` 这一段“复制粘贴”接到目标分支 `dst` 末尾——**甚至允许 `dst == src`（把自己的某段历史接到自己尾巴上）**；
- **`execute_batch(branch_ids, consumer_fn)`（批量上桌消费）**：外部一次给你一批活跃分支 `branch_ids`。**按什么顺序处理全由你说了算！** 每当你把某条分支 `bid` 的整个活跃窗口都摆到了 VRAM 桌面上，就调用一次 `consumer_fn(bid, slices)`（`slices` 是每一块在桌面上的 `VRAMSlice(offset, nbytes)` 列表），校验器会**当场从物理 VRAM 字节数组里读数据验货**。直到 `branch_ids` 里每条分支都恰好被消费 1 次。

---

## 2. 手把手走一遍：8 步完整操作示例

假设 `window_size = 4`（每条分支最多保留最近 4 步），下面演示每个接口调用后，各分支的活跃窗口应该变成什么样（括号里是块大小）：

| 步骤与调用 | 含义 | 各活跃分支的逻辑窗口内容（按时间顺序） | 各分支当前 `step` |
| :--- | :--- | :--- | :--- |
| 1. `b0 = init_root(C0(4K))` | 创建初始时间线 | `b0: [C0(4K)]` | `b0: 0` |
| 2. `append_chunk(b0, C1(8K))`<br>`append_chunk(b0, C2(16K))` | `b0` 往前走 2 步 | `b0: [C0(4K), C1(8K), C2(16K)]` | `b0: 2` |
| 3. `b1 = fork(b0)` | 从 `b0` 分叉出 `b1` | `b0: [C0, C1, C2]`<br>`b1: [C0, C1, C2]` | `b0: 2`, `b1: 2` |
| 4. `patch_chunk(b1, step_idx=1, P1(32K))` | 把 `b1` 的第 1 步从 8K 改写成 32K（**`b0` 不受影响！**） | `b0: [C0(4K), C1(8K), C2(16K)]`<br>`b1: [C0(4K), P1(32K), C2(16K)]` | `b0: 2`, `b1: 2` |
| 5. `splice(dst=b0, src=b1, start_step=1, end_step=3)` | 把 `b1` 的步 `[1, 3)`（即 `P1, C2`）接到 `b0` 末尾；`b0` 长度变 5，超 `window_size=4`，挤掉最老的 `C0` | `b0: [C1, C2, P1, C2]`（保留步 `1..4`）<br>`b1: [C0, P1, C2]`（保留步 `0..2`） | `b0: 4`, `b1: 2` |
| 6. `splice(dst=b1, src=b1, start_step=0, end_step=2)` | **自剪接**：把 `b1` 自己的步 `[0, 2)`（即 `C0, P1`）接到自己末尾；长度变 5，挤掉最老的 `C0` | `b0: [C1, C2, P1, C2]`<br>`b1: [P1, C2, C0, P1]`（保留步 `1..4`） | `b0: 4`, `b1: 4` |
| 7. `rollback(b0, target_step=2)` | `b0` 回退到步 `2`（保留到步 2 为止，丢弃步 `3, 4`） | `b0: [C1, C2]`（保留步 `1..2`）<br>`b1: [P1, C2, C0, P1]` | `b0: 2`, `b1: 4` |
| 8. `execute_batch([b0, b1], consumer_fn)` | 你可先消费 `b1` 再消费 `b0`，或先 `b0` 再 `b1`；每次调 `consumer_fn(bid, slices)` 时，该分支所有块必须完整躺在 VRAM 里 | 校验器从 `hw.read_vram_raw(s.offset, s.nbytes)` 逐块验货，全对即通过 | 不变 |

> **6 条硬性边界规则（写代码前务必记牢）**：
> 1. **零 OOM 保证**：只要任意单条分支自身的活跃窗口总字节数 `<= hw.vram_capacity_bytes`，就**绝不允许 OOM**（即使所有分支合起来是 VRAM 的 5 倍）。
> 2. **保留步数区间**：分支当前保留的逻辑步数是 `[earliest_step, current_step]`，其中 `earliest_step = current_step - len(window) + 1`。
> 3. **越界报错**：访问不存在/已剪枝的分支抛 `KeyError`；`rollback` 的 `target_step`、`patch_chunk` 的 `step_idx`、`splice` 的 `[start_step, end_step)` 超出保留区间时抛 `ValueError`。
> 4. **严格写隔离**：哪怕一条分支自剪接后窗口里出现了两份相同内容（如上面第 6 步 `b1` 里的两个 `P1`），后续对其中一个位置调用 `patch_chunk` 时，绝不能连带改掉另一个位置或其它分支。
> 5. **`execute_batch` 精确消费**：传入 `branch_ids` 里的每条分支必须恰好调用 `consumer_fn` 一次（不漏、不重）；你可以自由重排调用顺序。
> 6. **资源回收**：所有活跃分支都 `prune` 掉之后，Host RAM 占用必须归零（`current_ram_bytes == 0` 且 `live_ram_handles == 0`）。

---

## 2.5 时间线编辑操作的形式化语义规范（Formal Specification）

设全局滑窗上限为 $W = \text{window\_size} \ge 1$，VRAM 容量为 $C_{\text{vram}}$。在任意时刻，系统状态由活跃分支集合 $B$ 及每条分支 $b \in B$ 的逻辑状态 $S(b) = (\text{seq}_b, t_b)$ 构成：

- $\text{seq}_b = \langle c_0, c_1, \dots, c_{L-1} \rangle$ 为按时间顺序排列的 `KVChunk` 序列，满足 $1 \le L \le W$；
- $t_b \in \mathbb{Z}_{\ge 0}$ 为分支 $b$ 当前的逻辑步数；
- 定义分支 $b$ 的**保留步数区间**为 $[e_b, t_b]$，其中最早保留步数 $e_b = t_b - L + 1$；序列第 $k$ 个元素 $\text{seq}_b[k]$（$0 \le k < L$）唯一对应逻辑步数 $e_b + k$。

下表给出所有操作的前置条件、状态转移函数与不变量（其中 $\text{tail}_W(X)$ 表示仅保留序列 $X$ 末尾最多 $W$ 个元素）：

| 操作 | 前置条件（越界异常） | 状态转移语义 | 关键不变量 / 隔离保证 |
| :--- | :--- | :--- | :--- |
| `init_root(c)` | — | 分配新句柄 $b \notin B$，$B' = B \cup \{b\}$，$S'(b) = (\langle c \rangle, 0)$，返回 $b$ | $\forall b' \in B,\ S'(b') = S(b')$ |
| `append_chunk(b, c)` | $b \in B$（否则 `KeyError`） | $\text{seq}'_b = \text{tail}_W(\text{seq}_b \mathbin{\Vert} \langle c \rangle)$，$t'_b = t_b + 1$ | $\forall b' \neq b,\ S'(b') = S(b')$ |
| `fork(b_src)` | $b_{\text{src}} \in B$（否则 `KeyError`） | 分配新句柄 $b_{\text{new}} \notin B$，$B' = B \cup \{b_{\text{new}}\}$，$S'(b_{\text{new}}) = (\text{seq}_{b_{\text{src}}}, t_{b_{\text{src}}})$ | 后续对 $b_{\text{new}}$ 或 $b_{\text{src}}$ 的任意写/删互不影响 |
| `prune(b)` | $b \in B$（否则 `KeyError`） | $B' = B \setminus \{b\}$ | 释放不再被 $B'$ 任意元素引用的存储资源；$B'=\emptyset$ 时 RAM 占用归零 |
| `rollback(b, t*)` | $b \in B$（`KeyError`）；<br>$e_b \le t^* \le t_b$（否则 `ValueError`） | $\text{seq}'_b = \text{seq}_b[0 : t^* - e_b + 1]$，$t'_b = t^*$ | 丢弃 $(t^*, t_b]$ 区间状态；$\forall b' \neq b,\ S'(b') = S(b')$ |
| `patch_chunk(b, i, c_new)` | $b \in B$（`KeyError`）；<br>$e_b \le i \le t_b$（否则 `ValueError`） | $\text{seq}'_b[i - e_b] \leftarrow c_{\text{new}}$，$t'_b = t_b$（其余位置不变） | `c_new.nbytes` 可大于、等于或小于原块；仅改写该逻辑槽位，不污染同分支重复引用及其他分支 |
| `splice(b_dst, b_src, s, e)` | $b_{\text{dst}}, b_{\text{src}} \in B$（`KeyError`）；<br>$e_{\text{src}} \le s \le e \le t_{\text{src}} + 1$（否则 `ValueError`） | 在**操作前状态**上截取 $\text{seg} = \text{seq}_{b_{\text{src}}}[s - e_{\text{src}} : e - e_{\text{src}}]$，令 $k = \lvert \text{seg} \rvert$；<br>$\text{seq}'_{b_{\text{dst}}} = \text{tail}_W(\text{seq}_{b_{\text{dst}}} \mathbin{\Vert} \text{seg})$，$t'_{b_{\text{dst}}} = t_{b_{\text{dst}}} + k$ | 原子求值原生支持自剪接（$b_{\text{dst}} = b_{\text{src}}$）；仅改变 $S(b_{\text{dst}})$，后续局部改写互不串味 |
| `execute_batch(Q, fn)` | $\forall b \in Q,\ b \in B$（`KeyError`） | 存在 $Q$ 的某个排列 $\pi$，按 $\pi$ 依次对每个 $b \in Q$ 给出切片列表 $\text{slices}_b = [\text{VRAMSlice}(o_j, n_j)]_{j=0}^{L_b-1}$ 并调用 `fn(b, slices_b)` | 调用 `fn` 瞬间必须满足 $\forall j,\ \text{VRAM}[o_j : o_j + n_j] = \text{seq}_b[j].\text{\_payload}$ |

- **全局零 OOM 不变量**：若 $\forall b \in B,\ \sum_{c \in \text{seq}_b} c.\text{nbytes} \le C_{\text{vram}}$，则上述任意操作序列均不得因 VRAM 或调度空间不足而失败。

---

## 3. 训练集与隐藏测试集机制（Train / Test Split）

为了防止“对着固定随机种子硬凑参数”，框架将压测数据严格划分为**透明训练集（`train`）**与**盲测隐藏集（`test`）**：

| 数据集 | 用途与可见性 | 包含内容 | 使用命令 |
| :--- | :--- | :--- | :--- |
| **训练集（`train`）** | **完全透明，鼓励深度分析**。你可以阅读 [src/workloads.py](src/workloads.py)，并用 [src/inspect_train.py](src/inspect_train.py) 统计块大小分布、分叉/剪接比例、工作集倍数等特征，据此迭代优化方案。 | `fanout_thrash`、`fragmentation_torture`、`dag_splice_chaos`、`nightmare_combo`（`fast` / `heavy`） | `src/inspect_train.py`<br>`src/benchmark.py --split train` |
| **隐藏测试集（`test`）** | **黑盒盲测，不可查看**。以不透明二进制包存于 `data/hidden_test_fast.bin` 与 `data/hidden_test_heavy.bin`，包含未见过的窗口长度、块尺寸分布与混合对抗模式。评测时仅输出通过状态与汇总分数，不暴露内部 trace。 | 4 个匿名盲测用例 `hidden_eval_01 ~ 04`（`fast` / `heavy`） | `src/benchmark.py --split test` |

> **学术诚信与盲测约定**：请勿反编译或解析 `data/hidden_test_*.bin`，也不要让任何 AI Agent 打开该文件；日常调优只在 `--split train` 上进行，方案定型后再用 `--split test` 检验泛化能力。

### 朴素基线在训练集（`train / fast`）上的参照成绩

框架自带的朴素基线（[src/baseline_naive.py](src/baseline_naive.py)）采用最笨但 100% 正确的做法：
- 完全不复用 VRAM，所有块全放 Host RAM；每次 `fork` / `splice` 都把源数据逐块搬上 VRAM 再拷回新 RAM 句柄做独立深拷贝；每次 `execute_batch` 来时，按原顺序把每条分支从 VRAM 偏移 0 开始全部重新搬上桌面、消费完就直接覆盖给下一条分支。

下面是朴素基线在训练集 `fast` 规模 4 套对抗性压测上的成绩（你的目标就是**在 `train` 与 `test` 上全部 PASS 且大幅碾压这些数字**）：

| 压测场景（`train`） | 考什么难点 | VRAM / 唯一工作集 | 基线 PCIe 总搬运量 | 基线模拟硬件 / E2E 耗时 | 基线 Host RAM 峰值 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `fanout_thrash` | 高频 4 路分叉 + 多轮批处理（换页与批内调度） | 0.70 / 2.78 MB (3.97x) | **132.23 MB** | **97.32 / 117.54 ms** | **6.79 MB** |
| `fragmentation_torture` | 1x/16x 大小块交替 + 交错剪枝 + 变长 `patch`（碎片考验） | 0.92 / 3.27 MB (3.55x) | **141.72 MB** | **72.11 / 87.68 ms** | **6.32 MB** |
| `dag_splice_chaos` | 高频跨分支/自剪接 `splice` + `patch` + `rollback`（DAG 隔离） | 0.77 / 2.94 MB (3.82x) | **130.69 MB** | **70.28 / 88.04 ms** | **8.06 MB** |
| `nightmare_combo` | 仅 30% 工作集大小的紧凑 VRAM + 全操作混合突发 | 0.61 / 2.02 MB (3.31x) | **119.20 MB** | **72.74 / 86.19 ms** | **6.03 MB** |

评测脚本还会重点衡量：
- **E2E 总耗时（`Sim HW + CPU Sched`）**：把 Python CPU 调度耗时与模拟硬件停顿合并作为核心端到端指标，且 `verifier.py` 设有单步 2000 ms 的 CPU 超时熔断；
- **VRAM 写放大系数（`vram_internal_copy_bytes / total_ingested_bytes`）**：衡量你为了整理桌面碎片调用 `vram_memmove` 搬运了多少额外字节。

---

## 4. 如何用 AI Agent 辅助思考（防剧透模式）

本题鼓励你借助 AI Agent 做**想法质询、训练集数据分析、边界反例构造与报错定位**，但**严禁 AI 替你构思算法、推荐数据结构或直接代写核心解题逻辑**。

我们已经为你准备好了专用的防剧透提示词：[AI_ASSISTANT_PROMPT.md](AI_ASSISTANT_PROMPT.md)。

**推荐协作流程**：
1. 新开一个 AI 对话或 Coding Agent 会话，先将 [AI_ASSISTANT_PROMPT.md](AI_ASSISTANT_PROMPT.md) 中的完整提示词粘贴给 AI，等它确认进入“防剧透陪跑模式”；
2. 让 AI 帮你运行 `src/inspect_train.py` 或写只读脚本分析**训练集**分布，由**你自己**总结洞察并提出第一版架构想法；
3. 把你的想法讲给 AI，让它扮演“挑刺审稿人”，用最小反例（如自剪接、变长 `patch`、紧凑 VRAM 批处理）帮你找逻辑漏洞，而不是直接给答案；
4. **当你把详尽的算法设计完全讲清楚并定稿后**，可以让 AI 停止反问、忠实按你的设计帮你把代码实现到 `src/solver_template.py` 中（不擅自替换你的算法思路），并帮你跑测试、解读报错与性能瓶颈；
5. `train` 集调优满意后，跑 `--split test` 验收盲测泛化表现。

---

## 5. 目录结构速览

你**唯一需要动笔写解法的文件**是 [src/solver_template.py](src/solver_template.py)：

```text
nonlinear_wm_memory/
├── README.md                    # 本项目说明（硬件模型、形式化规范、训练/测试集与 AI 协作指南）
├── TODO.md                      # 手把手分阶段行动清单与单测排错表
├── AI_ASSISTANT_PROMPT.md       # [防剧透] 粘贴给 AI Agent 的陪跑提示词
├── data/
│   ├── hidden_test_fast.bin     # [盲测黑盒] 禁止查看或让 AI 解析
│   └── hidden_test_heavy.bin    # [盲测黑盒] 禁止查看或让 AI 解析
├── src/
│   ├── hardware.py              # [必读] 双层硬件模拟器与 6 个物理原语
│   ├── interfaces.py            # [必读] VRAMSlice、KVChunk、BaseWindowManager 形式化契约
│   ├── baseline_naive.py        # [参考] 150 行朴素基线实现（看懂它就懂接口怎么用）
│   ├── solver_template.py       # [你要写的地方] MyNonlinearMemoryManager
│   ├── workloads.py             # 训练集生成器 + 隐藏测试集加载器
│   ├── inspect_train.py         # [分析工具] 训练集只读统计与 JSON 导出
│   ├── verifier.py              # DAG 真值 Oracle + 物理显存 BLAKE2b 逐字节校验 + CPU 熔断
│   ├── benchmark.py             # 一键跑分（--split train|test, --scale fast|heavy）并出图
│   └── video_model_hook.py      # 真实视频模型 KV Cache 接入骨架与虚拟演示
├── tests/
│   ├── conftest.py              # 支持 pytest --solver naive|custom
│   └── test_framework.py        # 全套契约、隔离、越界、回收、训练集压测单测
└── results/                     # 自动生成的 train/test 汇总报告与对比图
```

---

## 6. 常用命令速查

```bash
# 1. 分析训练集数据特征（可加 --dump-json results/train_profile.json 导出）
nonlinear_wm_memory/.venv/bin/python nonlinear_wm_memory/src/inspect_train.py --scale fast

# 2. 跑单元测试（默认测朴素基线；写完自定义解法后加 --solver custom）
nonlinear_wm_memory/.venv/bin/pytest -v nonlinear_wm_memory/tests/test_framework.py
nonlinear_wm_memory/.venv/bin/pytest -v --solver custom nonlinear_wm_memory/tests/test_framework.py

# 3. 在训练集上迭代跑分（--split train，默认）
nonlinear_wm_memory/.venv/bin/python nonlinear_wm_memory/src/benchmark.py --solver naive --split train --scale fast
nonlinear_wm_memory/.venv/bin/python nonlinear_wm_memory/src/benchmark.py --solver custom --split train --scale fast
nonlinear_wm_memory/.venv/bin/python nonlinear_wm_memory/src/benchmark.py --solver custom --split train --scale heavy

# 4. 方案定型后，在隐藏测试集上盲测验收（--split test）
nonlinear_wm_memory/.venv/bin/python nonlinear_wm_memory/src/benchmark.py --solver custom --split test --scale fast
nonlinear_wm_memory/.venv/bin/python nonlinear_wm_memory/src/benchmark.py --solver custom --split test --scale heavy

# 5. 运行本地虚拟视频模型多分支推演演示
nonlinear_wm_memory/.venv/bin/python nonlinear_wm_memory/src/video_model_hook.py
```
