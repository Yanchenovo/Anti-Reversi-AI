# SUSTech CS303 人工智能课程 Project 1：Anti-Reversi AI（反转黑白棋博弈 AI）

本项目为 **南方科技大学 CS303 人工智能（Artificial Intelligence）课程 Project 1 — Reversed Reversi（反转黑白棋 / Anti-Reversi）** 的完整实现与基准评测仓库。

程序围绕 8×8 反转黑白棋“**终局子数越少越优**”的反直觉博弈特性，构建了一个基于 **Numba JIT 加速**、**Zobrist 置换表**、**PVS 迭代加深搜索**、**阶段自适应多维评估函数**、**清洗后开局库** 以及 **精确终局求解器** 的高性能对弈引擎。

---

## 一、项目背景与规则差异

在标准黑白棋（Othello / Reversi）中，终局棋子多者胜；而在 **Anti-Reversi（反转黑白棋）** 中：
- 棋盘尺寸为 `8 × 8`，`COLOR_BLACK = -1`，`COLOR_WHITE = 1`，`COLOR_NONE = 0`。
- 落子翻转规则与标准黑白棋完全一致；若一方无合法走步则 Pass，双方均无合法走步时对局结束。
- **胜负判定相反**：对局结束时，**棋盘上己方棋子数量更少的一方获胜**（子数相同则为平局）。

因此，传统黑白棋“抢角、保边、控稳定子”的直觉在反转黑白棋中往往适得其反——**角位与稳定边子反而容易锁死己方棋子导致终局翻盘无望**，而**控行动力（Mobility）、少翻子（Flip Minimization）、限制前沿子（Frontier）与避开过早占角**才是核心致胜思想。

---

## 二、整体决策流程

每次调用 `AI.go(chessboard)` 时，引擎按如下优先级完成决策：

```text
输入当前棋盘 chessboard
        │
        ▼
[1] 合法着法生成 (nb_find_moves)
    └─ 若无合法步则直接返回；若仅 1 步则立即落子
        │
        ▼
[2] 开局库查表 (OPENING_BOOK, empty >= 44)
    └─ 使用 Zobrist 哈希匹配，命中且合法则直接返回
        │
        ▼
[3] 精确终局求解器 (nb_exact_endgame_ordered, empty <= 15)
    └─ 剩余总时间充裕时启动纯 Numba Alpha-Beta 搜索至终局，返回精确最优子差走法
        │
        ▼
[4] 动态权重更新 + 自适应时间预算分配
    └─ 根据剩余空格数 empty 与剩余全局时间动态分配本步预算 budget
        │
        ▼
[5] 迭代加深 + PVS 主变搜索 + Zobrist 置换表 (_iterative_deepening / _negamax)
    └─ 根节点结合条件化避角、C/X 位风险评估、边线爬行惩罚与反 X 弃子惩罚选出最优步
        │
        ▼
将最终最佳着法写入 self.candidate_list[-1]
```

---

## 三、核心算法与实现方法

### 1. Numba JIT 加速与低延迟工程设计
- 将全部高频计算（哈希计算、合法步枚举、落子翻转、着法排序、边界稳定性、静态评估、精确终局求解）编写为 `@njit` 编译内核，避免 Python 解释器循环开销。
- 在模块导入末尾执行一次轻量级 **JIT 预热（Warmup）**，避免正式对局首步触发编译卡顿。
- 单文件仅依赖 `time`、`numpy`、`numba`，不引入任何受限系统库，生产代码无 `print()` 输出。

### 2. Zobrist 哈希与置换表（Transposition Table）
- 使用固定随机种子生成的 `ZOBRIST` 表和行棋方 `ZOBRIST_SIDE` 增量维护棋盘哈希（`nb_hash` / `nb_do_move_hash`）。
- 置换表记录 `(depth, value, flag, best_move)`，支持三种边界标记：`TT_EXACT`、`TT_UPPER`、`TT_LOWER`。
- 当表项超过 `120,000` 条时自动清空，保证进程内存占用可控。

### 3. Negamax + PVS（主变搜索）与迭代加深
- 采用 **Negamax 框架** 配合 **Principal Variation Search (PVS)**：对首着法使用全窗口搜索，其余着法先进行零窗口探测，仅在 `alpha < score < beta` 时重新全窗口搜索，显著减少搜索节点数。
- 配合 **迭代加深（Iterative Deepening）**：每完成一层深度立即更新 `self.candidate_list[-1]`，即使后续层触及超时中断，仍保留上一层的完整最优结果。
- 内部 `self._negamax` 在每 64 个节点检测一次时间预算，防止超时。
- **动态时间管理**：对局中盘（`16 <= empty <= 38`）倾斜更多时间预算（`factor=1.60`），开局阶段保守分配（`factor=0.90`），残局稳健推进（`factor=1.30`），并预留安全时间余量 `safe_margin`。
- **分阶段最大搜索深度上限**：
  - `empty <= 14`：`max_d = empty`（直算终局）
  - `empty <= 20`：`max_d = 14`
  - `empty <= 26`：`max_d = 13`
  - `empty <= 44`：`max_d = 12`
  - `empty > 44`：`max_d = 10`

### 4. 多级着法排序启发式（Move Ordering）
优秀的着法排序决定 Alpha-Beta / PVS 的剪枝效率。引擎在 `nb_find_and_order_moves` 中按以下优先级排序：
1. **置换表最佳步（TT Move）**：最高优先级（`1e9`）。
2. **Countermove 启发**：`2e7`。
3. **Killer Moves（杀手启发）**：记录当前深度触发 Beta 剪枝的前两个走法（`1e7` / `5e6`）。
4. **History Heuristic（历史启发）**：每轮搜索前衰减 `self.history *= 0.5`，剪枝时按 `depth * depth` 累加奖励。
5. **反黑白棋领域启发**：
   - 开局（`empty >= 44`）偏好翻转 1 子并惩罚偏离中心 4×4 区域的着法。
   - 中局惩罚一次翻转过多棋子（`>= 5` 子重罚）和未锚定边线爬行（`nb_edge_crawl_penalty`）。
   - 在 `depth >= 3` 时额外模拟落子后对手行动力（`nb_count_opponent_moves_after`），优先压缩对手走步空间。
   - 对角位着法施加严重排序惩罚（`-450.0`），避免优先搜索自毁型角位。

### 5. 阶段自适应多维静态评估（`nb_evaluate`）
结合棋盘填充率 `filled = (my_discs + opp_discs) / 64`，使用单调过渡权重动态融合 8 类特征及少子惩罚：

| 评估维度 | 函数 / 变量 | 设计意图 |
| :--- | :--- | :--- |
| 动态位置权重 | `_compute_hybrid_weights` | 角位严重负分；未占角时压低 X/C 位，占角后转换为安全锚点正分 |
| 子数差 / 奇偶倾向 | `parity` + `disc_min_pen` | 随 `filled^3` 急剧放大少子权重；在 `filled < 0.75` 时额外惩罚己方子数领先过多 |
| 行动力 | `mobility` | 奖励己方多走步、重罚己方逼近无棋可走（0/1/2 步），鼓励逼迫对手 Pass |
| 潜在行动力 | `pot_mob` | 统计对手棋子相邻空位差，预判未来走步空间 |
| 边角动态威胁 | `nb_corner_and_edge_analysis` | 动态评估占角、可抢角威胁、C/X 位联动与无锚定边缘子 |
| 边界稳定子 | `nb_full_edge_stability` | 从四角出发扩散计算双方稳定子，反转规则下**对手稳定子越多对我方越有利** |
| 前沿子控制 | `frontier` | 限制己方暴露在空位旁的棋子数量（`my_front > 11` 施加额外惩罚） |
| 双安全步评分 | `nb_dual_safety_score` | 识别“只剩角位可走”的逼死局面（Zugzwang）并给予重赏/重罚 |

### 6. 开局库清洗与根节点安全策略
- **开局库 (`OPENING_BOOK`)**：针对 8×8 棋盘内置 **1,052 条** Zobrist 哈希映射。相比基线版移除了 6 条空角旁高危 X 位走法，并将问题哈希 `6948368769650253940` 由易崩盘的 `(3, 6)` 修正为紧凑中心步 `(1, 4)`。
- **条件化避角修剪（Conditional Corner Pruning）**：仅当存在**既非角位、也非空角 X 位**的安全替代步（`has_safe_alt == True`）时，才在根节点对角位施加避让惩罚；若只剩“拿角”与“下空角 X 位”，绝不惩罚角位，防止被迫自杀送角。
- **反 X 位翻子陷阱（Anti-X-Gambit）**：若空角状态下某步会翻转对手的 X 位棋子，额外施加 `-350.0` 惩罚。

### 7. 纯 Numba 精确终局求解器（`nb_exact_endgame_ordered`）
- 当 `empty <= 15` 且剩余全局时间充裕时自动启用。
- 完全在 `@njit` 编译环境中运行带角位/翻子排序的 Alpha-Beta 搜索至双方连续 Pass，直接返回精确终局子差 `opp_cnt - my_cnt`，实现残局阶段零误差计算。

---

## 四、相对于基线版本 (`ai_baseline.py`) 的主要优化

| 模块 | 基线版本 (`ai_baseline.py`) | 优化版本 (`ai.py`) |
| :--- | :--- | :--- |
| 开局库 `OPENING_BOOK` | 1,058 条（含 6 条空角 X 位及 `6948368769650253940: (3, 6)`） | 1,052 条（清理 X 位条目，修正为 `(1, 4)`） |
| 根节点避角逻辑 | `if is_corner_move and len(legal_moves) > 1` 盲目惩罚 | 仅在存在非空角 X 位安全替代步 (`has_safe_alt`) 时惩罚 |
| 精确终局求解阈值 | `empty <= 14` | `empty <= 15` |
| 迭代加深深度上限 | `8 / 9 / 10 / 12` | `10 / 12 / 13 / 14 / empty` |

---

## 五、对战评测结果（20 轮，10 种开局双向执色）

使用 `benchmark.py` 在 10 种经典开局配置下（自然开局、平行开局、对角开局、正交开局、陷阱开局、虎式、玫瑰式、牛式、中心饥饿、边缘挑战），每种开局交换先后手各对弈 1 局，共 20 轮：

| 单步时限 | `ai` 战绩 (胜/平/负) | 不败率 (胜+平) | 积分 (胜=1, 平=0.5) | 总子数 (越少越优) | 净子优势 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.5s` | 10 / 1 / 9 | 55.0% | 10.5 vs 9.5 | 608 vs 672 | **少 64 子** |
| `1.0s` | 10 / 4 / 6 | **70.0%** | **12.0 vs 8.0** | 617 vs 663 | **少 46 子** |

在 `1.0s` 仿真测试中，`ai.py` 在 **Natural Opening**、**Parallel Opening (d3)** 和 **Perimeter Challenge** 三种开局中均取得 **2-0 双向横扫**。

---

## 六、目录结构

```text
Anti-Reversi-AI/
├── ai.py              # 最终优化版 AI（默认主入口，可直接用于平台提交）
├── ai_baseline.py     # 优化前基线版本（用于对照评测）
├── benchmark.py       # 10 种开局 × 双向执色（20 轮）自动化对战评测脚本
├── requirements.txt   # Python 依赖清单
├── .gitignore         # Git 忽略规则
└── README.md          # 项目说明文档
```

---

## 七、快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 代码调用示例

```python
import numpy as np
from ai import AI, COLOR_BLACK, COLOR_WHITE

# 初始化 8x8 棋盘
board = np.zeros((8, 8), dtype=np.int64)
board[3, 3] = COLOR_BLACK
board[4, 4] = COLOR_BLACK
board[3, 4] = COLOR_WHITE
board[4, 3] = COLOR_WHITE

# 实例化 AI（棋盘大小, 执子颜色, 单步超时时间/秒）
agent = AI(chessboard_size=8, color=COLOR_BLACK, time_out=5.0)
agent.go(board)

# 最终决策为 candidate_list 的最后一个元素
best_move = agent.candidate_list[-1]
print("Best move:", best_move)
```

### 3. 运行基准评测

```bash
# 完整 20 轮评测（默认单步 1.0s）
python benchmark.py

# 快速烟雾测试（仅跑前 1 组开局 = 2 局，单步 0.5s）
python benchmark.py --openings 1 --time-limit 0.5
```

---

## 八、平台合规说明

- `ai.py` 仅导入标准/允许库：`time`、`numpy`、`numba`（无 `os`、`sys`、`subprocess`、`threading`、`multiprocessing`、`socket` 等受限模块）。
- 生产代码 `ai.py` 中无 `print()` 输出。
- 严格遵循课程接口 `AI(chessboard_size, color, time_out)` 与 `go(chessboard)`，结果写入 `self.candidate_list`。
