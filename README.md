# Anti-Reversi AI (反转黑白棋博弈 AI)

基于 **Numba JIT 加速**、**Principal Variation Search (PVS)**、**迭代加深 (Iterative Deepening)**、**Zobrist 置换表** 与 **纯 Numba 精确终局求解器** 的 8×8 反转黑白棋（Anti-Reversi / Reversed Othello）AI。

> **规则提示**：反转黑白棋中，对局结束时**棋子数量更少的一方获胜**。

---

## 目录结构

```text
Anti-Reversi-AI/
├── ai.py              # 最终优化版 AI（推荐提交/直接使用）
├── ai_baseline.py     # 优化前纯净基线版本（用于对比测试）
├── benchmark.py       # 10 种开局 × 双向执色（20 轮）自动化对战评测脚本
├── requirements.txt   # 运行依赖
├── .gitignore         # Git 忽略规则
└── README.md          # 项目说明文档
```

---

## 核心架构与特性

### 1. 高性能搜索核心（Numba `@njit` 加速）
- **Zobrist Hashing + 置换表 (`TT_EXACT` / `TT_UPPER` / `TT_LOWER`)**：高效缓存局面估值与最佳着法，根节点优先尝试 TT 最佳步以提升 PVS 剪枝效率。
- **Principal Variation Search (PVS) + 迭代加深**：在动态时间预算内逐层加深搜索，确保超时前总有已完成的最佳着法写入 `self.candidate_list[-1]`。
- **着法排序启发式**：综合置换表最佳步、Countermove、Killer Moves 与 History Heuristic，并在早中盘抑制过多翻子与边线爬行。
- **自适应搜索深度上限**：
  - `empty <= 14`：直接搜索至终局 (`max_d = empty`)
  - `empty <= 20`：`max_d = 14`
  - `empty <= 26`：`max_d = 13`
  - `empty <= 44`：`max_d = 12`
  - `empty > 44`：`max_d = 10`

### 2. 多维度反黑白棋静态评估 (`nb_evaluate`)
结合对局进度 `filled` 进行动态加权融合：
- 位置权重（随阶段动态调整，包含占角前后 C/X 位转换）
- 棋子奇偶性 / 少子倾向 (`parity` + 中早盘 `disc_min_pen`)
- 行动力与潜在行动力 (`mobility` + `pot_mob`)
- 边角动态威胁分析 (`nb_corner_and_edge_analysis`)
- 边界稳定性惩罚 (`nb_full_edge_stability`)
- 前沿子控制 (`frontier`) 与双安全步评估 (`nb_dual_safety_score`)

### 3. 开局库与条件化避角
- 内置 **1,052 条** 经过清洗的 Zobrist 开局库条目（`OPENING_BOOK`），移除 6 条空角 X 位高危走法，并将问题哈希 `6948368769650253940` 修正为紧凑中心步 `(1, 4)`。
- **条件化避角修剪 (Conditional Corner Pruning)**：仅当存在**既非角位、也非空角 X 位**的安全替代步时，才对角位施加避让惩罚；避免在“只剩拿角或走 X 位”的绝境下错误选择自杀式 X 位。

### 4. 纯 Numba 精确终局求解器 (`nb_exact_endgame_ordered`)
- 在剩余空格 `empty <= 15`（且剩余总时间充裕）时自动介入，执行带启发式排序的精确 Alpha-Beta 终局搜索，计算最终精确子差。

---

## 相对于基线版本 (`ai_baseline.py`) 的主要改进

| 模块 | 基线版本 (`ai_baseline.py`) | 优化版本 (`ai.py`) |
| :--- | :--- | :--- |
| 开局库 `OPENING_BOOK` | 1,058 条（含 6 条空角 X 位及 `6948368769650253940: (3, 6)`） | 1,052 条（清理 X 位条目，修正为 `(1, 4)`） |
| 根节点避角逻辑 | `if is_corner_move and len(legal_moves) > 1` 盲目惩罚 | 仅在存在非空角 X 位安全替代步 (`has_safe_alt`) 时惩罚 |
| 精确终局求解阈值 | `empty <= 14` | `empty <= 15` |
| 迭代加深深度上限 | `8 / 9 / 10 / 12` | `10 / 12 / 13 / 14 / empty` |

---

## 对战评测结果（20 轮，10 种开局双向执色）

使用 10 种经典开局配置（每种开局交换先后手各对弈 1 局，共 20 局）：

| 单步时限 | `ai` 战绩 (胜/平/负) | 不败率 (胜+平) | 积分 (胜=1, 平=0.5) | 总子数 (越少越优) | 净子优势 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.5s` | 10 / 1 / 9 | 55.0% | 10.5 vs 9.5 | 608 vs 672 | **少 64 子** |
| `1.0s` | 10 / 4 / 6 | **70.0%** | **12.0 vs 8.0** | 617 vs 663 | **少 46 子** |

在 `1.0s` 仿真测试中，`ai.py` 在 **Natural Opening**、**Parallel Opening (d3)** 和 **Perimeter Challenge** 三种开局中均取得 **2-0 双向横扫**。

---

## 快速开始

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

## 平台合规说明

- `ai.py` 仅导入：`time`、`numpy`、`numba`（无 `os`、`sys`、`subprocess`、`threading`、`socket` 等受限模块）。
- 生产代码 `ai.py` 中无 `print()` 输出。
- 模块加载末尾包含 Numba JIT 预热逻辑，减少首步编译耗时。
