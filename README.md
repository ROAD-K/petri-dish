# Petri Dish：小模型 × 沙盒执行 × 外部裁判进化实验

不训练、不更新模型权重，把本地小模型（Qwen2.5-1.5B）放进 **“提出候选 → 沙盒执行 → 外部裁判打分 → 进化筛选”** 的闭环里，检验它在 2048 策略与在线装箱（对标 FunSearch 基准）上的表现。

本仓库保留了实验过程中的全部原始脚本与结果存档（包含成功结果，也包含未打败基线的负结果），代码零第三方依赖（纯 Python 标准库 + 本机 Ollama HTTP 接口）。

---

## 1. 运行环境

- Python 3.10+（代码仅使用标准库，`pip install` 无需安装任何包）。
- 仅运行沙盒测试：不需要模型，直接运行即可。
- 运行进化实验：需要本机安装并启动 [Ollama](https://ollama.com/)，默认模型为 `qwen2.5:1.5b`（脚本内写死访问 `http://127.0.0.1:11434`，模型名在各脚本顶部的 `MODEL` 常量里可改）。

```bash
ollama pull qwen2.5:1.5b
```

> 显存提示：脚本默认让 Ollama 走 GPU（`num_gpu: 99`）。如果你的 GPU 正在跑训练，请先把脚本里的 `num_gpu` 改成 `0`（纯 CPU），避免抢占训练显存。

---

## 2. 文件说明（原始脚本均在根目录，相互 import 关系保持原样）

### 函数级代码沙盒（核心组件）

| 文件 | 作用 |
|---|---|
| `sandbox.py` | 父进程调度器：每个候选函数独享一个隔离子进程（`python -I -S -B`），4 路并发执行；环境变量脱敏、独立临时目录、OS 硬超时强杀 |
| `sandbox_worker.py` | 子进程入口：AST 白名单静态检查（禁 `import`、`while`、`**`、下划线属性等）+ 最小内置函数运行时 + 在线装箱物理引擎 |
| `test_sandbox_attacks.py` | 13 项越狱与容错攻击测试（偷环境变量、读文件、`__class__` 逃逸、死循环、递归炸弹、篡改输入副本等）。**不需要 Ollama，可直接运行：** |

```bash
python test_sandbox_attacks.py
```

**安全声明**：本地 Python 沙盒用于隔离模型常见的语法错误、死循环与误操作，不等同于云厂商多租户安全隔离边界，请勿直接暴露为公网匿名代码执行接口。

### 2048 策略进化实验

| 文件 | 说明 | 运行 |
|---|---|---|
| `petri.py` | 2048 引擎 + 公式 AST 沙盒 + 第一轮朴素混合进化 | `python petri.py` |
| `petri_lineage.py` | 控制变量对照：纯 LLM 变异组 vs 纯 GA 改数字组（隔离变异算子） | `python petri_lineage.py` |
| `petri_hybrid.py` | 容错解析 + 混合进化（LLM 结构跳变 + GA 数值微调）——**2048 最佳结果脚本** | `python petri_hybrid.py` |

### 在线装箱与函数级代码进化（对标 FunSearch）

装箱基准与接口对齐自 Romera-Paredes et al.（*Nature*, 2024）与 Herrmann & Pallez（2026, arXiv:2510.27353）的复核参数：容量 150 + `Uniform(20,100)`，以及容量 100 + `Weibull(3.0, 45)`。

| 文件 | 说明 | 运行 |
|---|---|---|
| `code_petri.py` | 自由函数代码进化 v1（含 N=120 低保真粗筛与 `code_prompt` / `extract_functions` 等公共函数；其余装箱脚本会 import 它） | `python code_petri.py` |
| `code_petri_v2.py` | 自由函数代码进化 v2（取消 N=120 粗筛、全局名人堂） | `python code_petri_v2.py` |
| `code_petri_islands.py` | 三岛独立自由代码进化（Island-based Evolution） | `python code_petri_islands.py` |
| `param_evo.py` | 分段函数骨架进化（模型只输出分段阈值表，拼装成 `priority` 函数后送沙盒）——**装箱主结果脚本** | `python param_evo.py` |

---

## 3. 主要实验结果（存档位于 `results/`）

### 2048（20 局从未见过的种子 10000~10019 盲测）

| 策略 | 盲测均分 | 盲测中位数 | 最大方块 | 达成 ≥1024 的局数 |
|---|---|---|---|---|
| 随机乱走 | 855.4 | 780 | <1024 | 0 / 20 |
| 人类初始公式 | 3694.0 | 3136 | 512 | 0 / 20 |
| 纯 LLM 变异 | 4089.0 | 3308 | 512 | 0 / 20 |
| 纯 GA 改数字 | 4163.8 | 4364 | 512 | 0 / 20 |
| **混合进化（`petri_hybrid.py`）** | **7479.2** | **6504** | **1024** | **6 / 20** |

进化出的最佳公式：
`29.64*empty - 5*mono - 10*rough + 55*merge + 28*corner_e + 2*max_e`

### 在线装箱

1. **引擎精度核验**：沙盒评测 Best Fit / `c12` / `ab-FF` 的箱数比值与文献一致（如 `ab-FF(5,24)/BestFit = 0.9791` 对文献 `0.979`；`ab-WF(1,21)/BestFit = 0.96740` 对文献 `0.967`）。
2. **自由函数代码进化（负结果）**：在 `code_petri_v2.py`（24 代，112 个独立函数）与三岛进化中，1.5B 自由编写 Python 函数未能稳定击败 Best Fit（最佳非平凡变体在盲测上比值为 `0.99998`，与 Best Fit 属统计平局）。分析原因：模型先验锚定 Best Fit、跨山谷变异体被贪心淘汰、以及样本预算与文献所用 PaLM-2 Codey 的百万级采样相差多个数量级。
3. **分段函数骨架进化（正结果，`param_evo.py`）**：同一沙盒、同一模型，只改为固定分段函数骨架、进化阈值表 `[(4.4, 79.894), (10.5, 20.671), (25.8, -43.104), (999, 40)]`：

| 测试集（盲测） | 进化分段表比值（越小越好） | 相对 Best Fit 节省箱数 | 文献 `ab-WF(1,21)` 比值 |
|---|---|---|---|
| 同分布 Weibull(3,45)，N=2000 | **0.98103** | 955 箱（省 1.90%） | 0.97019 |
| 同分布 Weibull(3,45)，N=5000 | **0.98114** | 789 箱 | 0.96740 |
| 陌生尺度 Weibull(3,30)（OOD） | 0.99845 | 51 箱（基本打平） | 0.98479 |
| 陌生分布 Uniform(20,100)（OOD） | 1.00104 | -60 箱（略输基线） | 1.00629 |

最后一组 OOD 结果同时说明：**进化策略对训练分布存在特化（过拟合）**，陌生分布上收益会缩水甚至消失。

### `results/` 目录文件索引

- `evolution_log.json` / `hybrid_result.json` / `lineage_result.json` / `raw_llm_responses.json`：2048 各轮实验的 JSON 记录与 LLM 原始输出。
- `code_evolution_result.json` / `code_evolution_v2_result.json` / `code_raw_llm.json` / `code_v2_state.json` / `island_result.json` / `island_state.json`：装箱各轮自由代码进化记录与模型原始输出。
- `param_evo_result.json` / `param_best_table.json` / `best_evolved_function*.py` / `island_best_code.py`：分段骨架进化结果与进化出的代码/参数快照。

---

## 4. 诚实复现说明

进化脚本中的 LLM 采样温度大于 0（0.9~1.2），因此**重跑进化时的具体变异路径会有随机波动，不会逐字生成同一份存档代码**；但：
- 盲测种子是固定的，用存档中的公式或函数代码在相同种子上重算，结果完全确定（已核对 `results/` 存档数字一致）。
- 这些脚本记录了真实的研究迭代过程，其中包含早期版本的实验设计缺陷（如 `code_petri.py` 的 N=120 粗筛在文献 H1 现象下会误伤好策略），保留原样供审计与参考。

## 5. 参考资料

- Romera-Paredes et al., 2024, *Mathematical discoveries from program search with large language models*, Nature 625, 468–475. https://www.nature.com/articles/s41586-023-06924-6
- Herrmann & Pallez, 2026, *An In-depth Study of LLM Contributions to the Bin Packing Problem*, arXiv:2510.27353. https://arxiv.org/html/2510.27353v2
- 本仓库代码采用 MIT 许可证。进化脚本调用的 Qwen2.5 模型本身遵循其官方 Apache-2.0 许可证，仓库内不包含任何模型权重。
