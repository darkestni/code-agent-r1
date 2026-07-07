# CodeAgent-R1

> 让小模型学会"像程序员一样调试代码"的 Agent —— GRPO 优化的 Code Agent 训练实践。
> Qwen2.5-0.5B + 工具调用 + 多轮执行轨迹 + 强化学习。

---

## 这是什么

一个会**真实运行代码、看报错、迭代修复 bug** 的 AI Agent。它不是"猜答案",而是:

1. **分析**有 bug 的代码,推理可能的错误
2. **调用工具**真实运行代码,拿到执行结果/报错
3. **根据反馈**调整修复策略
4. **提交修复**,通过测试用例验证
5. 整个过程形成**多轮执行轨迹**(agentic trajectory)

用 **GRPO** 强化学习优化 Agent 的工具调用策略——让模型学会"什么时候运行、什么时候提交、怎么读懂报错"。

这套"工具调用 + 多轮执行 + RL 优化"的范式,正是 SWE-bench、OpenAI Codex、Devin 等 Code Agent 的核心技术路线。

---

## 方法论

### Agent 工具调用循环

```
┌─────────────────────────────────────────────────┐
│  Agent 循环(最多 N 步)                          │
│                                                  │
│  分析代码 → <think>...</think>                   │
│          → <tool>run_code</tool> → 执行结果      │
│          → <think>看到报错,定位 bug</think>      │
│          → <tool>submit_fix</tool> → 测试结果    │
│          → <answer>修复说明</answer>             │
└─────────────────────────────────────────────────┘
```

### 工具集

| 工具 | 作用 | 输入 | 输出 |
|------|------|------|------|
| `run_code` | 在沙箱里运行 Python 代码 | 代码字符串 | stdout / stderr / 报错 |
| `read_test` | 查看测试用例 | — | 测试断言 |
| `submit_fix` | 提交修复后的函数 | 修复后的代码 | PASS / FAIL + 错误信息 |

### 奖励函数(多维)

| 奖励项 | 作用 |
|--------|------|
| `task_solved` | 测试用例是否通过(+5 / 0) |
| `tool_format` | 工具调用格式是否规范(+0.5 / 0) |
| `efficiency` | 用更少步骤解决的奖励(鼓励高效) |
| `trajectory_coherent` | 轨迹是否自洽(运行后才提交修复) |
| `answer_present` | 最终是否给出修复说明 |

---

## 目录结构

```
code-agent-r1/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/default.yaml
├── sandbox/
│   └── executor.py          ← 代码沙箱(安全执行 Python)
├── tasks/
│   ├── task_schema.py        ← 任务数据结构
│   ├── bug_dataset.py        ← bug 修复任务数据集(内置+生成)
│   └── data/                 ← 任务 JSONL(运行后生成)
├── agent/
│   ├── prompt.py             ← Agent system prompt + 工具描述
│   └── tools.py              ← 工具实现(对接沙箱)
├── train/
│   ├── reward_fn.py          ← 多维奖励函数
│   ├── grpo_train.py         ← GRPO 训练主脚本
│   └── sft_cold_start.py     ← SFT 冷启动(教基本工具格式)
├── eval/
│   └── evaluate.py           ← SWE-bench 式自动评分
├── scripts/
│   ├── run_all.sh            ← 集群一键启动
│   └── run_local_small.sh    ← Mac 本地走通
└── results/
    └── experiment_template.md
```

---

## 快速开始

### 环境

```bash
pip install -r requirements.txt
```

需要 Python 3.10+,GPU 训练需 CUDA + ≥10GB 显存(0.5B 模型)。

### 本地走通(Mac / CPU)

```bash
bash scripts/run_local_small.sh
```

验证:沙箱执行 + 任务数据 + 工具调用 + 奖励函数 + 评测 全链路通。**不训练**。

### 集群训练(GPU)

```bash
bash scripts/run_all.sh
```

依次:生成任务数据 → SFT 冷启动 → GRPO 训练 → 训前训后评测。

---

## 关于本项目

- 本项目是 **赵勋(@darkestni)的个人独立项目**。
- 受 DeepSeek-R1、SWE-bench、OpenAI Codex 等"Code Agent + RL"技术路线启发。
- 全部代码(沙箱、工具集、任务数据、奖励函数、训练评测)由赵勋独立编写。
- 训练框架使用 HuggingFace TRL GRPOTrainer。
- 若引用本仓库,请引用为:*赵勋, CodeAgent-R1, GitHub, 2026.*

## 致谢

- 方法思路启发:DeepSeek-R1 的 RL 范式、SWE-bench 的 Code Agent 评测。
- 训练框架:[HuggingFace TRL](https://github.com/huggingface/trl)。
- 基座模型:Qwen2.5。

## License

MIT
