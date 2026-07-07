"""
reward_fn.py
============
Code Agent 的多维奖励函数 —— 本项目核心创新。

设计理念：
    Code Agent 的好坏不只看"最终测试通过没"，更要看：
        1. 任务是否解决（硬指标）
        2. 工具调用格式是否规范（保证可解析）
        3. 解决效率（用更少步数 = 更聪明的 Agent）
        4. 轨迹自洽（先调用工具调研、再提交，而非瞎猜）
        5. 最终答案是否给出（完整收尾）

每条样本的最终 reward = Σ (单项分 × 权重)。

这套设计直接对应 JD「agentic / reasoning / coding 评测与奖励设计」。
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent"))
from tools import parse_agent_output  # noqa: E402


# ============================================================
# 解析 Agent 完整输出 → 轨迹摘要
# ============================================================
class TrajectoryInfo:
    """Agent 一轮交互的轨迹摘要。"""
    def __init__(self, raw: str, env_result=None):
        self.raw = raw
        self.actions = parse_agent_output(raw)
        self.tool_actions = [a for a in self.actions if a["type"] == "tool"]
        self.answer_actions = [a for a in self.actions if a["type"] == "answer"]
        self.n_steps = len(self.tool_actions)
        self.has_answer = len(self.answer_actions) > 0
        self.tool_names = [a["name"] for a in self.tool_actions]
        self.has_submit = "submit_fix" in self.tool_names
        self.has_investigation = any(n in {"run_code", "read_test"} for n in self.tool_names)
        # env_result: 工具环境的最终状态（submitted/last_result）
        self.task_solved = False
        if env_result is not None:
            self.task_solved = (env_result.submitted and env_result.last_result == "PASS")


def parse_trajectory(text: str, env_result=None) -> TrajectoryInfo:
    return TrajectoryInfo(text, env_result)


# ============================================================
# 单项奖励
# ============================================================
def reward_task_solved(traj: TrajectoryInfo) -> float:
    """任务是否真正解决（测试通过）。"""
    return 5.0 if traj.task_solved else 0.0


def reward_tool_format(traj: TrajectoryInfo) -> float:
    """
    工具调用格式规范性。
    检查：每段是否都有 <think>+<tool> 或 <think>+<answer> 结构。
    """
    if not traj.actions:
        return 0.0
    # 结构化段数比例
    n_well_formed = sum(
        1 for a in traj.actions
        if (a["type"] in ("tool", "answer") and a.get("think"))
    )
    ratio = n_well_formed / max(len(traj.actions), 1)
    return 1.0 if ratio >= 0.8 else (0.5 if ratio >= 0.5 else 0.0)


def reward_efficiency(traj: TrajectoryInfo, max_steps: int = 5) -> float:
    """
    效率奖励：用更少步数解决 = 更高分。
    1 步解决 → 1.0；用满 max_steps → 0.2；未解决 → 0。
    """
    if not traj.task_solved:
        return 0.0
    if traj.n_steps <= 0:
        return 0.0
    # 线性衰减：1步=1.0, max_steps步=0.2
    ratio = 1.0 - 0.8 * (traj.n_steps - 1) / max(max_steps - 1, 1)
    return max(0.2, ratio)


def reward_trajectory_coherent(traj: TrajectoryInfo) -> float:
    """
    轨迹自洽性：
    - 好轨迹：先调研(run_code/read_test) → 再 submit_fix → answer 收尾
    - 差轨迹：直接 submit_fix 瞎猜，或 submit_fix 后不收尾
    """
    if not traj.actions:
        return 0.0
    score = 0.0
    # 有调研步骤
    if traj.has_investigation:
        score += 0.4
    # 调研在提交之前（如果有提交）
    if traj.has_submit and traj.has_investigation:
        inv_idx = next((i for i, a in enumerate(traj.actions)
                        if a["type"] == "tool" and a["name"] in {"run_code", "read_test"}), None)
        sub_idx = next((i for i, a in enumerate(traj.actions)
                        if a["type"] == "tool" and a["name"] == "submit_fix"), None)
        if inv_idx is not None and sub_idx is not None and inv_idx < sub_idx:
            score += 0.4
    # 有 answer 收尾
    if traj.has_answer:
        score += 0.2
    return min(1.0, score)


def reward_answer_present(traj: TrajectoryInfo) -> float:
    """是否给出最终修复说明。"""
    return 1.0 if traj.has_answer else 0.0


# ============================================================
# 组合奖励
# ============================================================
DEFAULT_WEIGHTS = {
    "task_solved": 5.0,
    "tool_format": 0.5,
    "efficiency": 1.0,
    "trajectory_coherent": 2.0,   # 加大权重：鼓励先调研再提交，惩罚瞎猜
    "answer_present": 0.5,
}


def compute_reward(completion: str, env_result=None, weights: dict = None,
                   max_steps: int = 5) -> tuple:
    """
    计算单条样本最终 reward。

    Args:
        completion: Agent 的完整输出文本
        env_result: 工具环境的最终状态（含 task_solved 信息）
        weights: 各项权重
        max_steps: 最大步数（用于效率计算）

    Returns:
        (total_reward, breakdown_dict)
    """
    w = weights or DEFAULT_WEIGHTS
    traj = parse_trajectory(completion, env_result)

    items = {
        "task_solved": reward_task_solved(traj),
        "tool_format": reward_tool_format(traj),
        "efficiency": reward_efficiency(traj, max_steps),
        "trajectory_coherent": reward_trajectory_coherent(traj),
        "answer_present": reward_answer_present(traj),
    }
    total = sum(items[k] * w[k] for k in w)
    return total, items


# ============================================================
# TRL GRPOTrainer 接口适配
# ============================================================
def make_reward_funcs(weights: dict = None, max_steps: int = 5):
    """
    返回 reward 函数列表，供 GRPOTrainer 使用。
    适用于：在线 RL 时 GRPO 自己采样、在沙箱里执行、再用本函数打分。
    """
    w = weights or DEFAULT_WEIGHTS

    def _wrap(key, fn):
        def _f(prompts, completions, **kw):
            # 在线训练时 env_results 通过 kw 传入
            env_results = kw.get("env_results")
            out = []
            for i, comp in enumerate(completions):
                env_r = env_results[i] if env_results else None
                traj = parse_trajectory(comp, env_r)
                out.append(fn(traj, max_steps) * w[key] if key == "efficiency" else fn(traj) * w[key])
            return out
        return _f

    return [
        ("task_solved", _wrap("task_solved", lambda t, ms=5: reward_task_solved(t))),
        ("tool_format", _wrap("tool_format", lambda t, ms=5: reward_tool_format(t))),
        ("efficiency", _wrap("efficiency", reward_efficiency)),
        ("trajectory_coherent", _wrap("trajectory_coherent", lambda t, ms=5: reward_trajectory_coherent(t))),
        ("answer_present", _wrap("answer_present", lambda t, ms=5: reward_answer_present(t))),
    ]


# ============================================================
# 自测
# ============================================================
class MockEnvResult:
    def __init__(self, submitted, last_result):
        self.submitted = submitted
        self.last_result = last_result


if __name__ == "__main__":
    print("=" * 60)
    print("Code Agent 奖励函数自测")
    print("=" * 60)

    # case 1: 完美轨迹
    perfect = """<think>题目要返回和，先看测试</think>
<tool>read_test: </tool>

<think>测试要 add(1,2)==3，但代码是 a-b</think>
<tool>run_code: print(add(1,2))</tool>

<think>果然返回 -1，bug 确认</think>
<tool>submit_fix: def add(a, b):\n    return a + b</tool>

<think>测试通过</think>
<answer>将减号改为加号</answer>"""
    env_pass = MockEnvResult(submitted=True, last_result="PASS")

    # case 2: 瞎猜没测试，但碰巧对了
    lucky = """<think>猜一下</think>
<tool>submit_fix: def add(a, b):\n    return a + b</tool>

<answer>改了</answer>"""
    env_pass2 = MockEnvResult(submitted=True, last_result="PASS")

    # case 3: 没解决
    fail = """<think>看不懂</think>
<tool>run_code: print(add(1,2))</tool>"""
    env_fail = MockEnvResult(submitted=False, last_result=None)

    # case 4: 格式乱
    bad_fmt = "我觉得应该改成加号，就这样。"
    env_bad = MockEnvResult(submitted=False, last_result=None)

    cases = [
        ("完美轨迹(3步+调研+收尾)", perfect, env_pass, "高分"),
        ("瞎猜但碰巧对了", lucky, env_pass2, "中分(效率+轨迹扣分)"),
        ("没解决", fail, env_fail, "低分"),
        ("格式乱", bad_fmt, env_bad, "低分"),
    ]

    for desc, comp, env, expect in cases:
        total, items = compute_reward(comp, env, max_steps=5)
        print(f"\n【{desc}】 预期={expect}")
        print(f"  reward = {total:+.3f}")
        for k, v in items.items():
            print(f"    {k:24s}: {v:+.2f} × {DEFAULT_WEIGHTS[k]:+.2f}")
