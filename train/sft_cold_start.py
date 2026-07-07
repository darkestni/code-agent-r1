"""
sft_cold_start.py
=================
SFT 冷启动：用「正确代码 + 标准调试轨迹」构造 SFT 数据，
教小模型基本的工具调用格式，再接 GRPO 优化质量。

为什么需要：
    Qwen2.5-0.5B 不会天然按 <think>/<tool>/<answer> 格式输出。
    直接 GRPO 从零学格式，奖励信号太稀疏，训练不收敛。
    先用 SFT 让模型"会基本格式"，再用 GRPO "优化策略"。
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tasks"))
sys.path.insert(0, str(ROOT / "agent"))

from task_schema import CodeTask  # noqa: E402
from prompt import build_messages  # noqa: E402
from tools import ToolEnvironment  # noqa: E402


def generate_sft_sample(task: CodeTask, max_steps: int = 5) -> dict:
    """
    用「正确代码」生成一条标准的 SFT 调试轨迹。
    让模型学到：先 read_test → run_code 观察错误 → submit_fix 正确版 → answer。
    """
    env = ToolEnvironment(task, max_steps=max_steps, timeout=3)
    tools_desc = env.available_tools_desc
    messages = build_messages(
        buggy_code=task.buggy_code,
        description=task.description,
        tools_desc=tools_desc,
        max_steps=max_steps,
        func_name=task.func_name,
    )

    # 构造标准 completion（基于正确代码的"教学版"轨迹）
    # 1. 看测试
    # 2. 运行 buggy 代码观察错误
    # 3. 提交正确代码
    # 4. 收尾
    completion = f"""<think>先看测试用例，了解正确行为应该是什么。</think>
<tool>read_test: </tool>

<think>测试要求 {task.func_name} 满足这些断言。现在运行 buggy 代码观察实际行为。</think>
<tool>run_code: {task.buggy_code}
try:
    exec(r'''
{task.test_code}
''')
except Exception as e:
    print(type(e).__name__, e)</tool>

<think>buggy 代码运行后不符合测试，根据测试要求提交修复。</think>
<tool>submit_fix: {task.correct_code}</tool>

<think>测试通过，修复完成。</think>
<answer>修复了 {task.func_name} 中的 bug，使测试用例全部通过。</answer>"""

    return {
        "messages": messages,
        "completion": completion,
        "task_id": task.task_id,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-file", default=str(ROOT / "tasks" / "data" / "train.jsonl"))
    ap.add_argument("--output", default=str(ROOT / "tasks" / "data" / "sft.jsonl"))
    ap.add_argument("--num", type=int, default=500)
    args = ap.parse_args()

    with open(args.task_file, "r", encoding="utf-8") as f:
        tasks = [CodeTask.from_dict(json.loads(l)) for l in f if l.strip()]
    tasks = tasks[: args.num]

    out_dir = Path(args.output).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    n_ok = 0
    with open(args.output, "w", encoding="utf-8") as f:
        for t in tasks:
            try:
                sample = generate_sft_sample(t)
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                n_ok += 1
            except Exception as e:
                print(f"[skip] {t.task_id}: {e}")

    print(f"[done] SFT 数据: {n_ok} 条 → {args.output}")
    print(f"       下一步：用此数据做 SFT，再接 GRPO。")


if __name__ == "__main__":
    main()
