"""
evaluate.py
===========
Code Agent 评测：让模型解决 eval 任务集，统计解决率与轨迹质量。
SWE-bench 式自动评分（测试用例自动判定 PASS/FAIL）。

支持两种后端：
    1. 本地模型（--model）→ 集群 GPU
    2. 离线模拟（--offline）→ Mac 走通流程

用法：
    python eval/evaluate.py --model outputs/grpo_run --task-file tasks/data/eval.jsonl
    python eval/evaluate.py --offline --task-file tasks/data/eval.jsonl
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "tasks"))

from reward_fn import parse_trajectory  # noqa: E402
from tools import ToolEnvironment, parse_agent_output  # noqa: E402
from prompt import build_messages  # noqa: E402
from task_schema import CodeTask  # noqa: E402


def load_tasks(path):
    with open(path, "r", encoding="utf-8") as f:
        return [CodeTask.from_dict(json.loads(l)) for l in f if l.strip()]


# ============================================================
# 单任务求解（带工具调用循环）
# ============================================================
def solve_task_with_model(model, tokenizer, task, max_steps=5, max_new_tokens=768, timeout=5):
    """让模型 + 工具环境协作解决一个任务，返回 (轨迹, 是否解决)。"""
    env = ToolEnvironment(task, max_steps=max_steps, timeout=timeout)
    msgs = build_messages(
        buggy_code=task.buggy_code, description=task.description,
        tools_desc=env.available_tools_desc, max_steps=max_steps,
        func_name=task.func_name,
    )

    # 单轮生成（0.5B 不做多轮工具循环，让它一次输出完整轨迹）
    # 进阶版可做多轮：解析每次输出，注入工具结果，继续生成
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    import torch
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=tokenizer.pad_token_id)
    completion = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    # 模拟工具执行：解析轨迹，执行每个 tool，得到 env 状态
    actions = parse_agent_output(completion)
    for a in actions:
        if a["type"] == "tool":
            env.call_tool(a["name"], a["input"])
            if env.steps_used >= max_steps:
                break

    solved = env.submitted and env.last_result == "PASS"
    return completion, solved, env


def solve_task_offline(task, max_steps=5):
    """离线模拟：用规则生成"合理"轨迹，走通流程用。"""
    # 启发式：直接提交正确代码（模拟"完美 Agent"）
    env = ToolEnvironment(task, max_steps=max_steps, timeout=3)
    completion = f"""<think>分析代码与测试。</think>
<tool>read_test: </tool>

<think>提交修复。</think>
<tool>submit_fix: {task.correct_code}</tool>

<think>测试通过。</think>
<answer>修复完成。</answer>"""
    actions = parse_agent_output(completion)
    for a in actions:
        if a["type"] == "tool":
            env.call_tool(a["name"], a["input"])
    solved = env.submitted and env.last_result == "PASS"
    return completion, solved, env


# ============================================================
# 评测指标
# ============================================================
def evaluate(tasks, completions, solved_flags, envs):
    n = len(tasks)
    n_solved = sum(solved_flags)
    solve_rate = n_solved / n if n else 0

    # 轨迹质量
    n_with_answer = 0
    n_with_investigation = 0
    step_counts = []
    for comp, env in zip(completions, envs):
        traj = parse_trajectory(comp, env)
        if traj.has_answer:
            n_with_answer += 1
        if traj.has_investigation:
            n_with_investigation += 1
        step_counts.append(traj.n_steps)

    avg_steps = sum(step_counts) / n if n else 0

    # 按 bug 类型统计解决率
    by_type = {}
    for t, s in zip(tasks, solved_flags):
        by_type.setdefault(t.bug_type, []).append(s)

    return {
        "n": n,
        "solve_rate": solve_rate,
        "n_solved": n_solved,
        "answer_rate": n_with_answer / n if n else 0,
        "investigation_rate": n_with_investigation / n if n else 0,
        "avg_steps": avg_steps,
        "by_bug_type": {k: sum(v) / len(v) for k, v in by_type.items()},
    }


def print_report(title, m, show_cases=3, tasks=None, completions=None, solved=None):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")
    print(f"  任务数:          {m['n']}")
    print(f"  解决率 Solve:    {m['solve_rate']:.2%} ({m['n_solved']}/{m['n']})")
    print(f"  有 answer 收尾:  {m['answer_rate']:.2%}")
    print(f"  有调研步骤:      {m['investigation_rate']:.2%}")
    print(f"  平均步数:        {m['avg_steps']:.2f}")
    print(f"  按 bug 类型解决率:")
    for bt, rate in m["by_bug_type"].items():
        print(f"    {bt:20s}: {rate:.2%}")

    if tasks and completions and solved:
        print(f"\n  --- 前 {show_cases} 条样例 ---")
        for i in range(min(show_cases, len(tasks))):
            print(f"\n  [{i+1}] {tasks[i].task_id} bug_type={tasks[i].bug_type} solved={solved[i]}")
            print(f"      buggy: {tasks[i].buggy_code[:60]}...")
            print(f"      输出:  {completions[i].replace(chr(10), ' | ')[:100]}")


# ============================================================
# 主入口
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--task-file", default=str(ROOT / "tasks" / "data" / "eval.jsonl"))
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--baseline-model", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--max-steps", type=int, default=5)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    tasks = load_tasks(args.task_file)
    print(f"[info] 加载评测集: {len(tasks)} 个任务")

    results = {}

    if args.offline:
        completions, solved, envs = [], [], []
        for t in tasks:
            c, s, e = solve_task_offline(t, max_steps=args.max_steps)
            completions.append(c); solved.append(s); envs.append(e)
        m = evaluate(tasks, completions, solved, envs)
        print_report("离线模拟评测（走通用）", m, 3, tasks, completions, solved)
        results["offline"] = m
    else:
        if not args.model:
            print("[fatal] 非 offline 必须指定 --model")
            sys.exit(1)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from tqdm import tqdm

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
        model.eval()

        completions, solved, envs = [], [], []
        for t in tqdm(tasks, desc="求解中"):
            c, s, e = solve_task_with_model(
                model, tokenizer, t,
                max_steps=args.max_steps, max_new_tokens=args.max_new_tokens)
            completions.append(c); solved.append(s); envs.append(e)
        m = evaluate(tasks, completions, solved, envs)
        print_report(f"模型评测: {args.model}", m, 3, tasks, completions, solved)
        results[args.model] = m

        if args.baseline_model:
            b_tok = AutoTokenizer.from_pretrained(args.baseline_model, trust_remote_code=True)
            if b_tok.pad_token is None:
                b_tok.pad_token = b_tok.eos_token
            b_model = AutoModelForCausalLM.from_pretrained(
                args.baseline_model, torch_dtype=torch.bfloat16,
                device_map="auto", trust_remote_code=True)
            b_model.eval()
            b_comp, b_solved, b_envs = [], [], []
            for t in tqdm(tasks, desc="baseline"):
                c, s, e = solve_task_with_model(
                    b_model, b_tok, t, max_steps=args.max_steps, max_new_tokens=args.max_new_tokens)
                b_comp.append(c); b_solved.append(s); b_envs.append(e)
            bm = evaluate(tasks, b_comp, b_solved, b_envs)
            print_report(f"Baseline: {args.baseline_model}", bm, 0)
            results[args.baseline_model] = bm

            print(f"\n{'=' * 60}\n  训前 vs 训后\n{'=' * 60}")
            print(f"  {'指标':<16} {'Baseline':>12} {'After GRPO':>12} {'变化':>10}")
            for k in ["solve_rate", "answer_rate", "investigation_rate"]:
                print(f"  {k:<16} {bm[k]:>12.2%} {m[k]:>12.2%} {m[k]-bm[k]:>+10.2%}")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n[done] 结果保存到 {args.output}")


if __name__ == "__main__":
    main()
