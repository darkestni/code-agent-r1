"""
grpo_train.py
=============
Code Agent 的 GRPO 训练主脚本。

⚠️ 需要 GPU + torch + transformers + trl。
   Mac 上只做 import 验证，不实际训练。
   集群上：python train/grpo_train.py --config configs/default.yaml

核心流程：
    1. 读任务数据 → 构造 prompt（含工具描述）
    2. 加载 Qwen2.5-0.5B + tokenizer（可从 SFT checkpoint 继续）
    3. GRPO 在线采样：模型生成轨迹 → 沙箱执行 → 奖励函数打分
    4. GRPOTrainer 更新策略
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "tasks"))

from reward_fn import make_reward_funcs, DEFAULT_WEIGHTS  # noqa: E402
from tools import ToolEnvironment  # noqa: E402
from prompt import build_messages  # noqa: E402
from task_schema import CodeTask  # noqa: E402


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_tasks(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [CodeTask.from_dict(json.loads(l)) for l in f if l.strip()]


def build_prompt_dataset(tasks, max_steps: int = 5):
    """构造 prompt 数据集 + 每条任务对应的 gold（用于沙箱执行验证）。"""
    prompts = []
    task_refs = []
    for t in tasks:
        # 用临时 env 拿工具描述
        env = ToolEnvironment(t, max_steps=max_steps, timeout=3)
        msgs = build_messages(
            buggy_code=t.buggy_code,
            description=t.description,
            tools_desc=env.available_tools_desc,
            max_steps=max_steps,
            func_name=t.func_name,
        )
        # GRPOTrainer 接收字符串 prompt（内部 apply chat template）
        from transformers import AutoTokenizer
        # 这里先存 messages，训练时再格式化
        prompts.append({"messages": msgs, "task_id": t.task_id})
        task_refs.append(t)
    return prompts, task_refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--task-file", default=str(ROOT / "tasks" / "data" / "train.jsonl"))
    ap.add_argument("--sft-checkpoint", default=None,
                    help="SFT 冷启动后的 checkpoint 路径（推荐用，作为 GRPO 起点）")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    model_cfg = cfg["model"]
    grpo_cfg = cfg["grpo"]
    task_cfg = cfg["task"]
    reward_weights = cfg.get("reward_weights", DEFAULT_WEIGHTS)
    seed = cfg["run"]["seed"]

    print("=" * 60)
    print("CodeAgent-R1 · GRPO 训练")
    print("=" * 60)
    model_name = args.sft_checkpoint or model_cfg["name"]
    print(f"模型: {model_name}" + (" (从 SFT 接续)" if args.sft_checkpoint else " (从头)"))
    print(f"输出: {grpo_cfg['output_dir']}")

    # ---- 1. 读任务 ----
    print("\n[1/4] 加载任务数据...")
    tasks = load_tasks(args.task_file)
    print(f"      训练任务: {len(tasks)} 个")

    # ---- 2. 加载模型 ----
    print("\n[2/4] 加载模型与 tokenizer...")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )
    print(f"      模型加载完成")

    if args.smoke_test:
        print("\n[smoke-test] 环境验证通过，跳过训练。")
        # 试一条：让模型尝试解题
        t = tasks[0]
        env = ToolEnvironment(t, max_steps=task_cfg["max_steps"], timeout=cfg["sandbox"]["timeout"])
        msgs = build_messages(
            buggy_code=t.buggy_code, description=t.description,
            tools_desc=env.available_tools_desc, max_steps=task_cfg["max_steps"],
            func_name=t.func_name,
        )
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        out = model.generate(**inputs, max_new_tokens=cfg["eval"]["max_new_tokens"],
                             do_sample=False)
        gen = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        print("      任务:", t.task_id)
        print("      模型输出(前300字):", gen[:300])
        return

    # ---- 3. 构造 prompt 数据 + 注册奖励 ----
    print("\n[3/4] 构造数据与奖励函数...")
    prompts, task_refs = build_prompt_dataset(tasks, max_steps=task_cfg["max_steps"])
    reward_funcs_named = make_reward_funcs(weights=reward_weights, max_steps=task_cfg["max_steps"])
    for name, _ in reward_funcs_named:
        print(f"      奖励项: {name}")

    # ---- 4. GRPO 训练 ----
    print("\n[4/4] 初始化 GRPOTrainer...")
    from trl import GRPOConfig, GRPOTrainer
    import datasets

    output_dir = args.output_dir or grpo_cfg["output_dir"]
    grpo_config = GRPOConfig(
        output_dir=output_dir,
        learning_rate=grpo_cfg["learning_rate"],
        per_device_train_batch_size=grpo_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=grpo_cfg["gradient_accumulation_steps"],
        num_train_epochs=grpo_cfg["num_train_epochs"],
        max_prompt_length=grpo_cfg["max_prompt_length"],
        max_completion_length=grpo_cfg["max_completion_length"],
        num_generations=grpo_cfg["num_generations"],
        temperature=grpo_cfg["temperature"],
        beta=grpo_cfg["beta"],
        save_steps=grpo_cfg["save_steps"],
        logging_steps=grpo_cfg["logging_steps"],
        seed=seed,
        report_to="none",
        log_completions=True,
    )

    # 把 prompt 格式化成字符串（GRPOTrainer 期望字符串 prompt）
    def fmt_prompt(messages):
        return tokenizer.apply_chat_template(
            messages["messages"], tokenize=False, add_generation_prompt=True)

    prompt_strs = [fmt_prompt(p) for p in prompts]
    train_dataset = datasets.Dataset.from_dict({
        "prompt": prompt_strs,
        "task_id": [t.task_id for t in task_refs],
    })

    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=train_dataset,
        reward_funcs=[fn for _, fn in reward_funcs_named],
        processing_class=tokenizer,
    )

    print("\n[start] 开始 GRPO 训练...")
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"\n[done] 保存到 {output_dir}")
    print(f"\n下一步：python eval/evaluate.py --model {output_dir} --task-file tasks/data/eval.jsonl")


if __name__ == "__main__":
    main()
