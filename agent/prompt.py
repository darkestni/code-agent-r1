"""
prompt.py
=========
Code Agent 的 system prompt + 任务 prompt 构造。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


SYSTEM_PROMPT_TEMPLATE = """你是一个专业的 Python 代码调试 Agent。你的任务是分析有 bug 的代码，通过调用工具定位 bug，最终提交修复并让测试通过。

{tools_desc}

输出格式要求（严格遵守）：

每一步你必须按以下格式输出：

<think>
你的推理：分析代码、定位 bug 的思考过程。
</think>
<tool>
工具调用，格式为「工具名: 输入」
</tool>

当你确信修复完成、测试通过后，用 answer 结束：

<think>
总结：bug 是什么，你怎么修复的。
</think>
<answer>
对修复的简短说明（一句话）。
</answer>

规则：
1. 先调用 run_code 或 read_test 理解问题，再 submit_fix。
2. submit_fix 必须是完整的函数定义（def 开头）。
3. 测试通过后，必须输出 <answer> 收尾。
4. 最多 {max_steps} 步，要高效。"""


def build_system_prompt(tools_desc: str, max_steps: int = 5) -> str:
    return SYSTEM_PROMPT_TEMPLATE.format(tools_desc=tools_desc, max_steps=max_steps)


def build_task_prompt(buggy_code: str, description: str, func_name: str = "") -> str:
    """构造用户侧的任务 prompt。"""
    return f"""下面是一段有 bug 的 Python 代码：

```python
{buggy_code}
```

任务说明：{description}

请通过调用工具分析问题，找到并修复 bug，使测试用例通过。"""


def build_messages(buggy_code: str, description: str, tools_desc: str,
                   max_steps: int = 5, func_name: str = "") -> list:
    """构造完整 chat messages。"""
    return [
        {"role": "system", "content": build_system_prompt(tools_desc, max_steps)},
        {"role": "user", "content": build_task_prompt(buggy_code, description, func_name)},
    ]


if __name__ == "__main__":
    msg = build_messages(
        buggy_code="def add(a, b):\n    return a - b",
        description="应该返回和，但结果不对",
        tools_desc="（工具描述略）",
        max_steps=5,
    )
    for m in msg:
        print(f"--- {m['role']} ---")
        print(m["content"][:200] + "...")
        print()
