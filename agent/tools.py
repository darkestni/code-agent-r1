"""
tools.py
========
Agent 可调用的工具集。每个工具接收输入，返回执行结果。

工具列表：
    - run_code(code):     在沙箱运行代码，返回输出/报错
    - read_test():        查看当前任务的测试用例
    - submit_fix(code):   提交修复后的函数定义，运行测试判定 PASS/FAIL
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sandbox"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tasks"))

from executor import execute_code, run_test  # noqa: E402
from task_schema import CodeTask  # noqa: E402


class ToolEnvironment:
    """
    一个任务的工具执行环境。
    每个任务实例化一个，持有当前任务上下文（测试用例、提交记录等）。
    """

    def __init__(self, task: CodeTask, max_steps: int = 5, timeout: int = 5):
        self.task = task
        self.max_steps = max_steps
        self.timeout = timeout
        self.steps_used = 0
        self.submitted = False
        self.last_result = None

    # ---- 工具实现 ----
    def run_code(self, code: str) -> str:
        """运行任意 Python 代码（沙箱内）。"""
        self.steps_used += 1
        result = execute_code(code, timeout=self.timeout)
        return result.short_output()

    def read_test(self) -> str:
        """查看测试用例。"""
        self.steps_used += 1
        return f"测试用例：\n{self.task.test_code}"

    def submit_fix(self, fixed_code: str) -> str:
        """提交修复后的函数定义，运行测试。"""
        self.steps_used += 1
        self.submitted = True
        passed, msg = run_test(fixed_code, self.task.test_code, timeout=self.timeout)
        self.last_result = "PASS" if passed else "FAIL"
        return msg

    # ---- 工具分派（按 Agent 输出的 tool 调用解析）----
    def call_tool(self, tool_name: str, tool_input: str) -> str:
        """根据工具名调用对应方法。"""
        if tool_name == "run_code":
            return self.run_code(tool_input)
        elif tool_name == "read_test":
            return self.read_test()
        elif tool_name == "submit_fix":
            return self.submit_fix(tool_input)
        else:
            return f"[错误] 未知工具：{tool_name}。可用工具：run_code / read_test / submit_fix"

    @property
    def available_tools_desc(self) -> str:
        """工具描述（写进 system prompt）。"""
        return """你可以调用以下工具来完成任务（每次调用算一步，最多 {max_steps} 步）：

1. run_code
   作用：在安全沙箱里运行 Python 代码，返回 stdout / 报错。
   输入：要运行的 Python 代码字符串。
   场景：验证你对 bug 的猜测、运行 buggy 代码观察实际行为。

2. read_test
   作用：查看当前任务的测试用例（assert 语句）。
   输入：无。
   场景：了解"正确行为应该是什么"，定位 bug。

3. submit_fix
   作用：提交你修复后的完整函数定义，自动运行测试判定 PASS/FAIL。
   输入：修复后的完整函数代码（必须是 def 开头的完整定义）。
   场景：你确信找到了 bug，提交最终修复。
""".format(max_steps=self.max_steps)


# ============================================================
# 解析 Agent 输出（提取 think / tool / answer）
# ============================================================
import re


def parse_agent_output(text: str) -> list:
    """
    解析 Agent 的多段输出，返回 action 列表。

    每段格式：
        <think>推理内容</think>
        <tool>tool_name: tool_input</tool>
    或
        <think>推理内容</think>
        <answer>最终修复说明</answer>

    返回：[{"type": "tool"|"answer", "think": ..., "name": ..., "input": ...}, ...]
    """
    actions = []
    # 找所有 <think>...</think> + (<tool>...</tool> 或 <answer>...</answer>) 对
    pattern = r"<think>(.*?)</think>\s*(?:<tool>(.*?)</tool>|<answer>(.*?)</answer>)"
    for m in re.finditer(pattern, text, re.DOTALL):
        think = m.group(1).strip()
        tool_content = m.group(2)
        answer_content = m.group(3)
        if tool_content is not None:
            # 解析 "tool_name: tool_input"
            tool_content = tool_content.strip()
            if ":" in tool_content:
                name, inp = tool_content.split(":", 1)
                name = name.strip()
                inp = inp.strip()
            else:
                name = tool_content
                inp = ""
            actions.append({"type": "tool", "think": think, "name": name, "input": inp})
        elif answer_content is not None:
            actions.append({"type": "answer", "think": think, "input": answer_content.strip()})
    return actions


# ============================================================
# 自测
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("工具环境 + 输出解析 自测")
    print("=" * 60)

    # 构造一个任务
    task = CodeTask(
        task_id="test",
        description="测试任务",
        buggy_code="def add(a, b):\n    return a - b",
        correct_code="def add(a, b):\n    return a + b",
        test_code="assert add(1,2)==3",
        func_name="add",
    )

    env = ToolEnvironment(task, max_steps=5, timeout=3)

    print("\n【read_test】")
    print(env.read_test())

    print("\n【run_code: 运行 buggy 代码】")
    print(env.run_code("def add(a,b):\n    return a-b\nprint(add(1,2))"))

    print("\n【submit_fix: 提交错误修复】")
    print(env.submit_fix("def add(a, b):\n    return a * b"))

    print("\n【submit_fix: 提交正确修复】")
    print(env.submit_fix("def add(a, b):\n    return a + b"))

    print("\n状态: steps_used={}, submitted={}, last_result={}".format(
        env.steps_used, env.submitted, env.last_result))

    # 测试解析
    print("\n" + "=" * 60)
    print("Agent 输出解析测试")
    print("=" * 60)
    sample = """<think>题目说返回和，但代码是减号，先运行确认</think>
<tool>run_code: print(add(1,2))</tool>

<think>果然返回 -1，bug 是运算符错了</think>
<tool>submit_fix: def add(a, b):\n    return a + b</tool>

<think>测试通过，修复完成</think>
<answer>将 return a - b 改为 return a + b</answer>"""
    actions = parse_agent_output(sample)
    for i, a in enumerate(actions):
        print(f"\n[{i+1}] type={a['type']}")
        print(f"    think: {a['think'][:50]}...")
        if a['type'] == 'tool':
            print(f"    tool:  {a['name']}({a['input'][:40]}...)")
        else:
            print(f"    answer: {a['input'][:50]}")
