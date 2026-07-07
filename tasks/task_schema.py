"""
task_schema.py
==============
Code Agent 任务的数据结构。

每个任务 = 一段有 bug 的代码 + 正确版本 + 测试用例。
Agent 要做的是：分析 buggy code → 调用工具运行 → 提交修复 → 通过测试。
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class CodeTask:
    """单个 bug 修复任务。"""
    task_id: str                  # 唯一 ID
    description: str              # 任务描述（给 Agent 看的自然语言）
    buggy_code: str               # 有 bug 的代码
    correct_code: str             # 正确版本（用于生成 SFT 数据 / 评测）
    test_code: str                # 测试用例（assert 语句）
    bug_type: str = "unknown"     # bug 类型：off_by_one / wrong_op / missing_case / ...
    difficulty: str = "easy"      # easy / medium / hard
    func_name: str = ""           # 被测函数名

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "description": self.description,
            "buggy_code": self.buggy_code,
            "correct_code": self.correct_code,
            "test_code": self.test_code,
            "bug_type": self.bug_type,
            "difficulty": self.difficulty,
            "func_name": self.func_name,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CodeTask":
        return cls(**{k: d.get(k, "") if k != "task_id" else d["task_id"] for k in [
            "task_id", "description", "buggy_code", "correct_code",
            "test_code", "bug_type", "difficulty", "func_name"
        ]})
