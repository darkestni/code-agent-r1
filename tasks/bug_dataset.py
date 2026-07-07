"""
bug_dataset.py
==============
Code Agent 的 bug 修复任务数据集。

两条来源：
    1. 内置手写任务（离线可跑，覆盖常见 bug 类型）
    2. 模板化生成（规模化扩展，覆盖更多函数/边界）

每个任务包含：
    - buggy_code: 有 bug 的实现
    - correct_code: 正确实现
    - test_code: 测试用例（能区分 buggy vs correct）
"""
import random
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).parent))
from task_schema import CodeTask  # noqa: E402


# ============================================================
# 内置任务（真实风格的 Python bug）
# ============================================================
def _builtin_tasks() -> List[CodeTask]:
    tasks = []

    # --- bug 类型 1: 错误运算符 ---
    tasks.append(CodeTask(
        task_id="op_001",
        description="下面的函数应该返回两个数的和，但运行结果不对。请找出并修复 bug。",
        buggy_code="def add(a, b):\n    return a - b",
        correct_code="def add(a, b):\n    return a + b",
        test_code="assert add(1, 2) == 3\nassert add(0, 0) == 0\nassert add(-1, 1) == 0\nassert add(100, 200) == 300",
        bug_type="wrong_operator",
        difficulty="easy",
        func_name="add",
    ))
    tasks.append(CodeTask(
        task_id="op_002",
        description="这个函数应该返回 a 的 b 次方，但结果错了。请修复。",
        buggy_code="def power(a, b):\n    return a * b",
        correct_code="def power(a, b):\n    return a ** b",
        test_code="assert power(2, 3) == 8\nassert power(3, 2) == 9\nassert power(5, 0) == 1\nassert power(2, 10) == 1024",
        bug_type="wrong_operator",
        difficulty="easy",
        func_name="power",
    ))

    # --- bug 类型 2: 差一错误（off-by-one）---
    tasks.append(CodeTask(
        task_id="obo_001",
        description="这个函数应该返回列表前 n 个元素的和，但少加了最后一个。请修复。",
        buggy_code="def sum_first_n(lst, n):\n    total = 0\n    for i in range(n - 1):\n        total += lst[i]\n    return total",
        correct_code="def sum_first_n(lst, n):\n    total = 0\n    for i in range(n):\n        total += lst[i]\n    return total",
        test_code="assert sum_first_n([1, 2, 3, 4, 5], 3) == 6\nassert sum_first_n([10, 20, 30], 2) == 30\nassert sum_first_n([1], 1) == 1",
        bug_type="off_by_one",
        difficulty="easy",
        func_name="sum_first_n",
    ))
    tasks.append(CodeTask(
        task_id="obo_002",
        description="函数应该返回列表的最后一个元素，但现在返回的是倒数第二个。请修复。",
        buggy_code="def last_element(lst):\n    return lst[-2]",
        correct_code="def last_element(lst):\n    return lst[-1]",
        test_code="assert last_element([1, 2, 3]) == 3\nassert last_element(['a', 'b']) == 'b'\nassert last_element([100]) == 100",
        bug_type="off_by_one",
        difficulty="easy",
        func_name="last_element",
    ))

    # --- bug 类型 3: 逻辑错误 ---
    tasks.append(CodeTask(
        task_id="log_001",
        description="这个函数应该返回列表中的最大值，但返回了最小值。请修复。",
        buggy_code="def find_max(lst):\n    m = lst[0]\n    for x in lst:\n        if x < m:\n            m = x\n    return m",
        correct_code="def find_max(lst):\n    m = lst[0]\n    for x in lst:\n        if x > m:\n            m = x\n    return m",
        test_code="assert find_max([1, 3, 2]) == 3\nassert find_max([5, 5, 5]) == 5\nassert find_max([-1, -5, -2]) == -1",
        bug_type="logic_error",
        difficulty="easy",
        func_name="find_max",
    ))
    tasks.append(CodeTask(
        task_id="log_002",
        description="这个函数应该判断 n 是否为偶数，但逻辑反了。请修复。",
        buggy_code="def is_even(n):\n    return n % 2 == 1",
        correct_code="def is_even(n):\n    return n % 2 == 0",
        test_code="assert is_even(2) == True\nassert is_even(3) == False\nassert is_even(0) == True\nassert is_even(100) == True",
        bug_type="logic_error",
        difficulty="easy",
        func_name="is_even",
    ))

    # --- bug 类型 4: 缺少边界情况 ---
    tasks.append(CodeTask(
        task_id="edge_001",
        description="这个函数应该返回字符串的长度，但空字符串时会崩溃。请修复。",
        buggy_code="def string_len(s):\n    if len(s) > 0:\n        return len(s)\n    # 空字符串没有 return",
        correct_code="def string_len(s):\n    return len(s)",
        test_code="assert string_len('hello') == 5\nassert string_len('') == 0\nassert string_len('a') == 1",
        bug_type="missing_case",
        difficulty="medium",
        func_name="string_len",
    ))
    tasks.append(CodeTask(
        task_id="edge_002",
        description="函数应该返回列表排序后的结果，但没有处理空列表。请修复。",
        buggy_code="def sort_list(lst):\n    if len(lst) > 0:\n        return sorted(lst)",
        correct_code="def sort_list(lst):\n    return sorted(lst)",
        test_code="assert sort_list([3, 1, 2]) == [1, 2, 3]\nassert sort_list([]) == []\nassert sort_list([1]) == [1]",
        bug_type="missing_case",
        difficulty="medium",
        func_name="sort_list",
    ))

    # --- bug 类型 5: 中等难度综合 ---
    tasks.append(CodeTask(
        task_id="med_001",
        description="这个函数应该统计字符串中元音字母的个数，但漏掉了一个元音。请修复。",
        buggy_code="def count_vowels(s):\n    vowels = 'aeio'\n    return sum(1 for c in s.lower() if c in vowels)",
        correct_code="def count_vowels(s):\n    vowels = 'aeiou'\n    return sum(1 for c in s.lower() if c in vowels)",
        test_code="assert count_vowels('hello') == 2\nassert count_vowels('beautiful') == 5\nassert count_vowels('SKY') == 0\nassert count_vowels('') == 0",
        bug_type="missing_case",
        difficulty="medium",
        func_name="count_vowels",
    ))
    tasks.append(CodeTask(
        task_id="med_002",
        description="这个函数应该反转列表，但返回了原列表。请修复。",
        buggy_code="def reverse_list(lst):\n    return lst",
        correct_code="def reverse_list(lst):\n    return lst[::-1]",
        test_code="assert reverse_list([1, 2, 3]) == [3, 2, 1]\nassert reverse_list([]) == []\nassert reverse_list(['a']) == ['a']",
        bug_type="logic_error",
        difficulty="easy",
        func_name="reverse_list",
    ))

    return tasks


# 修复 List 未导入的引用（保留兼容占位，现已正确导入）
# ============================================================
# 模板化生成（规模化扩展）
# ============================================================
def _generate_operator_bug(rng, idx):
    """生成运算符错误任务。"""
    a, b = rng.randint(1, 20), rng.randint(1, 20)
    wrong_ops = [
        ("+", "-"), ("*", "+"), ("-", "+"), ("//", "/"),
    ]
    correct_op, wrong_op = rng.choice(wrong_ops)
    correct_code = f"def f_{idx}(a, b):\n    return a {correct_op} b"
    buggy_code = f"def f_{idx}(a, b):\n    return a {wrong_op} b"
    # 生成测试用例
    ns = [(rng.randint(1, 50), rng.randint(1, 50)) for _ in range(3)]
    test_lines = []
    exec_globals = {}
    exec(correct_code, exec_globals)
    fn = exec_globals[f"f_{idx}"]
    for na, nb in ns:
        expected = fn(na, nb)
        test_lines.append(f"assert f_{idx}({na}, {nb}) == {expected!r}")
    return CodeTask(
        task_id=f"gen_op_{idx:04d}",
        description=f"函数 f_{idx} 应该返回 a {correct_op} b 的结果，但用了错误的运算符。请修复。",
        buggy_code=buggy_code,
        correct_code=correct_code,
        test_code="\n".join(test_lines),
        bug_type="wrong_operator",
        difficulty="easy",
        func_name=f"f_{idx}",
    )


def _generate_comparison_bug(rng, idx):
    """生成比较方向错误（找 max/min）。"""
    nums = [rng.randint(-50, 50) for _ in range(5)]
    correct_code = f"def f_{idx}(lst):\n    m = lst[0]\n    for x in lst:\n        if x > m:\n            m = x\n    return m"
    buggy_code = f"def f_{idx}(lst):\n    m = lst[0]\n    for x in lst:\n        if x < m:\n            m = x\n    return m"
    exec_globals = {}
    exec(correct_code, exec_globals)
    fn = exec_globals[f"f_{idx}"]
    test_lines = [f"assert f_{idx}({nums!r}) == {fn(nums)!r}",
                  f"assert f_{idx}([{nums[0]}]) == {nums[0]}"]
    return CodeTask(
        task_id=f"gen_cmp_{idx:04d}",
        description=f"函数 f_{idx} 应该返回列表最大值，但返回了最小值。请修复。",
        buggy_code=buggy_code,
        correct_code=correct_code,
        test_code="\n".join(test_lines),
        bug_type="logic_error",
        difficulty="easy",
        func_name=f"f_{idx}",
    )


def generate_tasks(num: int = 500, seed: int = 42):
    """生成指定数量的任务（内置 + 模板）。"""
    rng = random.Random(seed)
    tasks = _builtin_tasks()

    generators = [_generate_operator_bug, _generate_comparison_bug]
    idx = 0
    while len(tasks) < num:
        gen = rng.choice(generators)
        try:
            t = gen(rng, idx)
            tasks.append(t)
        except Exception:
            pass
        idx += 1
    return tasks[:num]


# ============================================================
# 主入口：生成并保存 JSONL
# ============================================================
def main():
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-train", type=int, default=500)
    ap.add_argument("--num-eval", type=int, default=50)
    ap.add_argument("--output-dir", default=str(Path(__file__).parent / "data"))
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = args.num_train + args.num_eval
    tasks = generate_tasks(num=total)
    train = tasks[:args.num_train]
    eval_ = tasks[args.num_train:]

    for name, data in [("train", train), ("eval", eval_)]:
        path = out_dir / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for t in data:
                f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")
        from collections import Counter
        dist = Counter(t.bug_type for t in data)
        print(f"[done] {name}: {len(data)} 个任务 → {path}")
        print(f"       bug 类型分布: {dict(dist)}")


if __name__ == "__main__":
    main()
