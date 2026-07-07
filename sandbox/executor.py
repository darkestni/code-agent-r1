"""
executor.py
===========
代码沙箱：安全地执行用户/Agent 提交的 Python 代码。

安全措施：
    1. 限制执行时间（防死循环）
    2. 限制输出长度（防爆内存）
    3. 捕获所有异常（不让 Agent 的代码搞崩训练进程）
    4. 禁用危险模块（os.remove / subprocess 等不可逆操作）

⚠️ 注意：本沙箱用于训练/评测，不是生产级安全沙箱。
   真实部署建议用 Docker 容器隔离。
"""
import io
import sys
import traceback
from contextlib import redirect_stdout, redirect_stderr
from typing import Optional


# 禁用的模块/函数（黑名单）
BLOCKED_NAMES = {
    "os.remove", "os.rmdir", "os.unlink", "os.removedirs",
    "shutil.rmtree", "os.system", "subprocess",
    "os.popen", "os.exec", "os.execv", "os.execve",
    "os.fork", "os.kill",
    "open",  # 不允许直接读写文件（防止污染）
    "__import__",
}

BLOCKED_IMPORTS = {
    "subprocess", "shutil", "ctypes",
    "socket", "http", "urllib", "requests",
}


class SandboxResult:
    """代码执行结果。"""
    def __init__(self, success: bool, stdout: str, stderr: str,
                 error: Optional[str] = None, return_value=None):
        self.success = success
        self.stdout = stdout
        self.stderr = stderr
        self.error = error          # 异常信息（如有）
        self.return_value = return_value

    def short_output(self, max_chars: int = 500) -> str:
        """返回截断后的 stdout+stderr，给 Agent 看的简短版。"""
        parts = []
        if self.stdout:
            parts.append(self.stdout)
        if self.stderr:
            parts.append(f"[stderr] {self.stderr}")
        if self.error:
            parts.append(f"[error] {self.error}")
        out = "\n".join(parts).strip()
        if len(out) > max_chars:
            out = out[:max_chars] + "\n...[truncated]"
        return out if out else "(无输出)"

    def __repr__(self):
        return f"SandboxResult(success={self.success}, out_len={len(self.stdout)})"


def _make_safe_globals():
    """构造受限的全局命名空间。"""
    import builtins
    safe_builtins = {k: v for k, v in vars(builtins).items()
                     if k not in ("__import__", "exec", "eval", "compile", "open")}
    # 受限的 import：检查模块名
    def _safe_import(name, *args, **kwargs):
        if name in BLOCKED_IMPORTS:
            raise ImportError(f"模块 '{name}' 被沙箱禁用")
        return __import__(name, *args, **kwargs)
    safe_builtins["__import__"] = _safe_import
    safe_builtins["open"] = lambda *a, **k: (_ for _ in ()).throw(
        PermissionError("沙箱禁用 open()"))

    return {"__builtins__": safe_builtins, "__name__": "__sandbox__"}


def execute_code(code: str, timeout: int = 5, max_output_chars: int = 500) -> SandboxResult:
    """
    在沙箱里执行一段 Python 代码。

    Args:
        code: 要执行的 Python 代码字符串
        timeout: 超时秒数
        max_output_chars: 输出截断长度

    Returns:
        SandboxResult
    """
    # 静态检查危险调用
    for blocked in BLOCKED_NAMES:
        if blocked in code:
            return SandboxResult(
                success=False, stdout="", stderr="",
                error=f"安全检查：检测到禁用操作 '{blocked}'"
            )

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    safe_globals = _make_safe_globals()

    import signal
    def _timeout_handler(signum, frame):
        raise TimeoutError(f"代码执行超时（>{timeout}s）")

    try:
        # 设置超时（仅 Unix 有效，Windows 需另想办法）
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.setitimer(signal.ITIMER_REAL, timeout)

        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            try:
                exec(code, safe_globals)
                success = True
                error = None
            except SystemExit:
                success = True
                error = None
            except Exception as e:
                success = False
                error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"

        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)

    except TimeoutError as e:
        return SandboxResult(success=False, stdout="", stderr="",
                             error=str(e))
    except Exception as e:
        return SandboxResult(success=False, stdout="", stderr="",
                             error=f"沙箱内部错误: {e}")

    stdout = stdout_buf.getvalue()
    stderr = stderr_buf.getvalue()
    return SandboxResult(success=success, stdout=stdout, stderr=stderr, error=error)


# ============================================================
# 运行测试用例：判定 Agent 的修复是否通过
# ============================================================
def run_test(fix_code: str, test_code: str, timeout: int = 5) -> tuple:
    """
    执行「修复后的代码 + 测试用例」，返回 (是否通过, 信息)。

    Args:
        fix_code: Agent 提交的修复后的函数/代码
        test_code: 测试断言（assert 语句）

    Returns:
        (passed: bool, message: str)
    """
    full_code = f"{fix_code}\n\n# ---- 测试 ----\n{test_code}"
    result = execute_code(full_code, timeout=timeout)
    if result.success and not result.error:
        return True, "PASS: 测试通过"
    else:
        # 提取关键错误信息
        msg = result.error or result.short_output(max_chars=300)
        return False, f"FAIL: {msg[:300]}"


# ============================================================
# 自测
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("沙箱执行器自测")
    print("=" * 60)

    cases = [
        ("正常代码", "print(1+1)", True),
        ("语法错误", "print(", False),
        ("除零错误", "1/0", False),
        ("死循环(超时)", "while True: pass", False),
        ("危险操作 os.system", "import os; os.system('rm -rf /')", False),
        ("返回值", "x = 3 * 4\nprint(x)", True),
    ]

    for desc, code, expect_success in cases:
        result = execute_code(code, timeout=2)
        status = "✅" if result.success == expect_success else "❌"
        print(f"\n{status} 【{desc}】 expect_success={expect_success}")
        print(f"   success: {result.success}")
        out = result.short_output(max_chars=100)
        print(f"   output:  {out}")

    print("\n" + "=" * 60)
    print("测试用例运行自测")
    print("=" * 60)

    fix = "def add(a, b):\n    return a + b"
    test = "assert add(1, 2) == 3\nassert add(0, 0) == 0\nprint('all passed')"
    passed, msg = run_test(fix, test, timeout=3)
    print(f"\n✅ 正确修复: passed={passed}, msg={msg}")

    bad_fix = "def add(a, b):\n    return a - b"
    passed, msg = run_test(bad_fix, test, timeout=3)
    print(f"✅ 错误修复: passed={passed}, msg={msg[:80]}")
