"""Isolated Python code execution sandbox with OS resource caps and AST/import guards."""

from __future__ import annotations

import ast
import json
import math
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Any

from .base import BaseVerifier, FailureReason, VerificationResult, truncate_stderr

_RESULT_PREFIX = "__MICRORLVR_RESULT__:"
_FENCE_PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE)
_FENCE_ANY_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)

ALLOWED_IMPORTS = frozenset({
  "array",
  "bisect",
  "cmath",
  "collections",
  "copy",
  "dataclasses",
  "decimal",
  "enum",
  "fractions",
  "functools",
  "heapq",
  "itertools",
  "json",
  "math",
  "numbers",
  "operator",
  "queue",
  "random",
  "re",
  "statistics",
  "string",
  "typing",
})

BLOCKED_CALL_NAMES = frozenset({
  "__import__",
  "breakpoint",
  "compile",
  "eval",
  "exec",
  "globals",
  "input",
  "locals",
  "open",
  "vars",
})

BLOCKED_MODULES = frozenset({
  "_io",
  "_posixsubprocess",
  "_socket",
  "_ssl",
  "asyncio",
  "builtins",
  "ctypes",
  "fcntl",
  "ftplib",
  "glob",
  "http",
  "importlib",
  "inspect",
  "io",
  "marshal",
  "multiprocessing",
  "nt",
  "os",
  "pathlib",
  "pickle",
  "posix",
  "pty",
  "resource",
  "select",
  "selectors",
  "shutil",
  "signal",
  "smtplib",
  "socket",
  "socketserver",
  "sqlite3",
  "ssl",
  "subprocess",
  "sys",
  "tempfile",
  "telnetlib",
  "threading",
  "urllib",
  "webbrowser",
})

# Build clean runner script keeping real compile/exec bound only inside the runner closure.
_SANDBOX_RUNNER = textwrap.dedent(
  """
  import builtins
  import json
  import sys
  import traceback

  ALLOWED_IMPORTS = set(json.loads(sys.argv[1]))
  RESULT_PREFIX = "__MICRORLVR_RESULT__:"

  _real_import = builtins.__import__
  _real_compile = builtins.compile
  _real_exec = builtins.exec

  class SecurityViolation(BaseException):
    pass

  def _emit(passed, total, failure_reason, stderr_snippet=""):
    out = {
      "passed": passed,
      "total": total,
      "failure_reason": failure_reason,
      "stderr_snippet": stderr_snippet[:512],
    }
    sys.stdout.write("\\n" + RESULT_PREFIX + json.dumps(out) + "\\n")
    sys.stdout.flush()

  def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".", 1)[0]
    if level != 0 or root not in ALLOWED_IMPORTS:
      raise SecurityViolation(f"Blocked import: {name}")
    return _real_import(name, globals, locals, fromlist, level)

  def _blocked(label):
    def _raiser(*args, **kwargs):
      raise SecurityViolation(f"Blocked builtin: {label}")
    return _raiser

  raw = sys.stdin.read()
  payload = json.loads(raw)
  code = payload["code"]
  tests = payload["tests"]
  total = len(tests)

  safe_builtins = dict(vars(builtins))
  safe_builtins["__import__"] = _guarded_import
  for _name in ("open", "exec", "eval", "compile", "input", "breakpoint", "globals", "locals", "vars"):
    safe_builtins[_name] = _blocked(_name)

  namespace = {"__name__": "__sandbox__", "__builtins__": safe_builtins}

  try:
    compiled = _real_compile(code, "<candidate>", "exec")
  except SyntaxError as exc:
    _emit(0, total, "syntax_error", f"{exc.__class__.__name__}: {exc}")
    sys.exit(0)

  try:
    _real_exec(compiled, namespace, namespace)
  except SecurityViolation as exc:
    _emit(0, total, "security_blocked", str(exc))
    sys.exit(0)
  except MemoryError as exc:
    _emit(0, total, "memory_limit", f"MemoryError: {exc}")
    sys.exit(0)
  except BaseException as exc:
    tb = traceback.format_exception_only(type(exc), exc)
    _emit(0, total, "runtime_error", "".join(tb))
    sys.exit(0)

  passed = 0
  failure_reason = None
  stderr_snippet = ""

  for idx, test_item in enumerate(tests):
    assertion = test_item["assertion"] if isinstance(test_item, dict) else str(test_item)
    try:
      test_compiled = _real_compile(assertion, f"<test_{idx}>", "exec")
      _real_exec(test_compiled, namespace, namespace)
      passed += 1
    except AssertionError as exc:
      if failure_reason is None:
        failure_reason = "wrong_answer"
        detail = str(exc) or assertion
        stderr_snippet = f"AssertionError in test {idx + 1}: {detail}"
    except SecurityViolation as exc:
      failure_reason = "security_blocked"
      stderr_snippet = str(exc)
      break
    except MemoryError as exc:
      failure_reason = "memory_limit"
      stderr_snippet = f"MemoryError: {exc}"
      break
    except BaseException as exc:
      if failure_reason is None:
        failure_reason = "runtime_error"
        tb = traceback.format_exception_only(type(exc), exc)
        stderr_snippet = f"Test {idx + 1}: " + "".join(tb)

  if passed == total and total > 0:
    failure_reason = None
    stderr_snippet = ""
  _emit(passed, total, failure_reason, stderr_snippet)
  """
)


def extract_python_code(completion: str) -> tuple[str | None, bool]:
  """Extract candidate Python code and report whether it used a fenced block."""
  if not completion or not completion.strip():
    return None, False

  py_matches = _FENCE_PY_RE.findall(completion)
  if py_matches:
    code = py_matches[-1].strip()
    return (code if code else None), True

  any_matches = _FENCE_ANY_RE.findall(completion)
  if any_matches:
    code = any_matches[-1].strip()
    if code:
      return code, True

  raw = completion.strip()
  try:
    ast.parse(raw)
    return raw, False
  except SyntaxError:
    if any(token in raw for token in ("def ", "class ", "return ", "import ", "from ")):
      return raw, False
    return None, False


def _scan_ast_security(code: str) -> tuple[bool, FailureReason | None, str]:
  """Parse candidate code and reject disallowed imports or dangerous builtins."""
  try:
    tree = ast.parse(code)
  except SyntaxError as exc:
    return False, "syntax_error", f"SyntaxError: {exc.msg} (line {exc.lineno})"

  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      for alias in node.names:
        root = alias.name.split(".", 1)[0]
        if root in BLOCKED_MODULES or root not in ALLOWED_IMPORTS:
          return False, "security_blocked", f"Blocked import: {alias.name}"
    elif isinstance(node, ast.ImportFrom):
      if node.level and node.level > 0:
        return False, "security_blocked", "Relative imports are blocked in sandbox"
      module_name = node.module or ""
      root = module_name.split(".", 1)[0]
      if root in BLOCKED_MODULES or root not in ALLOWED_IMPORTS:
        return False, "security_blocked", f"Blocked import: from {module_name}"
    elif isinstance(node, ast.Call):
      if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALL_NAMES:
        return False, "security_blocked", f"Blocked call: {node.func.id}()"
    elif isinstance(node, ast.Attribute):
      if node.attr in {"__subclasses__", "__globals__", "__builtins__", "__code__", "__class__"}:
        return False, "security_blocked", f"Blocked attribute access: {node.attr}"
  return True, None, ""


class PythonSandboxVerifier(BaseVerifier):
  """Runs extracted Python code against hidden unit tests inside a strict subprocess."""

  domain = "python"

  def __init__(
    self,
    *,
    default_timeout_s: float = 2.0,
    memory_limit_mb: int = 512,
    max_open_files: int = 64,
  ) -> None:
    self.default_timeout_s = default_timeout_s
    self.memory_limit_mb = memory_limit_mb
    self.max_open_files = max_open_files

  def verify(
    self,
    completion: str,
    problem: dict[str, Any],
    *,
    partial_reward: bool = False,
    format_reward_weight: float = 0.0,
    timeout_s: float | None = None,
  ) -> VerificationResult:
    start = time.perf_counter()
    tests = problem.get("tests") or []
    total_tests = len(tests)
    wall_timeout = min(timeout_s if timeout_s is not None else self.default_timeout_s, 2.0)

    code, has_format = extract_python_code(completion)
    fmt_reward = format_reward_weight if has_format else 0.0
    if not code:
      return VerificationResult(
        passed=False,
        reward=0.0,
        format_reward=0.0,
        passed_tests=0,
        total_tests=total_tests,
        execution_ms=(time.perf_counter() - start) * 1000.0,
        failure_reason="extract_failed",
        stderr_snippet="No Python code block or valid Python snippet found.",
      )

    if total_tests == 0:
      return VerificationResult(
        passed=False,
        reward=0.0,
        format_reward=fmt_reward,
        passed_tests=0,
        total_tests=0,
        execution_ms=(time.perf_counter() - start) * 1000.0,
        failure_reason="runtime_error",
        stderr_snippet="Problem defines no unit tests.",
      )

    ok, sec_reason, sec_detail = _scan_ast_security(code)
    if not ok:
      return VerificationResult(
        passed=False,
        reward=0.0,
        format_reward=fmt_reward,
        passed_tests=0,
        total_tests=total_tests,
        execution_ms=(time.perf_counter() - start) * 1000.0,
        failure_reason=sec_reason,
        stderr_snippet=truncate_stderr(sec_detail),
      )

    cpu_limit = max(1, min(2, int(math.ceil(wall_timeout))))
    mem_bytes = self.memory_limit_mb * 1024 * 1024
    max_fds = self.max_open_files

    def _apply_limits() -> None:
      os.setsid()
      try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
      except (ValueError, OSError):
        pass
      try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (max_fds, max_fds))
      except (ValueError, OSError):
        pass
      try:
        resource.setrlimit(resource.RLIMIT_DATA, (mem_bytes, mem_bytes))
      except (ValueError, OSError):
        pass
      # RLIMIT_AS can fail or abort Python startup on macOS ARM64 due to reserved virtual mappings.
      if sys.platform != "darwin":
        try:
          resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except (ValueError, OSError):
          pass

    payload = json.dumps({"code": code, "tests": tests})
    allowed_arg = json.dumps(sorted(ALLOWED_IMPORTS))

    with tempfile.TemporaryDirectory(prefix="microrlvr_py_") as tmpdir:
      env = {
        "PATH": "",
        "HOME": tmpdir,
        "TMPDIR": tmpdir,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONUNBUFFERED": "1",
      }
      proc = subprocess.Popen(
        [sys.executable, "-I", "-c", _SANDBOX_RUNNER, allowed_arg],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=tmpdir,
        env=env,
        preexec_fn=_apply_limits,
      )
      try:
        stdout, stderr = proc.communicate(input=payload, timeout=wall_timeout)
      except subprocess.TimeoutExpired:
        self._kill_process_group(proc)
        return VerificationResult(
          passed=False,
          reward=0.0,
          format_reward=fmt_reward,
          passed_tests=0,
          total_tests=total_tests,
          execution_ms=(time.perf_counter() - start) * 1000.0,
          failure_reason="timeout",
          stderr_snippet=f"Execution exceeded wall-clock timeout ({wall_timeout:.2f}s).",
        )
      except Exception as exc:
        self._kill_process_group(proc)
        return VerificationResult(
          passed=False,
          reward=0.0,
          format_reward=fmt_reward,
          passed_tests=0,
          total_tests=total_tests,
          execution_ms=(time.perf_counter() - start) * 1000.0,
          failure_reason="runtime_error",
          stderr_snippet=truncate_stderr(str(exc)),
        )

    elapsed_ms = (time.perf_counter() - start) * 1000.0

    if proc.returncode is not None and proc.returncode < 0:
      sig = -proc.returncode
      if sig in (signal.SIGXCPU, signal.SIGKILL):
        reason: FailureReason = "timeout"
        msg = f"Process terminated by signal {sig} (CPU/time limit)."
      elif sig in (signal.SIGSEGV, signal.SIGABRT):
        reason = "memory_limit"
        msg = f"Process aborted by signal {sig}."
      else:
        reason = "runtime_error"
        msg = truncate_stderr(stderr or f"Process terminated by signal {sig}.")
      return VerificationResult(
        passed=False,
        reward=0.0,
        format_reward=fmt_reward,
        passed_tests=0,
        total_tests=total_tests,
        execution_ms=elapsed_ms,
        failure_reason=reason,
        stderr_snippet=msg,
      )

    marker_idx = stdout.rfind(_RESULT_PREFIX)
    if marker_idx == -1:
      return VerificationResult(
        passed=False,
        reward=0.0,
        format_reward=fmt_reward,
        passed_tests=0,
        total_tests=total_tests,
        execution_ms=elapsed_ms,
        failure_reason="runtime_error",
        stderr_snippet=truncate_stderr(stderr or stdout or f"Sandbox exited with code {proc.returncode}."),
      )

    raw_json = stdout[marker_idx + len(_RESULT_PREFIX) :].splitlines()[0]
    try:
      data = json.loads(raw_json)
    except json.JSONDecodeError:
      return VerificationResult(
        passed=False,
        reward=0.0,
        format_reward=fmt_reward,
        passed_tests=0,
        total_tests=total_tests,
        execution_ms=elapsed_ms,
        failure_reason="runtime_error",
        stderr_snippet=truncate_stderr(stderr or "Malformed sandbox result payload."),
      )

    passed_tests = int(data.get("passed", 0))
    total = int(data.get("total", total_tests))
    passed = passed_tests == total and total > 0
    reward = 1.0 if passed else ((passed_tests / total) if (partial_reward and total > 0) else 0.0)
    failure_reason: FailureReason | None = None if passed else data.get("failure_reason", "wrong_answer")
    stderr_snippet = "" if passed else truncate_stderr(data.get("stderr_snippet") or stderr)

    return VerificationResult(
      passed=passed,
      reward=reward,
      format_reward=fmt_reward,
      passed_tests=passed_tests,
      total_tests=total,
      execution_ms=elapsed_ms,
      failure_reason=failure_reason,
      stderr_snippet=stderr_snippet,
    )

  @staticmethod
  def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    try:
      os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
      pass
    except OSError:
      try:
        proc.kill()
      except OSError:
        pass
    try:
      proc.communicate(timeout=0.5)
    except Exception:
      pass
