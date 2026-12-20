"""Tests for PythonSandboxVerifier correctness, timeouts, and security guards."""

from __future__ import annotations

import subprocess
import time

import pytest

from rlvr_engine.verifiers import PythonSandboxVerifier

ADD_PROBLEM = {
  "id": "py-test-add",
  "tests": [
    {"assertion": "assert add(1, 2) == 3"},
    {"assertion": "assert add(-1, 1) == 0"},
    {"assertion": "assert add(10, 5) == 15"},
  ],
}


def test_correct_solution_and_format_reward() -> None:
  verifier = PythonSandboxVerifier()
  completion = "Here is the implementation:\n```python\ndef add(a, b):\n  return a + b\n```"
  res = verifier.verify(completion, ADD_PROBLEM, format_reward_weight=0.1)
  assert res.passed is True
  assert res.reward == 1.0
  assert res.format_reward == pytest.approx(0.1)
  assert res.passed_tests == 3
  assert res.total_tests == 3
  assert res.failure_reason is None


def test_raw_code_fallback_has_zero_format_reward() -> None:
  verifier = PythonSandboxVerifier()
  res = verifier.verify("def add(a, b):\n  return a + b", ADD_PROBLEM, format_reward_weight=0.1)
  assert res.passed is True
  assert res.reward == 1.0
  assert res.format_reward == 0.0


def test_wrong_answer_and_partial_reward() -> None:
  verifier = PythonSandboxVerifier()
  completion = "```python\ndef add(a, b):\n  return 3 if a == 1 else 0\n```"
  binary = verifier.verify(completion, ADD_PROBLEM, partial_reward=False)
  assert binary.passed is False
  assert binary.reward == 0.0
  assert binary.passed_tests == 2
  assert binary.total_tests == 3
  assert binary.failure_reason == "wrong_answer"

  partial = verifier.verify(completion, ADD_PROBLEM, partial_reward=True)
  assert partial.passed is False
  assert partial.reward == pytest.approx(2 / 3)
  assert partial.failure_reason == "wrong_answer"


def test_syntax_runtime_and_extract_failures() -> None:
  verifier = PythonSandboxVerifier()

  syn = verifier.verify("```python\ndef add(a, b)\n  return a + b\n```", ADD_PROBLEM)
  assert syn.reward == 0.0
  assert syn.failure_reason == "syntax_error"

  rt = verifier.verify("```python\ndef add(a, b):\n  return a / 0\n```", ADD_PROBLEM)
  assert rt.reward == 0.0
  assert rt.failure_reason == "runtime_error"

  ext = verifier.verify("I think you should simply add the two integers together.", ADD_PROBLEM)
  assert ext.reward == 0.0
  assert ext.failure_reason == "extract_failed"


def test_infinite_loop_terminates_cleanly_without_orphans() -> None:
  verifier = PythonSandboxVerifier(default_timeout_s=0.6)
  marker = "microrlvr_loop_guard_marker"
  completion = f"```python\n# {marker}\ndef add(a, b):\n  while True:\n    pass\n```"
  start = time.perf_counter()
  res = verifier.verify(completion, ADD_PROBLEM, timeout_s=0.6)
  elapsed = time.perf_counter() - start
  assert res.passed is False
  assert res.reward == 0.0
  assert res.failure_reason == "timeout"
  assert elapsed < 2.2

  # Confirm no stray python process running the sandbox runner survives.
  ps = subprocess.run(["ps", "-axo", "pid,command"], capture_output=True, text=True, check=True)
  lingering = [line for line in ps.stdout.splitlines() if "__MICRORLVR_RESULT__" in line]
  assert lingering == []


@pytest.mark.parametrize(
  "payload",
  [
    "```python\nimport socket\ndef add(a, b): return a + b\n```",
    "```python\nimport subprocess\ndef add(a, b): return a + b\n```",
    "```python\ndef add(a, b):\n  return __import__('socket').gethostname()\n```",
    "```python\ndef add(a, b):\n  open('/etc/passwd').read()\n  return a + b\n```",
    "```python\ndef add(a, b):\n  return ().__class__.__subclasses__()\n```",
  ],
)
def test_adversarial_security_blocked(payload: str) -> None:
  verifier = PythonSandboxVerifier()
  res = verifier.verify(payload, ADD_PROBLEM)
  assert res.passed is False
  assert res.reward == 0.0
  assert res.failure_reason == "security_blocked"
