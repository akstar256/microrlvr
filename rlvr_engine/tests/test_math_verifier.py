"""Tests for MathVerifier extraction, LaTeX normalization, and SymPy equivalence."""

from __future__ import annotations

import pytest

from rlvr_engine.verifiers import MathVerifier


@pytest.mark.parametrize(
  "completion,answer",
  [
    ("Solving gives \\boxed{\\frac{1}{2}}.", "0.5"),
    ("Final answer: \\boxed{\\frac{2}{4}}", "\\frac{1}{2}"),
    ("We get <answer>\\binom{5}{2}</answer>.", "10"),
    ("Therefore \\boxed{(x + 1)^2}.", "x^2 + 2x + 1"),
    ("Roots are \\boxed{3, 2}.", "2, 3"),
    ("Exact value \\boxed{9\\sqrt{2}}.", "\\sqrt{72} + \\sqrt{18}"),
    ("Numeric approx \\boxed{3.14159265}.", "\\pi"),
    ("Percentage \\boxed{25%}.", "\\frac{1}{4}"),
    ("Thousands \\boxed{1,000}.", "1000"),
    ("Equation form \\boxed{x = 18}.", "18"),
  ],
)
def test_equivalent_math_expressions_pass(completion: str, answer: str) -> None:
  verifier = MathVerifier()
  res = verifier.verify(completion, {"answer": answer}, format_reward_weight=0.1)
  assert res.passed is True
  assert res.reward == 1.0
  assert res.format_reward == pytest.approx(0.1)
  assert res.failure_reason is None


def test_wrong_syntax_and_extract_failures() -> None:
  verifier = MathVerifier()

  wrong = verifier.verify("Result is \\boxed{41}.", {"answer": "42"})
  assert wrong.passed is False
  assert wrong.reward == 0.0
  assert wrong.failure_reason == "wrong_answer"

  syn = verifier.verify("\\boxed{1 + * 2}", {"answer": "3"})
  assert syn.passed is False
  assert syn.reward == 0.0
  assert syn.failure_reason == "syntax_error"

  ext = verifier.verify("The answer is clearly 42 without any delimiters.", {"answer": "42"})
  assert ext.passed is False
  assert ext.reward == 0.0
  assert ext.failure_reason == "extract_failed"


def test_adversarial_math_inputs_are_contained() -> None:
  verifier = MathVerifier()
  unsafe = verifier.verify("\\boxed{__import__('os').system('echo hi')}", {"answer": "0"})
  assert unsafe.passed is False
  assert unsafe.reward == 0.0
  assert unsafe.failure_reason == "security_blocked"

  huge_pow = verifier.verify("\\boxed{2^{1000000}}", {"answer": "4"})
  assert huge_pow.passed is False
  assert huge_pow.reward == 0.0
  assert huge_pow.failure_reason == "timeout"

  huge_fact = verifier.verify("\\boxed{factorial(10000)}", {"answer": "1"})
  assert huge_fact.passed is False
  assert huge_fact.reward == 0.0
  assert huge_fact.failure_reason == "timeout"
