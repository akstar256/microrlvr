"""Symbolic math answer extractor and SymPy equivalence verifier."""

from __future__ import annotations

import ast
import math
import re
import signal
import threading
import time
from typing import Any

import sympy
from sympy.parsing.sympy_parser import (
  convert_xor,
  implicit_multiplication_application,
  parse_expr,
  standard_transformations,
)

from .base import BaseVerifier, FailureReason, VerificationResult, truncate_stderr

_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application, convert_xor)

_SAFE_LOCALS: dict[str, Any] = {
  "Abs": sympy.Abs,
  "E": sympy.E,
  "I": sympy.I,
  "Mod": sympy.Mod,
  "Rational": sympy.Rational,
  "abs": sympy.Abs,
  "binomial": sympy.binomial,
  "comb": sympy.binomial,
  "cos": sympy.cos,
  "e": sympy.E,
  "exp": sympy.exp,
  "factorial": sympy.factorial,
  "gcd": sympy.gcd,
  "inf": sympy.oo,
  "lcm": sympy.lcm,
  "ln": sympy.log,
  "log": sympy.log,
  "oo": sympy.oo,
  "pi": sympy.pi,
  "sin": sympy.sin,
  "sqrt": sympy.sqrt,
  "tan": sympy.tan,
}

_MAX_EXPR_LENGTH = 256
_MAX_EXPONENT_MAG = 500
_MAX_FACTORIAL_ARG = 170
_REL_TOL = 1e-6


def extract_boxed_content(text: str) -> str | None:
  """Extract the last \\boxed{...} expression, properly balancing nested braces."""
  token = "\\boxed{"
  positions: list[int] = []
  idx = 0
  while True:
    found = text.find(token, idx)
    if found == -1:
      break
    positions.append(found)
    idx = found + len(token)

  if not positions:
    return None

  start_pos = positions[-1] + len(token)
  depth = 1
  cursor = start_pos
  while cursor < len(text) and depth > 0:
    ch = text[cursor]
    if ch == "{":
      depth += 1
    elif ch == "}":
      depth -= 1
    cursor += 1

  if depth != 0:
    return None
  return text[start_pos : cursor - 1].strip()


def extract_math_answer(completion: str) -> tuple[str | None, bool]:
  """Extract final math answer from \\boxed{...} or <answer>...</answer>."""
  if not completion or not completion.strip():
    return None, False

  boxed = extract_boxed_content(completion)
  if boxed is not None:
    return (boxed if boxed else None), True

  tag_matches = _ANSWER_TAG_RE.findall(completion)
  if tag_matches:
    inner = tag_matches[-1].strip()
    return (inner if inner else None), True

  return None, False


def _replace_brace_command(text: str, commands: tuple[str, ...], arity: int, builder: Any) -> str:
  for cmd in commands:
    token = f"\\{cmd}{{"
    while True:
      pos = text.find(token)
      if pos == -1:
        break
      args: list[str] = []
      cursor = pos + len(cmd) + 1
      ok = True
      for _ in range(arity):
        while cursor < len(text) and text[cursor].isspace():
          cursor += 1
        if cursor >= len(text) or text[cursor] != "{":
          ok = False
          break
        depth = 1
        arg_start = cursor + 1
        cursor += 1
        while cursor < len(text) and depth > 0:
          if text[cursor] == "{":
            depth += 1
          elif text[cursor] == "}":
            depth -= 1
          cursor += 1
        if depth != 0:
          ok = False
          break
        args.append(text[arg_start : cursor - 1])
      if not ok:
        break
      replacement = builder(*args)
      text = text[:pos] + replacement + text[cursor:]
  return text


def normalize_latex(expr: str) -> str:
  s = expr.strip()
  s = s.replace("−", "-").replace("×", "*").replace("÷", "/").replace("π", "pi")
  s = s.replace("\\$", "").replace("$", "")
  s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "")
  s = s.replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\ ", " ")
  s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
  s = s.replace("\\infty", "oo")
  s = _replace_brace_command(s, ("text", "mathrm", "mathbf", "operatorname"), 1, lambda a: a)
  s = _replace_brace_command(s, ("dfrac", "tfrac", "frac"), 2, lambda a, b: f"(({a})/({b}))")
  s = _replace_brace_command(s, ("dbinom", "tbinom", "binom"), 2, lambda a, b: f"binomial({a},{b})")
  # Handle optional root degree \sqrt[n]{x}
  s = re.sub(r"\\sqrt\[([^\]]+)\]\{([^{}]+)\}", r"((\2)**(1/(\1)))", s)
  s = _replace_brace_command(s, ("sqrt",), 1, lambda a: f"sqrt({a})")
  # Replace common trig/log commands
  for fn in ("sin", "cos", "tan", "log", "ln", "exp", "gcd", "lcm"):
    s = s.replace(f"\\{fn}", fn)
  s = s.replace("\\pi", "pi")
  # Handle simple LaTeX \pi/2 or brace exponents ^{...}
  s = s.replace("^", "**")
  s = re.sub(r"\{([^{}]+)\}", r"(\1)", s)
  s = s.replace("{", "(").replace("}", ")")
  # Percentages like 25% -> (25/100)
  s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"((\1)/100)", s)
  # Strip digit thousands separators like 1,000 -> 1000 while keeping list separators like 1, 2
  s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
  # Strip trailing punctuation period
  s = s.rstrip(".").strip()
  # Handle simple variable assignment like "x = 5" when comparing scalar RHS
  if "=" in s and not any(op in s for op in ("==", "!=", "<=", ">=")):
    parts = s.split("=")
    if len(parts) == 2 and re.fullmatch(r"[a-zA-Z]", parts[0].strip()):
      s = parts[1].strip()
  # Convert simple integer factorials like 5! -> factorial(5)
  s = re.sub(r"(\d+)!", r"factorial(\1)", s)
  return s


def _validate_math_expression_safety(normalized: str) -> tuple[bool, FailureReason | None, str]:
  if len(normalized) > _MAX_EXPR_LENGTH:
    return False, "timeout", "Expression exceeds maximum allowed length."
  if "__" in normalized or "." in re.sub(r"\d+\.\d+", "", normalized):
    return False, "security_blocked", "Disallowed syntax in math expression."
  if any(tok in normalized for tok in ("import", "exec", "eval", "open", "lambda")):
    return False, "security_blocked", "Disallowed token in math expression."
  try:
    tree = ast.parse(normalized.replace("^", "**"), mode="eval")
  except SyntaxError:
    return True, None, ""  # Let sympy implicit multiplication handle e.g. 2x or 3(x+1).

  for node in ast.walk(tree):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
      if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
        if abs(node.right.value) > _MAX_EXPONENT_MAG:
          return False, "timeout", "Exponent magnitude exceeds safety cap."
    if isinstance(node, ast.Call):
      if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_LOCALS:
        return False, "security_blocked", "Disallowed function call in math expression."
      if node.func.id == "factorial" and node.args:
        arg0 = node.args[0]
        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, int) and arg0.value > _MAX_FACTORIAL_ARG:
          return False, "timeout", "Factorial argument exceeds safety cap."
  return True, None, ""


def _parse_single_expr(raw: str) -> sympy.Expr:
  normalized = normalize_latex(raw)
  ok, reason, detail = _validate_math_expression_safety(normalized)
  if not ok:
    raise _MathParseError(reason or "syntax_error", detail)
  # Ensure factorial(...) / binomial(...) remain intact without implicit multiplication splitting.
  safe_expr = parse_expr(normalized, local_dict=_SAFE_LOCALS, transformations=_TRANSFORMATIONS, evaluate=True)
  if not isinstance(safe_expr, sympy.Basic):
    raise _MathParseError("syntax_error", "Expression did not parse to a SymPy value.")
  return safe_expr


class _MathParseError(Exception):
  def __init__(self, reason: FailureReason, detail: str) -> None:
    super().__init__(detail)
    self.reason = reason
    self.detail = detail


def _split_top_level_commas(raw: str) -> list[str]:
  items: list[str] = []
  depth = 0
  start = 0
  for i, ch in enumerate(raw):
    if ch in "({[":
      depth += 1
    elif ch in ")}]":
      depth = max(0, depth - 1)
    elif ch == "," and depth == 0:
      items.append(raw[start:i].strip())
      start = i + 1
  items.append(raw[start:].strip())
  return [it for it in items if it]


def _expressions_equal(lhs: sympy.Expr, rhs: sympy.Expr) -> bool:
  if lhs == rhs:
    return True
  try:
    diff = sympy.expand(lhs - rhs)
    if diff == 0:
      return True
    simplified = sympy.simplify(diff)
    if simplified == 0:
      return True
  except Exception:
    pass

  try:
    lv = complex(lhs.evalf(30))
    rv = complex(rhs.evalf(30))
    if math.isfinite(lv.real) and math.isfinite(lv.imag) and math.isfinite(rv.real) and math.isfinite(rv.imag):
      tol = _REL_TOL * max(1.0, abs(rv))
      return abs(lv - rv) <= tol
  except Exception:
    pass
  return False


class MathVerifier(BaseVerifier):
  """Extracts \\boxed{...} or <answer>...</answer> and verifies equivalence with SymPy."""

  domain = "math"

  def __init__(self, *, default_timeout_s: float = 1.5, allow_raw_fallback: bool = False) -> None:
    self.default_timeout_s = default_timeout_s
    self.allow_raw_fallback = allow_raw_fallback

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
    wall_timeout = timeout_s if timeout_s is not None else self.default_timeout_s
    ground_truth = str(problem.get("answer", "")).strip()

    extracted, has_format = extract_math_answer(completion)
    if extracted is None and self.allow_raw_fallback and completion.strip():
      extracted = completion.strip()
      has_format = False

    fmt_reward = format_reward_weight if has_format else 0.0
    if not extracted:
      return VerificationResult(
        passed=False,
        reward=0.0,
        format_reward=0.0,
        passed_tests=0,
        total_tests=1,
        execution_ms=(time.perf_counter() - start) * 1000.0,
        failure_reason="extract_failed",
        stderr_snippet="No \\boxed{...} or <answer>...</answer> expression found.",
      )

    norm_cand = normalize_latex(extracted)
    norm_gt = normalize_latex(ground_truth)
    if norm_cand.replace(" ", "") == norm_gt.replace(" ", ""):
      return VerificationResult(
        passed=True,
        reward=1.0,
        format_reward=fmt_reward,
        passed_tests=1,
        total_tests=1,
        execution_ms=(time.perf_counter() - start) * 1000.0,
        failure_reason=None,
        stderr_snippet="",
      )

    def _compare() -> bool:
      gt_parts = _split_top_level_commas(norm_gt)
      cand_parts = _split_top_level_commas(norm_cand)
      if len(gt_parts) != len(cand_parts):
        return False
      if len(gt_parts) > 1:
        gt_exprs = [_parse_single_expr(p) for p in gt_parts]
        cand_exprs = [_parse_single_expr(p) for p in cand_parts]
        remaining = list(gt_exprs)
        for c_expr in cand_exprs:
          match_idx = next((i for i, g_expr in enumerate(remaining) if _expressions_equal(c_expr, g_expr)), None)
          if match_idx is None:
            return False
          remaining.pop(match_idx)
        return True
      return _expressions_equal(_parse_single_expr(extracted), _parse_single_expr(ground_truth))

    use_alarm = threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGALRM")
    prev_handler = None
    try:
      if use_alarm:
        def _on_alarm(signum: int, frame: Any) -> None:
          raise TimeoutError("Symbolic math verification timed out.")

        prev_handler = signal.signal(signal.SIGALRM, _on_alarm)
        signal.setitimer(signal.ITIMER_REAL, wall_timeout)

      passed = _compare()
    except _MathParseError as exc:
      return VerificationResult(
        passed=False,
        reward=0.0,
        format_reward=fmt_reward,
        passed_tests=0,
        total_tests=1,
        execution_ms=(time.perf_counter() - start) * 1000.0,
        failure_reason=exc.reason,
        stderr_snippet=truncate_stderr(exc.detail),
      )
    except TimeoutError as exc:
      return VerificationResult(
        passed=False,
        reward=0.0,
        format_reward=fmt_reward,
        passed_tests=0,
        total_tests=1,
        execution_ms=(time.perf_counter() - start) * 1000.0,
        failure_reason="timeout",
        stderr_snippet=truncate_stderr(str(exc)),
      )
    except (SyntaxError, ValueError, TypeError, sympy.SympifyError, ZeroDivisionError) as exc:
      return VerificationResult(
        passed=False,
        reward=0.0,
        format_reward=fmt_reward,
        passed_tests=0,
        total_tests=1,
        execution_ms=(time.perf_counter() - start) * 1000.0,
        failure_reason="syntax_error",
        stderr_snippet=truncate_stderr(f"{type(exc).__name__}: {exc}"),
      )
    finally:
      if use_alarm:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if prev_handler is not None:
          signal.signal(signal.SIGALRM, prev_handler)

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    if passed:
      return VerificationResult(
        passed=True,
        reward=1.0,
        format_reward=fmt_reward,
        passed_tests=1,
        total_tests=1,
        execution_ms=elapsed_ms,
        failure_reason=None,
        stderr_snippet="",
      )
    return VerificationResult(
      passed=False,
      reward=0.0,
      format_reward=fmt_reward,
      passed_tests=0,
      total_tests=1,
      execution_ms=elapsed_ms,
      failure_reason="wrong_answer",
      stderr_snippet=truncate_stderr(f"Expected {ground_truth!r}, got {extracted!r}."),
    )
