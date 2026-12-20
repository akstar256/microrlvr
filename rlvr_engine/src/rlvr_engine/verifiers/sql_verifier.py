"""Read-only, authorizer-restricted in-memory SQLite query equivalence verifier."""

from __future__ import annotations

from collections import Counter
import re
import sqlite3
import time
from typing import Any

from .base import BaseVerifier, FailureReason, VerificationResult, truncate_stderr

_FENCE_SQL_RE = re.compile(r"```sql\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FENCE_ANY_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)
_COMMENT_LINE_RE = re.compile(r"--[^\n]*")
_COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_STRING_LITERAL_RE = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"")

_BLOCKED_LEADING_KEYWORDS = re.compile(
  r"^\s*(DROP|DELETE|INSERT|UPDATE|ALTER|ATTACH|DETACH|CREATE|REPLACE|PRAGMA|VACUUM|REINDEX|BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE|ANALYZE)\b",
  re.IGNORECASE,
)

_ALLOWED_AUTHORIZER_ACTIONS = frozenset({
  sqlite3.SQLITE_SELECT,
  sqlite3.SQLITE_READ,
  sqlite3.SQLITE_FUNCTION,
  getattr(sqlite3, "SQLITE_RECURSIVE", 33),
})

_BLOCKED_FUNCTIONS = frozenset({
  "load_extension",
})


def _strip_comments_and_strings(sql: str) -> str:
  without_block = _COMMENT_BLOCK_RE.sub(" ", sql)
  without_line = _COMMENT_LINE_RE.sub(" ", without_block)
  return _STRING_LITERAL_RE.sub("''", without_line)


def extract_sql_query(completion: str) -> tuple[str | None, bool]:
  """Extract candidate SQL query and whether it used a ```sql fenced block."""
  if not completion or not completion.strip():
    return None, False

  sql_matches = _FENCE_SQL_RE.findall(completion)
  if sql_matches:
    sql = sql_matches[-1].strip()
    return (sql if sql else None), True

  any_matches = _FENCE_ANY_RE.findall(completion)
  if any_matches:
    sql = any_matches[-1].strip()
    if sql:
      return sql, False

  raw = completion.strip()
  stripped = _strip_comments_and_strings(raw).strip()
  if re.match(r"^(SELECT|WITH)\b", stripped, re.IGNORECASE) or _BLOCKED_LEADING_KEYWORDS.match(stripped):
    return raw, False
  return None, False


def _normalize_cell(value: Any) -> Any:
  if value is None:
    return ("null", None)
  if isinstance(value, bool):
    return ("num", float(int(value)))
  if isinstance(value, int):
    return ("num", round(float(value), 6))
  if isinstance(value, float):
    rounded = round(value, 6)
    if rounded == 0.0:
      rounded = 0.0
    return ("num", rounded)
  if isinstance(value, bytes):
    return ("bytes", value)
  return ("str", str(value))


def _normalize_rows(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
  return [tuple(_normalize_cell(cell) for cell in row) for row in rows]


def _has_multiple_statements(sql: str) -> bool:
  cleaned = _strip_comments_and_strings(sql).strip()
  if cleaned.endswith(";"):
    cleaned = cleaned[:-1].strip()
  return ";" in cleaned


class SQLiteVerifier(BaseVerifier):
  """Executes candidate SQL against an ephemeral read-only in-memory SQLite DB."""

  domain = "sql"

  def __init__(
    self,
    *,
    default_timeout_s: float = 1.0,
    max_vm_steps: int = 250_000,
    step_chunk: int = 1_000,
  ) -> None:
    self.default_timeout_s = default_timeout_s
    self.max_vm_steps = max_vm_steps
    self.step_chunk = step_chunk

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
    order_sensitive = bool(problem.get("order_sensitive", False))

    sql, has_format = extract_sql_query(completion)
    fmt_reward = format_reward_weight if has_format else 0.0
    if not sql:
      return VerificationResult(
        passed=False,
        reward=0.0,
        format_reward=0.0,
        passed_tests=0,
        total_tests=1,
        execution_ms=(time.perf_counter() - start) * 1000.0,
        failure_reason="extract_failed",
        stderr_snippet="No SQL code block or SELECT/WITH query found.",
      )

    if _has_multiple_statements(sql):
      return VerificationResult(
        passed=False,
        reward=0.0,
        format_reward=fmt_reward,
        passed_tests=0,
        total_tests=1,
        execution_ms=(time.perf_counter() - start) * 1000.0,
        failure_reason="security_blocked",
        stderr_snippet="Multiple SQL statements are not permitted.",
      )

    cleaned_sql = _strip_comments_and_strings(sql).strip()
    if _BLOCKED_LEADING_KEYWORDS.match(cleaned_sql):
      return VerificationResult(
        passed=False,
        reward=0.0,
        format_reward=fmt_reward,
        passed_tests=0,
        total_tests=1,
        execution_ms=(time.perf_counter() - start) * 1000.0,
        failure_reason="security_blocked",
        stderr_snippet="Write or administrative SQL statement blocked by read-only policy.",
      )

    query_to_run = sql.strip().rstrip(";").strip()
    if not query_to_run:
      return VerificationResult(
        passed=False,
        reward=0.0,
        format_reward=0.0,
        passed_tests=0,
        total_tests=1,
        execution_ms=(time.perf_counter() - start) * 1000.0,
        failure_reason="extract_failed",
        stderr_snippet="Empty SQL query.",
      )

    conn = sqlite3.connect(":memory:")
    try:
      schema_sql = problem.get("schema_sql", "")
      seed_sql = problem.get("seed_sql", "")
      reference_sql = problem.get("reference_sql", "")

      if schema_sql:
        conn.executescript(schema_sql)
      if seed_sql:
        conn.executescript(seed_sql)

      if "expected_rows" in problem and problem["expected_rows"] is not None:
        expected_raw = [tuple(row) for row in problem["expected_rows"]]
      else:
        cur = conn.execute(reference_sql)
        expected_raw = cur.fetchall()

      conn.execute("PRAGMA query_only = ON;")

      blocked_reason: list[str] = []
      timed_out: list[bool] = [False]
      steps_used: list[int] = [0]
      deadline = time.monotonic() + wall_timeout

      def _authorizer(action: int, arg1: str | None, arg2: str | None, db: str | None, trigger: str | None) -> int:
        if action in _ALLOWED_AUTHORIZER_ACTIONS:
          if action == sqlite3.SQLITE_FUNCTION and arg2 and arg2.lower() in _BLOCKED_FUNCTIONS:
            blocked_reason.append(f"Blocked SQL function: {arg2}")
            return sqlite3.SQLITE_DENY
          return sqlite3.SQLITE_OK
        blocked_reason.append(f"Blocked SQLite operation code {action}")
        return sqlite3.SQLITE_DENY

      def _progress() -> int:
        steps_used[0] += self.step_chunk
        if steps_used[0] > self.max_vm_steps or time.monotonic() > deadline:
          timed_out[0] = True
          return 1
        return 0

      conn.set_authorizer(_authorizer)
      conn.set_progress_handler(_progress, self.step_chunk)

      try:
        candidate_raw = conn.execute(query_to_run).fetchall()
      except sqlite3.DatabaseError as exc:
        msg = str(exc)
        if blocked_reason or "not authorized" in msg.lower():
          reason: FailureReason = "security_blocked"
          detail = blocked_reason[0] if blocked_reason else msg
        elif timed_out[0] or "interrupted" in msg.lower():
          reason = "timeout"
          detail = f"SQLite query aborted after step/time cap ({wall_timeout:.2f}s)."
        elif "syntax error" in msg.lower() or "unrecognized token" in msg.lower() or "incomplete input" in msg.lower():
          reason = "syntax_error"
          detail = msg
        else:
          reason = "runtime_error"
          detail = msg
        return VerificationResult(
          passed=False,
          reward=0.0,
          format_reward=fmt_reward,
          passed_tests=0,
          total_tests=1,
          execution_ms=(time.perf_counter() - start) * 1000.0,
          failure_reason=reason,
          stderr_snippet=truncate_stderr(detail),
        )
    finally:
      conn.set_progress_handler(None, 0)
      conn.set_authorizer(None)
      conn.close()

    norm_candidate = _normalize_rows(candidate_raw)
    norm_expected = _normalize_rows(expected_raw)

    if order_sensitive:
      passed = norm_candidate == norm_expected
    else:
      passed = Counter(norm_candidate) == Counter(norm_expected)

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

    snippet = f"Expected {len(norm_expected)} row(s), got {len(norm_candidate)} row(s)."
    if len(norm_expected) == len(norm_candidate) and order_sensitive:
      snippet = "Row values matched count but differed in value or order."
    elif len(norm_expected) == len(norm_candidate):
      snippet = "Row values differed from reference multiset."

    return VerificationResult(
      passed=False,
      reward=0.0,
      format_reward=fmt_reward,
      passed_tests=0,
      total_tests=1,
      execution_ms=elapsed_ms,
      failure_reason="wrong_answer",
      stderr_snippet=truncate_stderr(snippet),
    )
