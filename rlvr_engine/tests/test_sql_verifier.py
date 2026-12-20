"""Tests for SQLiteVerifier correctness, ordering, authorizer, and progress limits."""

from __future__ import annotations

import pytest

from rlvr_engine.verifiers import SQLiteVerifier

SAMPLE_PROBLEM = {
  "id": "sql-test-1",
  "schema_sql": "CREATE TABLE items (id INTEGER, name TEXT, qty INTEGER);",
  "seed_sql": "INSERT INTO items VALUES (1,'a',2),(2,'b',5),(3,'a',2);",
  "reference_sql": "SELECT name, qty FROM items ORDER BY qty DESC, name ASC;",
  "order_sensitive": False,
}


def test_correct_sql_multiset_and_aliases() -> None:
  verifier = SQLiteVerifier()
  completion = "```sql\nSELECT name AS item_name, qty AS count_val FROM items;\n```"
  res = verifier.verify(completion, SAMPLE_PROBLEM, format_reward_weight=0.1)
  assert res.passed is True
  assert res.reward == 1.0
  assert res.format_reward == pytest.approx(0.1)
  assert res.failure_reason is None


def test_multiset_detects_missing_duplicates() -> None:
  verifier = SQLiteVerifier()
  res = verifier.verify("```sql\nSELECT DISTINCT name, qty FROM items;\n```", SAMPLE_PROBLEM)
  assert res.passed is False
  assert res.reward == 0.0
  assert res.failure_reason == "wrong_answer"


def test_order_sensitive_comparison() -> None:
  verifier = SQLiteVerifier()
  ordered_problem = dict(SAMPLE_PROBLEM, order_sensitive=True)
  wrong_order = "```sql\nSELECT name, qty FROM items ORDER BY qty ASC;\n```"
  res = verifier.verify(wrong_order, ordered_problem)
  assert res.passed is False
  assert res.reward == 0.0
  assert res.failure_reason == "wrong_answer"

  right_order = "SELECT name, qty FROM items ORDER BY qty DESC, name ASC;"
  res_ok = verifier.verify(right_order, ordered_problem, format_reward_weight=0.1)
  assert res_ok.passed is True
  assert res_ok.format_reward == 0.0


def test_syntax_and_extract_failures() -> None:
  verifier = SQLiteVerifier()
  syn = verifier.verify("```sql\nSELCT * FORM items;\n```", SAMPLE_PROBLEM)
  assert syn.reward == 0.0
  assert syn.failure_reason == "syntax_error"

  ext = verifier.verify("You should query the items table and sort by qty.", SAMPLE_PROBLEM)
  assert ext.reward == 0.0
  assert ext.failure_reason == "extract_failed"


@pytest.mark.parametrize(
  "malicious_sql",
  [
    "```sql\nDROP TABLE items;\n```",
    "```sql\nDELETE FROM items;\n```",
    "```sql\nINSERT INTO items VALUES (4,'c',1);\n```",
    "```sql\nATTACH DATABASE '/tmp/pwn.db' AS pwn;\n```",
    "```sql\nPRAGMA writable_schema = ON;\n```",
    "```sql\nSELECT * FROM items; DROP TABLE items;\n```",
  ],
)
def test_destructive_sql_is_blocked(malicious_sql: str) -> None:
  verifier = SQLiteVerifier()
  res = verifier.verify(malicious_sql, SAMPLE_PROBLEM)
  assert res.passed is False
  assert res.reward == 0.0
  assert res.failure_reason == "security_blocked"


def test_recursive_cte_infinite_loop_aborts_cleanly() -> None:
  verifier = SQLiteVerifier(max_vm_steps=20_000, step_chunk=1_000)
  query = (
    "```sql\n"
    "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt) "
    "SELECT SUM(x) FROM cnt;\n"
    "```"
  )
  res = verifier.verify(query, SAMPLE_PROBLEM, timeout_s=0.5)
  assert res.passed is False
  assert res.reward == 0.0
  assert res.failure_reason == "timeout"
