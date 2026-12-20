"""Tests for starter datasets, schema validation, and all 150 reference solutions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rlvr_engine.datasets import (
  DatasetValidationError,
  default_dataset_path,
  load_dataset,
  split_dataset,
  validate_record,
)
from rlvr_engine.verifiers import VerifierRegistry


@pytest.mark.parametrize("domain", ["python", "sql", "math"])
def test_starter_dataset_counts_and_splits(domain: str) -> None:
  path = default_dataset_path(domain)
  records = load_dataset(path, domain=domain)
  assert len(records) == 50
  train, eval_set = split_dataset(records)
  assert len(train) == 40
  assert len(eval_set) == 10
  ids = [r["id"] for r in records]
  assert len(set(ids)) == 50


def test_all_150_reference_solutions_pass_verifiers() -> None:
  registry = VerifierRegistry()
  for domain in ("python", "sql", "math"):
    records = load_dataset(default_dataset_path(domain), domain=domain)
    completions = [r["reference_solution"] for r in records]
    results = registry.verify_batch(domain, completions, records, format_reward_weight=0.1)
    failures = [
      (r["id"], res.failure_reason, res.stderr_snippet)
      for r, res in zip(records, results)
      if not res.passed or res.reward != 1.0
    ]
    assert not failures, f"{domain} reference failures: {failures}"
    assert all(res.format_reward == pytest.approx(0.1) for res in results)


def test_custom_jsonl_validation_errors(tmp_path: Path) -> None:
  bad_json = tmp_path / "bad.jsonl"
  bad_json.write_text("{not json\n", encoding="utf-8")
  with pytest.raises(DatasetValidationError, match="Invalid JSON"):
    load_dataset(bad_json)

  dup_ids = tmp_path / "dup.jsonl"
  row = {
    "id": "m1",
    "domain": "math",
    "split": "train",
    "prompt": "1+1?",
    "answer": "2",
    "reference_solution": "\\boxed{2}",
  }
  dup_ids.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
  with pytest.raises(DatasetValidationError, match="Duplicate problem id"):
    load_dataset(dup_ids, domain="math")

  with pytest.raises(DatasetValidationError, match="tests"):
    validate_record({
      "id": "p1",
      "domain": "python",
      "split": "train",
      "prompt": "x",
      "reference_solution": "```python\nx=1\n```",
      "tests": [],
    })
