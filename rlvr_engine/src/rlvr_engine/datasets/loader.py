"""JSONL dataset loader and schema validator for Python, SQL, and Math RLVR problems."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..verifiers.registry import VerifierRegistry

_DATASETS_DIR = Path(__file__).resolve().parent
_DEFAULT_FILES = {
  "python": "python_starter.jsonl",
  "sql": "sql_starter.jsonl",
  "math": "math_starter.jsonl",
}
_VALID_SPLITS = frozenset({"train", "eval"})
_VALID_DIFFICULTIES = frozenset({"easy", "medium", "hard"})


class DatasetValidationError(ValueError):
  """Raised when a JSONL dataset fails schema validation."""


def default_dataset_path(domain: str) -> Path:
  canonical = VerifierRegistry.normalize_domain(domain)
  if canonical not in _DEFAULT_FILES:
    raise KeyError(f"No bundled starter dataset for domain {domain!r}.")
  return _DATASETS_DIR / _DEFAULT_FILES[canonical]


def validate_record(record: Any, *, expected_domain: str | None = None, line_number: int | None = None) -> dict[str, Any]:
  prefix = f"Line {line_number}: " if line_number is not None else ""
  if not isinstance(record, dict):
    raise DatasetValidationError(f"{prefix}Expected JSON object, got {type(record).__name__}.")

  for key in ("id", "domain", "split", "prompt", "reference_solution"):
    if key not in record or not isinstance(record[key], str) or not record[key].strip():
      raise DatasetValidationError(f"{prefix}Missing or empty required string field {key!r}.")

  domain = VerifierRegistry.normalize_domain(record["domain"])
  if domain not in _DEFAULT_FILES:
    raise DatasetValidationError(f"{prefix}Unsupported domain {record['domain']!r}.")
  if expected_domain is not None and domain != VerifierRegistry.normalize_domain(expected_domain):
    raise DatasetValidationError(f"{prefix}Expected domain {expected_domain!r}, got {record['domain']!r}.")

  if record["split"] not in _VALID_SPLITS:
    raise DatasetValidationError(f"{prefix}Invalid split {record['split']!r}; expected 'train' or 'eval'.")

  difficulty = record.get("difficulty", "medium")
  if difficulty not in _VALID_DIFFICULTIES:
    raise DatasetValidationError(f"{prefix}Invalid difficulty {difficulty!r}; expected one of {sorted(_VALID_DIFFICULTIES)}.")

  if domain == "python":
    tests = record.get("tests")
    if not isinstance(tests, list) or len(tests) == 0:
      raise DatasetValidationError(f"{prefix}Python problem must define a non-empty 'tests' list.")
    for idx, test_item in enumerate(tests):
      if isinstance(test_item, dict):
        assertion = test_item.get("assertion")
      else:
        assertion = test_item
      if not isinstance(assertion, str) or not assertion.strip():
        raise DatasetValidationError(f"{prefix}Python test #{idx + 1} must be a non-empty assertion string.")
    if "entry_point" in record and (not isinstance(record["entry_point"], str) or not record["entry_point"].strip()):
      raise DatasetValidationError(f"{prefix}Invalid 'entry_point' field.")

  elif domain == "sql":
    for key in ("schema_sql", "reference_sql"):
      if key not in record or not isinstance(record[key], str) or not record[key].strip():
        raise DatasetValidationError(f"{prefix}SQL problem requires non-empty string field {key!r}.")
    if "seed_sql" in record and not isinstance(record["seed_sql"], str):
      raise DatasetValidationError(f"{prefix}SQL 'seed_sql' must be a string.")
    if "order_sensitive" in record and not isinstance(record["order_sensitive"], bool):
      raise DatasetValidationError(f"{prefix}SQL 'order_sensitive' must be a boolean.")

  elif domain == "math":
    if "answer" not in record or not str(record["answer"]).strip():
      raise DatasetValidationError(f"{prefix}Math problem requires non-empty 'answer' field.")

  normalized = dict(record)
  normalized["domain"] = domain
  normalized["difficulty"] = difficulty
  return normalized


def load_dataset(
  path: str | Path,
  *,
  domain: str | None = None,
  split: str | None = None,
) -> list[dict[str, Any]]:
  dataset_path = Path(path)
  if not dataset_path.exists():
    raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

  if split is not None and split != "all" and split not in _VALID_SPLITS:
    raise DatasetValidationError(f"Invalid split filter {split!r}; expected 'all', 'train', or 'eval'.")

  records: list[dict[str, Any]] = []
  seen_ids: set[str] = set()
  with dataset_path.open("r", encoding="utf-8") as handle:
    for lineno, raw_line in enumerate(handle, start=1):
      line = raw_line.strip()
      if not line:
        continue
      try:
        parsed = json.loads(line)
      except json.JSONDecodeError as exc:
        raise DatasetValidationError(f"Line {lineno}: Invalid JSON — {exc.msg}") from exc
      validated = validate_record(parsed, expected_domain=domain, line_number=lineno)
      if validated["id"] in seen_ids:
        raise DatasetValidationError(f"Line {lineno}: Duplicate problem id {validated['id']!r}.")
      seen_ids.add(validated["id"])
      if split is None or split == "all" or validated["split"] == split:
        records.append(validated)

  if not records:
    raise DatasetValidationError(f"Dataset {dataset_path} yielded 0 problems for split={split!r}.")
  return records


def split_dataset(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
  train = [r for r in records if r["split"] == "train"]
  eval_set = [r for r in records if r["split"] == "eval"]
  return train, eval_set
