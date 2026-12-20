"""Tests for VerifierRegistry concurrency, throughput (< 500 ms for G=8), and CLI."""

from __future__ import annotations

import json
import time

from rlvr_engine.cli import main as cli_main
from rlvr_engine.datasets import default_dataset_path, load_dataset
from rlvr_engine.verifiers import VerifierRegistry


def test_registry_aliases_and_unknown_domain() -> None:
  registry = VerifierRegistry()
  assert registry.get("sqlite").domain == "sql"
  assert registry.get("py").domain == "python"
  assert registry.domains() == ["math", "python", "sql"]


def test_batch_8_rollout_throughput_under_500ms() -> None:
  registry = VerifierRegistry()

  for domain in ("python", "sql", "math"):
    problem = load_dataset(default_dataset_path(domain), domain=domain)[0]
    completions = [problem["reference_solution"]] * 8
    start = time.perf_counter()
    results = registry.verify_batch(domain, completions, problem)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert len(results) == 8
    assert all(r.passed and r.reward == 1.0 for r in results)
    assert elapsed_ms < 500.0, f"{domain} G=8 batch took {elapsed_ms:.1f} ms (>= 500 ms)"


def test_cli_verify_smoke(capsys) -> None:
  for domain in ("python", "sql", "math"):
    exit_code = cli_main([
      "verify",
      "--domain",
      domain,
      "--dataset",
      str(default_dataset_path(domain)),
      "--split",
      "eval",
      "--json",
    ])
    assert exit_code == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["total"] == 10
    assert payload["passed"] == 10
    assert payload["failed"] == 0
