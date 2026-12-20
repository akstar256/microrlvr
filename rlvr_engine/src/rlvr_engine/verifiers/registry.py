"""Registry and concurrent batch runner for deterministic RLVR verifiers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

from .base import BaseVerifier, VerificationResult
from .math_verifier import MathVerifier
from .python_sandbox import PythonSandboxVerifier
from .sql_verifier import SQLiteVerifier

_DOMAIN_ALIASES = {
  "python": "python",
  "py": "python",
  "sql": "sql",
  "sqlite": "sql",
  "math": "math",
}


class VerifierRegistry:
  """Central registry resolving domains to verifiers and running rollout groups concurrently."""

  def __init__(self, verifiers: dict[str, BaseVerifier] | None = None) -> None:
    if verifiers is None:
      self._verifiers: dict[str, BaseVerifier] = {
        "python": PythonSandboxVerifier(),
        "sql": SQLiteVerifier(),
        "math": MathVerifier(),
      }
    else:
      self._verifiers = dict(verifiers)

  @staticmethod
  def normalize_domain(domain: str) -> str:
    key = domain.strip().lower()
    return _DOMAIN_ALIASES.get(key, key)

  def domains(self) -> list[str]:
    return sorted(self._verifiers.keys())

  def get(self, domain: str) -> BaseVerifier:
    normalized = self.normalize_domain(domain)
    if normalized not in self._verifiers:
      raise KeyError(f"Unknown verifier domain {domain!r}. Available: {self.domains()}")
    return self._verifiers[normalized]

  def verify(
    self,
    domain: str,
    completion: str,
    problem: dict[str, Any],
    *,
    partial_reward: bool = False,
    format_reward_weight: float = 0.0,
    timeout_s: float | None = None,
  ) -> VerificationResult:
    verifier = self.get(domain)
    return verifier.verify(
      completion,
      problem,
      partial_reward=partial_reward,
      format_reward_weight=format_reward_weight,
      timeout_s=timeout_s,
    )

  def verify_batch(
    self,
    domain: str,
    completions: Sequence[str],
    problems: dict[str, Any] | Sequence[dict[str, Any]],
    *,
    max_workers: int | None = None,
    partial_reward: bool = False,
    format_reward_weight: float = 0.0,
    timeout_s: float | None = None,
  ) -> list[VerificationResult]:
    """Verify a group of completions concurrently while preserving input order."""
    verifier = self.get(domain)
    count = len(completions)
    if count == 0:
      return []

    if isinstance(problems, dict):
      problem_list = [problems] * count
    else:
      if len(problems) != count:
        raise ValueError(f"Expected {count} problems to match completions, got {len(problems)}.")
      problem_list = list(problems)

    workers = max_workers if max_workers is not None else min(max(1, count), 8)
    if workers == 1 or count == 1:
      return [
        verifier.verify(
          c,
          p,
          partial_reward=partial_reward,
          format_reward_weight=format_reward_weight,
          timeout_s=timeout_s,
        )
        for c, p in zip(completions, problem_list)
      ]

    def _run_one(item: tuple[str, dict[str, Any]]) -> VerificationResult:
      c, p = item
      return verifier.verify(
        c,
        p,
        partial_reward=partial_reward,
        format_reward_weight=format_reward_weight,
        timeout_s=timeout_s,
      )

    with ThreadPoolExecutor(max_workers=workers) as executor:
      return list(executor.map(_run_one, zip(completions, problem_list)))
