"""Unified verifier contract and result dataclasses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Literal

FailureReason = Literal[
  "wrong_answer",
  "syntax_error",
  "runtime_error",
  "timeout",
  "memory_limit",
  "security_blocked",
  "extract_failed",
]

MAX_STDERR_CHARS = 512


def truncate_stderr(text: str | None, limit: int = MAX_STDERR_CHARS) -> str:
  if not text:
    return ""
  cleaned = text.strip()
  if len(cleaned) <= limit:
    return cleaned
  return cleaned[: limit - 1] + "…"


@dataclass(slots=True)
class VerificationResult:
  passed: bool
  reward: float
  format_reward: float
  passed_tests: int
  total_tests: int
  execution_ms: float
  failure_reason: FailureReason | None = None
  stderr_snippet: str = ""

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)


class BaseVerifier(ABC):
  """Abstract interface for deterministic domain verifiers."""

  domain: str

  @abstractmethod
  def verify(
    self,
    completion: str,
    problem: dict[str, Any],
    *,
    partial_reward: bool = False,
    format_reward_weight: float = 0.0,
    timeout_s: float | None = None,
  ) -> VerificationResult:
    """Verify a single model completion against a problem specification."""
