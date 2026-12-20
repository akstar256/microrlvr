"""Held-out Pass@1 / Pass@k evaluator supporting paired base vs. post-RL comparison."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Sequence

import mlx.core as mx
from mlx_lm import load as mlx_load
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.utils import load_adapters

from .datasets import default_dataset_path, load_dataset
from .trainer import _format_prompt, disable_lora
from .verifiers import VerifierRegistry


def pass_at_k(n: int, c: int, k: int) -> float:
  """Unbiased Pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
  if k <= 0:
    raise ValueError(f"k must be positive, got {k}.")
  if n < k:
    raise ValueError(f"n ({n}) must be >= k ({k}).")
  if c < 0 or c > n:
    raise ValueError(f"c ({c}) must be in [0, {n}].")
  if n - c < k:
    return 1.0
  return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def _generate_samples(
  model: Any,
  tokenizer: Any,
  prompt_ids: list[int],
  *,
  n_samples: int,
  max_tokens: int,
  temperature: float,
  top_p: float,
) -> tuple[list[str], int]:
  prompt_arr = mx.array(prompt_ids, dtype=mx.int32)
  effective_temp = temperature if n_samples > 1 else max(0.0, temperature)
  sampler = make_sampler(temp=effective_temp, top_p=top_p)

  eos_ids = set(getattr(tokenizer, "eos_token_ids", set()) or set())
  eos_single = getattr(tokenizer, "eos_token_id", None)
  if eos_single is not None:
    eos_ids.add(int(eos_single))

  texts: list[str] = []
  total_tokens = 0
  for _ in range(n_samples):
    tokens: list[int] = []
    for tok, _logprobs in generate_step(prompt_arr, model, max_tokens=max_tokens, sampler=sampler):
      tok_id = int(tok.item()) if hasattr(tok, "item") else int(tok)
      if tok_id in eos_ids:
        if not tokens:
          tokens.append(tok_id)
        break
      tokens.append(tok_id)
    if not tokens:
      tokens = [int(eos_single) if eos_single is not None else 0]
    texts.append(tokenizer.decode(tokens))
    total_tokens += len(tokens)
  mx.clear_cache()
  return texts, total_tokens


def _evaluate_active_model(
  model: Any,
  tokenizer: Any,
  problems: Sequence[dict[str, Any]],
  *,
  domain: str,
  registry: VerifierRegistry,
  n_samples: int,
  k_values: Sequence[int],
  max_tokens: int,
  temperature: float,
  top_p: float,
  seed: int,
) -> dict[str, Any]:
  mx.random.seed(seed)
  t_start = time.perf_counter()
  problem_results: list[dict[str, Any]] = []
  total_tokens = 0
  total_length_sum = 0
  total_samples = 0

  for problem in problems:
    prompt_text = _format_prompt(tokenizer, problem)
    prompt_ids = list(tokenizer.encode(prompt_text))
    samples, gen_toks = _generate_samples(
      model,
      tokenizer,
      prompt_ids,
      n_samples=n_samples,
      max_tokens=max_tokens,
      temperature=temperature,
      top_p=top_p,
    )
    total_tokens += gen_toks
    total_length_sum += gen_toks
    total_samples += n_samples

    results = registry.verify_batch(domain, samples, problem)
    passed_count = sum(1 for r in results if r.passed)
    failure_reasons = [r.failure_reason for r in results if not r.passed and r.failure_reason]
    pk = {str(k): round(pass_at_k(n_samples, passed_count, k), 4) for k in k_values if k <= n_samples}

    problem_results.append({
      "id": problem["id"],
      "passed_count": passed_count,
      "n_samples": n_samples,
      "pass_at_k": pk,
      "failure_reasons": failure_reasons,
      "mean_tokens": round(gen_toks / max(1, n_samples), 2),
    })

  elapsed_s = max(1e-6, time.perf_counter() - t_start)
  aggregate_pk: dict[str, float] = {}
  for k in k_values:
    if k <= n_samples and problem_results:
      key = str(k)
      aggregate_pk[key] = round(
        sum(pr["pass_at_k"][key] for pr in problem_results) / len(problem_results),
        4,
      )

  return {
    "pass_at_k": aggregate_pk,
    "mean_completion_length": round(total_length_sum / max(1, total_samples), 2),
    "tokens_per_sec": round(total_tokens / elapsed_s, 1),
    "total_problems": len(problem_results),
    "problem_results": problem_results,
  }


def evaluate_model_split(
  *,
  model_id: str,
  domain: str,
  split: str = "eval",
  dataset_path: str | Path | None = None,
  adapter_path: str | Path | None = None,
  compare_base: bool = False,
  k_values: Sequence[int] = (1, 4),
  n_samples: int = 4,
  max_tokens: int = 256,
  temperature: float = 0.6,
  top_p: float = 0.95,
  max_problems: int | None = None,
  seed: int = 42,
) -> dict[str, Any]:
  """Evaluate base model and/or post-RL LoRA adapter on a held-out dataset split."""
  canonical_domain = VerifierRegistry.normalize_domain(domain)
  ds_path = Path(dataset_path) if dataset_path else default_dataset_path(canonical_domain)
  problems = load_dataset(ds_path, domain=canonical_domain, split=split)
  if max_problems is not None and max_problems > 0:
    problems = problems[:max_problems]

  valid_k = sorted({int(k) for k in k_values if int(k) >= 1 and int(k) <= n_samples})
  if not valid_k:
    valid_k = [1]

  model, tokenizer = mlx_load(model_id)
  model.freeze()
  has_adapter = adapter_path is not None and str(adapter_path).strip() != ""
  if has_adapter:
    load_adapters(model, str(adapter_path))

  registry = VerifierRegistry()
  base_metrics: dict[str, Any] | None = None
  if has_adapter and compare_base:
    with disable_lora(model):
      base_metrics = _evaluate_active_model(
        model,
        tokenizer,
        problems,
        domain=canonical_domain,
        registry=registry,
        n_samples=n_samples,
        k_values=valid_k,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
      )

  primary_metrics = _evaluate_active_model(
    model,
    tokenizer,
    problems,
    domain=canonical_domain,
    registry=registry,
    n_samples=n_samples,
    k_values=valid_k,
    max_tokens=max_tokens,
    temperature=temperature,
    top_p=top_p,
    seed=seed,
  )

  flips: list[dict[str, Any]] = []
  if base_metrics is not None:
    for b_res, p_res in zip(base_metrics["problem_results"], primary_metrics["problem_results"]):
      b_any = b_res["passed_count"] > 0
      p_any = p_res["passed_count"] > 0
      if b_any != p_any or b_res["passed_count"] != p_res["passed_count"]:
        flips.append({
          "id": p_res["id"],
          "improved": p_res["passed_count"] > b_res["passed_count"],
          "base_passed": b_res["passed_count"],
          "post_rl_passed": p_res["passed_count"],
        })

  return {
    "model_id": model_id,
    "adapter_path": str(adapter_path) if has_adapter else None,
    "domain": canonical_domain,
    "split": split,
    "n_samples": n_samples,
    "k_values": valid_k,
    "base": base_metrics,
    "post_rl": primary_metrics,
    "flips": flips,
  }
