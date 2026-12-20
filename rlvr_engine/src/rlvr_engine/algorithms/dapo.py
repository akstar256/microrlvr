"""DAPO enhancements: asymmetric Clip-Higher, Dynamic Sampling, and token-level loss averaging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import mlx.core as mx

from .grpo import schulman_k3_kl


@dataclass(slots=True)
class DAPOConfig:
  clip_low: float = 0.20
  clip_high: float = 0.28
  dynamic_sampling: bool = True
  token_level_loss: bool = True
  kl_beta: float = 0.04
  max_length: int = 512
  use_dr_grpo_advantage: bool = True
  eps: float = 1e-6
  max_resample_attempts: int = 8


def is_zero_variance_group(rewards: Sequence[float] | mx.array, tol: float = 1e-8) -> bool:
  """Return True for 0/G all-fail or G/G all-pass groups with zero reward variance."""
  if isinstance(rewards, mx.array):
    if rewards.size <= 1:
      return True
    r = rewards.astype(mx.float32)
    spread = float((mx.max(r) - mx.min(r)).item())
    return spread <= tol
  if len(rewards) <= 1:
    return True
  return (max(rewards) - min(rewards)) <= tol


def dapo_loss(
  logp_theta: mx.array,
  logp_old: mx.array,
  logp_ref: mx.array,
  advantages: mx.array,
  completion_mask: mx.array,
  *,
  config: DAPOConfig | None = None,
) -> tuple[mx.array, dict[str, mx.array]]:
  """DAPO objective with asymmetric Clip-Higher and optional global token-level averaging."""
  cfg = config or DAPOConfig()
  lp_theta = logp_theta.astype(mx.float32)
  lp_old = logp_old.astype(mx.float32)
  lp_ref = logp_ref.astype(mx.float32)
  mask = completion_mask.astype(mx.float32)
  adv = advantages.astype(mx.float32)[:, None]

  log_ratio = mx.clip(lp_theta - lp_old, -20.0, 20.0)
  ratio = mx.exp(log_ratio)
  low_bound = 1.0 - cfg.clip_low
  high_bound = 1.0 + cfg.clip_high
  clipped_ratio = mx.clip(ratio, low_bound, high_bound)

  surr1 = ratio * adv
  surr2 = clipped_ratio * adv
  pg_loss = -mx.minimum(surr1, surr2)

  kl = schulman_k3_kl(lp_theta, lp_ref)
  token_loss = (pg_loss + cfg.kl_beta * kl) * mask
  token_count = mx.maximum(mx.sum(mask), 1.0)

  if cfg.token_level_loss:
    loss = mx.sum(token_loss) / token_count
  else:
    norm_const = float(max(1, cfg.max_length))
    loss = mx.mean(mx.sum(token_loss, axis=1) / norm_const)

  mean_kl = mx.sum(kl * mask) / token_count
  mean_pg = mx.sum(pg_loss * mask) / token_count
  clipped_low = (ratio < low_bound).astype(mx.float32)
  clipped_high = (ratio > high_bound).astype(mx.float32)
  clip_fraction = mx.sum((clipped_low + clipped_high) * mask) / token_count

  return loss, {
    "mean_kl": mean_kl,
    "mean_pg_loss": mean_pg,
    "clip_fraction": clip_fraction,
    "clip_low_fraction": mx.sum(clipped_low * mask) / token_count,
    "clip_high_fraction": mx.sum(clipped_high * mask) / token_count,
  }
