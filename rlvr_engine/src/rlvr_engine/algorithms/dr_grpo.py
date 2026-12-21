"""Bias-fixed Dr. GRPO advantages and fixed-length-normalized loss in MLX."""

from __future__ import annotations

import mlx.core as mx

from .grpo import schulman_k3_kl


def compute_dr_grpo_advantages(rewards: mx.array) -> mx.array:
  """Dr. GRPO removes std(r) division so prompt difficulty does not skew gradient scale."""
  r = rewards.astype(mx.float32)
  if r.size == 0 or float((mx.max(r) - mx.min(r)).item()) <= 1e-6:
    return mx.zeros_like(r)
  return r - mx.mean(r)


def dr_grpo_loss(
  logp_theta: mx.array,
  logp_old: mx.array,
  logp_ref: mx.array,
  advantages: mx.array,
  completion_mask: mx.array,
  *,
  max_length: int,
  clip_eps: float = 0.20,
  clip_high: float | None = None,
  token_level_loss: bool = False,
  kl_beta: float = 0.04,
) -> tuple[mx.array, dict[str, mx.array]]:
  """Dr. GRPO objective with fixed 1/L_max scaling and optional Clip-Higher/token-level loss."""
  lp_theta = logp_theta.astype(mx.float32)
  lp_old = logp_old.astype(mx.float32)
  lp_ref = logp_ref.astype(mx.float32)
  mask = completion_mask.astype(mx.float32)
  adv = advantages.astype(mx.float32)[:, None]

  upper_clip = clip_eps if clip_high is None else clip_high
  log_ratio = mx.clip(lp_theta - lp_old, -20.0, 20.0)
  ratio = mx.exp(log_ratio)
  clipped_ratio = mx.clip(ratio, 1.0 - clip_eps, 1.0 + upper_clip)

  surr1 = ratio * adv
  surr2 = clipped_ratio * adv
  pg_loss = -mx.minimum(surr1, surr2)

  kl = schulman_k3_kl(lp_theta, lp_ref)
  token_loss = (pg_loss + kl_beta * kl) * mask

  token_count = mx.maximum(mx.sum(mask), 1.0)
  if token_level_loss:
    loss = mx.sum(token_loss) / token_count
  else:
    norm_const = float(max(1, max_length))
    per_seq_loss = mx.sum(token_loss, axis=1) / norm_const
    loss = mx.mean(per_seq_loss)

  mean_kl = mx.sum(kl * mask) / token_count
  mean_pg = mx.sum(pg_loss * mask) / token_count
  is_clipped = ((ratio < (1.0 - clip_eps)) | (ratio > (1.0 + upper_clip))).astype(mx.float32)
  clip_fraction = mx.sum(is_clipped * mask) / token_count

  return loss, {
    "mean_kl": mean_kl,
    "mean_pg_loss": mean_pg,
    "clip_fraction": clip_fraction,
  }
