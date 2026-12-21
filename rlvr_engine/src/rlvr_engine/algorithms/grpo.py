"""Vanilla GRPO advantages, unbiased Schulman k3 KL, and PPO-clipped loss in MLX."""

from __future__ import annotations

import mlx.core as mx


def schulman_k3_kl(logp_theta: mx.array, logp_ref: mx.array) -> mx.array:
  """Unbiased non-negative Schulman k3 KL estimator: exp(log_ref - log_theta) - (log_ref - log_theta) - 1."""
  log_ratio = mx.clip(logp_ref.astype(mx.float32) - logp_theta.astype(mx.float32), -20.0, 20.0)
  return mx.exp(log_ratio) - log_ratio - 1.0


def compute_policy_entropy(log_probs: mx.array) -> mx.array:
  """Compute token-level Shannon entropy H(pi) = -sum(p * log p) in float32."""
  lp = mx.clip(log_probs.astype(mx.float32), -40.0, 0.0)
  probs = mx.exp(lp)
  return -mx.sum(probs * lp, axis=-1)


def compute_grpo_advantages(rewards: mx.array, eps: float = 1e-6) -> mx.array:
  """Group-relative advantage with std normalization: (r_i - mean(r)) / (std(r) + eps)."""
  r = rewards.astype(mx.float32)
  if r.size == 0 or float((mx.max(r) - mx.min(r)).item()) <= 1e-6:
    return mx.zeros_like(r)
  mean = mx.mean(r)
  centered = r - mean
  std = mx.sqrt(mx.mean(centered * centered))
  return centered / (std + eps)


def grpo_loss(
  logp_theta: mx.array,
  logp_old: mx.array,
  logp_ref: mx.array,
  advantages: mx.array,
  completion_mask: mx.array,
  *,
  clip_eps: float = 0.20,
  clip_high: float | None = None,
  token_level_loss: bool = False,
  kl_beta: float = 0.04,
) -> tuple[mx.array, dict[str, mx.array]]:
  """Vanilla GRPO objective with optional Clip-Higher and token-level loss averaging."""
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
    seq_lengths = mx.maximum(mx.sum(mask, axis=1), 1.0)
    per_seq_loss = mx.sum(token_loss, axis=1) / seq_lengths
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
