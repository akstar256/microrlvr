"""Mathematical unit tests for GRPO, Dr. GRPO, DAPO, and zero-copy LoRA reference logprobs."""

from __future__ import annotations

import copy
import math

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load as mlx_load
from mlx_lm.tuner.lora import LoRALinear
import pytest

from rlvr_engine.algorithms import (
  DAPOConfig,
  compute_dr_grpo_advantages,
  compute_grpo_advantages,
  dapo_loss,
  dr_grpo_loss,
  grpo_loss,
  is_zero_variance_group,
  schulman_k3_kl,
)
from rlvr_engine.trainer import (
  TrainerConfig,
  apply_lora_adapters,
  compute_completion_logprobs_and_entropy,
  compute_reference_logprobs_zero_copy,
  disable_lora,
)


def test_schulman_k3_kl_is_non_negative_and_zero_at_match() -> None:
  lp = mx.array([-1.2, -0.3, -4.5, -2.1], dtype=mx.float32)
  assert float(mx.max(mx.abs(schulman_k3_kl(lp, lp))).item()) == pytest.approx(0.0, abs=1e-6)

  other = mx.array([-1.8, -0.1, -3.2, -2.9], dtype=mx.float32)
  kl = schulman_k3_kl(lp, other)
  assert bool(mx.all(kl >= 0.0).item())
  assert float(mx.mean(kl).item()) > 0.0


def test_dr_grpo_removes_std_difficulty_distortion() -> None:
  hard_or_noisy = mx.array([1.0, 0.0, 0.0, 0.0], dtype=mx.float32)
  tiny_gap = mx.array([0.51, 0.49, 0.49, 0.49], dtype=mx.float32)

  grpo_big = compute_grpo_advantages(hard_or_noisy)
  grpo_tiny = compute_grpo_advantages(tiny_gap)
  # Vanilla GRPO inflates tiny reward gaps to almost identical advantage magnitude.
  assert float(grpo_big[0].item()) == pytest.approx(float(grpo_tiny[0].item()), abs=1e-3)

  dr_big = compute_dr_grpo_advantages(hard_or_noisy)
  dr_tiny = compute_dr_grpo_advantages(tiny_gap)
  assert float(dr_big[0].item()) == pytest.approx(0.75, abs=1e-5)
  assert float(dr_tiny[0].item()) == pytest.approx(0.015, abs=1e-5)
  assert float(dr_big[0].item()) / float(dr_tiny[0].item()) == pytest.approx(50.0, rel=1e-3)


def test_dr_grpo_removes_per_response_length_bias() -> None:
  # Sequence 0: short wrong answer (len 4). Sequence 1: long wrong answer (len 16).
  mask = mx.array(
    [
      [1.0] * 4 + [0.0] * 12,
      [1.0] * 16,
    ],
    dtype=mx.float32,
  )
  base_lp = mx.full((2, 16), -2.0, dtype=mx.float32)
  advantages = mx.array([-0.5, -0.5], dtype=mx.float32)

  def grpo_fn(lp: mx.array) -> mx.array:
    loss, _ = grpo_loss(lp, base_lp, base_lp, advantages, mask, clip_eps=0.2, kl_beta=0.0)
    return loss

  def dr_grpo_fn(lp: mx.array) -> mx.array:
    loss, _ = dr_grpo_loss(lp, base_lp, base_lp, advantages, mask, max_length=16, clip_eps=0.2, kl_beta=0.0)
    return loss

  g_grpo = mx.grad(grpo_fn)(base_lp)
  g_dr = mx.grad(dr_grpo_fn)(base_lp)
  mx.eval(g_grpo, g_dr)

  # Vanilla GRPO penalizes each token of the short response 4x harder (16 / 4 = 4.0).
  short_grpo = abs(float(g_grpo[0, 0].item()))
  long_grpo = abs(float(g_grpo[1, 0].item()))
  assert short_grpo / long_grpo == pytest.approx(4.0, rel=1e-4)

  # Dr. GRPO produces identical per-token gradient magnitude regardless of length.
  short_dr = abs(float(g_dr[0, 0].item()))
  long_dr = abs(float(g_dr[1, 0].item()))
  assert short_dr == pytest.approx(long_dr, rel=1e-5)


def test_dapo_dynamic_sampling_and_clip_higher_and_token_averaging() -> None:
  assert is_zero_variance_group([0.0, 0.0, 0.0, 0.0]) is True
  assert is_zero_variance_group([1.0, 1.0, 1.0, 1.0]) is True
  assert is_zero_variance_group([1.1, 1.1, 1.1, 1.1]) is True
  assert is_zero_variance_group([1.0, 0.0, 0.0, 1.0]) is False

  # ratio = exp(0.22314) ~= 1.25: clipped by symmetric 0.20, NOT clipped by DAPO clip_high=0.28.
  shift = math.log(1.25)
  lp_old = mx.array([[-2.0, -2.0]], dtype=mx.float32)
  lp_theta = mx.array([[-2.0 + shift, -2.0 + shift]], dtype=mx.float32)
  mask = mx.array([[1.0, 1.0]], dtype=mx.float32)
  adv = mx.array([1.0], dtype=mx.float32)

  _, grpo_metrics = grpo_loss(lp_theta, lp_old, lp_old, adv, mask, clip_eps=0.20, kl_beta=0.0)
  _, dapo_metrics = dapo_loss(
    lp_theta,
    lp_old,
    lp_old,
    adv,
    mask,
    config=DAPOConfig(clip_low=0.20, clip_high=0.28, kl_beta=0.0, token_level_loss=True),
  )
  mx.eval(grpo_metrics, dapo_metrics)

  assert float(grpo_metrics["clip_fraction"].item()) == pytest.approx(1.0)
  assert float(dapo_metrics["clip_high_fraction"].item()) == pytest.approx(0.0)
  assert float(dapo_metrics["clip_fraction"].item()) == pytest.approx(0.0)

  # Token-level loss averaging weights tokens equally across uneven sequence lengths.
  uneven_mask = mx.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=mx.float32)
  lp_u = mx.zeros((2, 4), dtype=mx.float32)
  adv_u = mx.array([1.0, -1.0], dtype=mx.float32)
  tok_loss, _ = dapo_loss(
    lp_u,
    lp_u,
    lp_u,
    adv_u,
    uneven_mask,
    config=DAPOConfig(kl_beta=0.0, token_level_loss=True),
  )
  # -(2*1 + 4*(-1)) / 6 = 2/6 = 1/3
  assert float(tok_loss.item()) == pytest.approx(1.0 / 3.0, abs=1e-5)


def test_lora_toggle_matches_independent_frozen_reference_model() -> None:
  mx.random.seed(123)
  model_id = "Qwen/Qwen2.5-1.5B-Instruct"

  base_model, _ = mlx_load(model_id)
  base_model.freeze()

  lora_model, _ = mlx_load(model_id)
  cfg = TrainerConfig(model_id=model_id, lora_rank=8, lora_alpha=16.0, lora_num_layers=4)
  apply_lora_adapters(lora_model, cfg)

  # Set non-zero lora_b so active LoRA genuinely differs from the base model.
  saved_scales: list[tuple[LoRALinear, float]] = []
  for _, module in lora_model.named_modules():
    if isinstance(module, LoRALinear):
      module.lora_b = mx.random.normal(module.lora_b.shape) * 0.05
      saved_scales.append((module, float(module.scale)))
  mx.eval(lora_model.trainable_parameters())
  assert saved_scales, "Expected LoRALinear layers to be attached"

  input_ids = mx.array([[151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13]], dtype=mx.int32)
  target_ids = input_ids[:, 4:]
  prompt_len = 4

  ref_indep, _ = compute_completion_logprobs_and_entropy(base_model, input_ids, target_ids, prompt_len, need_entropy=False)
  ref_toggle = compute_reference_logprobs_zero_copy(lora_model, input_ids, target_ids, prompt_len)
  active_lp, _ = compute_completion_logprobs_and_entropy(lora_model, input_ids, target_ids, prompt_len, need_entropy=False)
  mx.eval(ref_indep, ref_toggle, active_lp)

  max_ref_diff = float(mx.max(mx.abs(ref_toggle - ref_indep)).item())
  max_lora_delta = float(mx.max(mx.abs(active_lp - ref_indep)).item())
  assert max_ref_diff < 1e-4, f"Expected toggle ref diff < 1e-4, got {max_ref_diff}"
  assert max_lora_delta > 1e-3, f"Expected active LoRA delta > 1e-3, got {max_lora_delta}"

  # Confirm original scales were cleanly restored after exiting disable_lora.
  for module, orig_scale in saved_scales:
    assert float(module.scale) == pytest.approx(orig_scale)

  # Sanity check disable_lora context manager restores even if an exception occurs.
  with pytest.raises(RuntimeError, match="boom"):
    with disable_lora(lora_model):
      assert all(float(m.scale) == 0.0 for m, _ in saved_scales)
      raise RuntimeError("boom")
  assert all(float(m.scale) == pytest.approx(s) for m, s in saved_scales)
