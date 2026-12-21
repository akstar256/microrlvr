"""Comprehensive edge-case tests for algorithms, layer clamping, LaTeX, and boundary configs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import pytest

from rlvr_engine.algorithms import (
  compute_dr_grpo_advantages,
  compute_grpo_advantages,
  dr_grpo_loss,
  grpo_loss,
  is_zero_variance_group,
)
from rlvr_engine.trainer import (
  TrainerConfig,
  _compute_objective,
  apply_lora_adapters,
  detect_model_layer_count,
  effective_lora_layer_count,
  save_lora_checkpoint,
)
from rlvr_engine.verifiers.math_verifier import normalize_latex


@pytest.mark.parametrize(
  "rewards",
  [
    [1.1] * 6,
    [0.0] * 6,
    [1.0] * 4,
    [],
  ],
)
def test_zero_variance_groups_return_exact_zero_advantages(rewards: list[float]) -> None:
  arr = mx.array(rewards, dtype=mx.float32)
  grpo_adv = compute_grpo_advantages(arr)
  dr_adv = compute_dr_grpo_advantages(arr)
  mx.eval(grpo_adv, dr_adv)

  assert grpo_adv.tolist() == [0.0] * len(rewards)
  assert dr_adv.tolist() == [0.0] * len(rewards)
  if rewards:
    assert is_zero_variance_group(rewards) is True


def test_grpo_and_dr_grpo_honor_clip_high_and_token_level_loss() -> None:
  # ratio = 1.25: clipped at default clip_eps=0.20, NOT clipped at clip_high=0.28.
  shift = math.log(1.25)
  lp_old = mx.array([[-2.0, -2.0]], dtype=mx.float32)
  lp_theta = mx.array([[-2.0 + shift, -2.0 + shift]], dtype=mx.float32)
  mask = mx.array([[1.0, 1.0]], dtype=mx.float32)
  adv = mx.array([1.0], dtype=mx.float32)

  g_def, gm_def = grpo_loss(lp_theta, lp_old, lp_old, adv, mask, clip_eps=0.20, kl_beta=0.0)
  g_hi, gm_hi = grpo_loss(lp_theta, lp_old, lp_old, adv, mask, clip_eps=0.20, clip_high=0.28, kl_beta=0.0)
  d_def, dm_def = dr_grpo_loss(lp_theta, lp_old, lp_old, adv, mask, max_length=32, clip_eps=0.20, kl_beta=0.0)
  d_hi, dm_hi = dr_grpo_loss(lp_theta, lp_old, lp_old, adv, mask, max_length=32, clip_eps=0.20, clip_high=0.28, kl_beta=0.0)
  mx.eval(g_def, gm_def, g_hi, gm_hi, d_def, dm_def, d_hi, dm_hi)

  assert float(gm_def["clip_fraction"].item()) == pytest.approx(1.0)
  assert float(gm_hi["clip_fraction"].item()) == pytest.approx(0.0)
  assert float(dm_def["clip_fraction"].item()) == pytest.approx(1.0)
  assert float(dm_hi["clip_fraction"].item()) == pytest.approx(0.0)
  assert float(g_hi.item()) != pytest.approx(float(g_def.item()))
  assert float(d_hi.item()) != pytest.approx(float(d_def.item()))

  # Token-level loss averaging diverges cleanly from per-sequence (GRPO) and 1/L_max (Dr. GRPO).
  uneven_mask = mx.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=mx.float32)
  lp_u = mx.zeros((2, 4), dtype=mx.float32)
  adv_u = mx.array([1.0, -1.0], dtype=mx.float32)

  g_seq, _ = grpo_loss(lp_u, lp_u, lp_u, adv_u, uneven_mask, kl_beta=0.0, token_level_loss=False)
  g_tok, _ = grpo_loss(lp_u, lp_u, lp_u, adv_u, uneven_mask, kl_beta=0.0, token_level_loss=True)
  d_fix, _ = dr_grpo_loss(lp_u, lp_u, lp_u, adv_u, uneven_mask, max_length=16, kl_beta=0.0, token_level_loss=False)
  d_tok, _ = dr_grpo_loss(lp_u, lp_u, lp_u, adv_u, uneven_mask, max_length=16, kl_beta=0.0, token_level_loss=True)
  mx.eval(g_seq, g_tok, d_fix, d_tok)

  assert math.isfinite(float(g_tok.item())) and math.isfinite(float(d_tok.item()))
  assert float(g_seq.item()) == pytest.approx(0.0, abs=1e-6)
  assert float(g_tok.item()) == pytest.approx(1.0 / 3.0, abs=1e-5)
  assert float(d_fix.item()) == pytest.approx(2.0 / 32.0, abs=1e-5)
  assert float(d_tok.item()) == pytest.approx(1.0 / 3.0, abs=1e-5)


class _DummyBlock(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.q_proj = nn.Linear(8, 8, bias=False)

  def __call__(self, x: mx.array) -> mx.array:
    return self.q_proj(x)


class _DummyBackbone(nn.Module):
  def __init__(self, num_layers: int) -> None:
    super().__init__()
    self.layers = [_DummyBlock() for _ in range(num_layers)]


class _DummyModel(nn.Module):
  def __init__(self, num_layers: int) -> None:
    super().__init__()
    self.model = _DummyBackbone(num_layers)

  @property
  def layers(self) -> list[_DummyBlock]:
    return self.model.layers


def test_lora_num_layers_clamps_to_model_layer_count(tmp_path: Path) -> None:
  model = _DummyModel(num_layers=4)
  assert detect_model_layer_count(model) == 4
  assert effective_lora_layer_count(model, 36) == 4
  assert effective_lora_layer_count(model, 2) == 2
  assert effective_lora_layer_count(model, 0) == 1

  cfg = TrainerConfig(lora_num_layers=36, lora_rank=4, lora_alpha=8.0)
  lora_cfg = apply_lora_adapters(model, cfg)
  assert lora_cfg["rank"] == 4

  _, cfg_path = save_lora_checkpoint(model, cfg, lora_cfg, tmp_path / "clamped_ckpt", step=0)
  saved = json.loads(cfg_path.read_text(encoding="utf-8"))
  assert saved["num_layers"] == 4


def test_math_normalize_latex_strips_escaped_dollar_signs() -> None:
  assert normalize_latex(r"\$42") == "42"
  assert normalize_latex(r"$100") == "100"
  assert normalize_latex(r"\$1,250.50") == "1250.50"
  assert "\\" not in normalize_latex(r"\$15")


@pytest.mark.parametrize("domain", ["math", "sql", "python"])
@pytest.mark.parametrize("algorithm", ["grpo", "dr_grpo", "dapo"])
@pytest.mark.parametrize(
  "group_size,max_tokens",
  [
    (2, 32),
    (32, 4096),
  ],
)
def test_boundary_recipe_configs_compute_finite_objectives(
  domain: str,
  algorithm: str,
  group_size: int,
  max_tokens: int,
) -> None:
  cfg = TrainerConfig.from_dict({
    "model_id": "Qwen/Qwen3-0.6B",
    "algorithm": algorithm,
    "domain": domain,
    "group_size": group_size,
    "max_completion_tokens": max_tokens,
    "kl_coefficient": 0.0,
    "total_steps": 1,
  })
  assert cfg.group_size == group_size
  assert cfg.max_completion_tokens == max_tokens
  assert cfg.kl_coefficient == 0.0
  assert cfg.total_steps == 1

  # Use a compact sequence slice for 4096-token configs so CPU/GPU memory stays minimal in unit tests.
  seq_len = 8
  lp = mx.full((group_size, seq_len), -1.5, dtype=mx.float32)
  mask = mx.ones((group_size, seq_len), dtype=mx.float32)
  adv = mx.array([1.0 if i % 2 == 0 else -1.0 for i in range(group_size)], dtype=mx.float32)
  loss, metrics = _compute_objective(lp, lp, lp, adv, mask, cfg)
  mx.eval(loss, metrics)
  assert math.isfinite(float(loss.item()))
  assert math.isfinite(float(metrics["mean_kl"].item()))
  assert float(metrics["mean_kl"].item()) == pytest.approx(0.0, abs=1e-6)
