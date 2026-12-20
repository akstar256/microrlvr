"""Tests for Phase 5 unbiased Pass@k evaluator and QuantLab checkpoint exporter."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load as mlx_load
from mlx_lm.tuner.lora import LoRALinear
import pytest

from rlvr_engine.evaluator import evaluate_model_split, pass_at_k
from rlvr_engine.exporter import export_checkpoint
from rlvr_engine.trainer import TrainerConfig, apply_lora_adapters, save_lora_checkpoint


def test_pass_at_k_unbiased_estimator_values() -> None:
  assert pass_at_k(n=4, c=0, k=1) == pytest.approx(0.0)
  assert pass_at_k(n=4, c=0, k=4) == pytest.approx(0.0)
  assert pass_at_k(n=4, c=1, k=1) == pytest.approx(0.25)
  assert pass_at_k(n=4, c=1, k=4) == pytest.approx(1.0)
  assert pass_at_k(n=4, c=2, k=1) == pytest.approx(0.5)
  assert pass_at_k(n=4, c=2, k=2) == pytest.approx(1.0 - (1.0 / 6.0))
  assert pass_at_k(n=4, c=3, k=1) == pytest.approx(0.75)
  assert pass_at_k(n=4, c=4, k=1) == pytest.approx(1.0)
  assert pass_at_k(n=4, c=4, k=4) == pytest.approx(1.0)

  with pytest.raises(ValueError):
    pass_at_k(n=2, c=1, k=4)


def test_evaluator_and_exporter_smoke_on_qwen_1_5b(tmp_path: Path) -> None:
  model_id = "Qwen/Qwen2.5-1.5B-Instruct"
  adapter_dir = tmp_path / "adapter"
  merged_dir = tmp_path / "merged_quantlab"

  # Create a tiny valid non-zero LoRA adapter checkpoint without waiting for a full run.
  model, _ = mlx_load(model_id)
  cfg = TrainerConfig(model_id=model_id, algorithm="dr_grpo", domain="math", lora_rank=8, lora_alpha=16.0, lora_num_layers=2)
  lora_cfg = apply_lora_adapters(model, cfg)
  mx.random.seed(7)
  for _, module in model.named_modules():
    if isinstance(module, LoRALinear):
      module.lora_b = mx.random.normal(module.lora_b.shape) * 0.001
  mx.eval(model.trainable_parameters())
  save_lora_checkpoint(model, cfg, lora_cfg, adapter_dir, step=1)
  del model
  mx.clear_cache()

  # Run held-out eval comparing base vs adapter on 2 Math eval problems.
  report = evaluate_model_split(
    model_id=model_id,
    domain="math",
    split="eval",
    adapter_path=adapter_dir,
    compare_base=True,
    k_values=(1, 4),
    n_samples=4,
    max_tokens=96,
    max_problems=2,
    seed=42,
  )
  assert report["base"] is not None
  assert report["post_rl"]["total_problems"] == 2
  assert "1" in report["post_rl"]["pass_at_k"]
  assert "4" in report["post_rl"]["pass_at_k"]
  assert 0.0 <= report["post_rl"]["pass_at_k"]["1"] <= 1.0
  assert 0.0 <= report["post_rl"]["pass_at_k"]["4"] <= 1.0
  assert report["post_rl"]["tokens_per_sec"] > 0

  # Export merged Hugging Face safetensors checkpoint for QuantLab and reload cleanly.
  manifest = export_checkpoint(
    model_id=model_id,
    adapter_path=adapter_dir,
    output_dir=merged_dir,
    merge_weights=True,
  )
  assert manifest["merged"] is True
  assert manifest["fused_lora_layers"] > 0
  assert (merged_dir / "config.json").exists()
  assert any(merged_dir.glob("*.safetensors"))
  assert (merged_dir / "tokenizer_config.json").exists()
  assert json.loads((merged_dir / "export_manifest.json").read_text())["format"] == "huggingface-safetensors-mlx"

  reloaded_model, reloaded_tok = mlx_load(str(merged_dir))
  ids = mx.array([reloaded_tok.encode("2 + 2 =")], dtype=mx.int32)
  logits = reloaded_model(ids)
  mx.eval(logits)
  assert bool(mx.all(mx.isfinite(logits)).item())
