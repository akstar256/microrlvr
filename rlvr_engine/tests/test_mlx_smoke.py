"""End-to-end 5-step MLX smoke test on cached Qwen/Qwen2.5-1.5B-Instruct."""

from __future__ import annotations

import json
import math
from pathlib import Path

from rlvr_engine.datasets import default_dataset_path
from rlvr_engine.trainer import RLVRTrainer, TrainerConfig


def test_five_step_mlx_smoke_run_on_qwen_1_5b(tmp_path: Path) -> None:
  events: list[dict] = []
  out_dir = tmp_path / "qwen_math_smoke"
  cfg = TrainerConfig(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    algorithm="dr_grpo",
    domain="math",
    dataset_path=str(default_dataset_path("math")),
    output_dir=str(out_dir),
    group_size=4,
    max_completion_tokens=128,
    learning_rate=5e-6,
    kl_coefficient=0.04,
    lora_rank=8,
    lora_alpha=16.0,
    lora_num_layers=4,
    gradient_checkpointing=True,
    total_steps=5,
    seed=42,
  )

  trainer = RLVRTrainer(cfg, emit=events.append)
  summary = trainer.run()

  event_types = [e["event"] for e in events]
  assert event_types[0] == "status"
  assert "started" in event_types
  assert event_types.index("started") < event_types.index("step")
  step_events = [e for e in events if e["event"] == "step"]
  assert len(step_events) == 5
  assert "checkpoint_saved" in event_types
  assert event_types[-1] == "completed"

  for idx, ev in enumerate(step_events):
    assert ev["step"] == idx
    assert math.isfinite(ev["loss"])
    assert math.isfinite(ev["kl_divergence"])
    assert ev["kl_divergence"] >= -1e-6
    assert math.isfinite(ev["mean_entropy"])
    assert ev["mean_entropy"] >= 0.0
    assert 0.0 <= ev["clip_fraction"] <= 1.0
    assert ev["peak_memory_gib"] < 12.0, f"Peak memory exceeded 12 GiB: {ev['peak_memory_gib']:.3f} GiB"

    group = ev["rollout_group"]
    assert len(group["samples"]) == 4
    for sample in group["samples"]:
      assert sample["token_count"] == len(sample["token_ids"])
      assert sample["token_count"] == len(sample["token_logprobs"])
      assert sample["token_count"] == len(sample["token_entropies"])
      assert sample["token_count"] == len(sample["token_advantages"])

    # Confirm strict JSON round-trip validity.
    encoded = json.dumps(ev)
    assert json.loads(encoded)["step"] == idx

  adapter_file = out_dir / "adapters.safetensors"
  config_file = out_dir / "adapter_config.json"
  assert adapter_file.exists() and adapter_file.stat().st_size > 0
  assert config_file.exists()
  saved_cfg = json.loads(config_file.read_text(encoding="utf-8"))
  assert saved_cfg["algorithm"] == "dr_grpo"
  assert saved_cfg["model"] == "Qwen/Qwen2.5-1.5B-Instruct"

  print(
    f"\n[MLX 5-step smoke] peak_memory_gib={summary['peak_memory_gib']:.3f} GiB, "
    f"losses={[e['loss'] for e in step_events]}, "
    f"mean_tps={sum(e['tokens_per_sec'] for e in step_events)/5:.1f}"
  )
