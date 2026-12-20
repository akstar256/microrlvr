"""Tests for trainer live status NDJSON events and instant mid-rollout SIGINT stop."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from rlvr_engine.datasets import default_dataset_path
from rlvr_engine.trainer import RLVRTrainer, TrainerConfig


def test_trainer_emits_all_status_events_on_qwen3_0_6b(tmp_path: Path) -> None:
  events: list[dict] = []
  cfg = TrainerConfig(
    model_id="Qwen/Qwen3-0.6B",
    algorithm="dr_grpo",
    domain="math",
    dataset_path=str(default_dataset_path("math")),
    output_dir=str(tmp_path / "status_ckpt"),
    group_size=2,
    max_completion_tokens=24,
    lora_rank=8,
    lora_alpha=16.0,
    lora_num_layers=2,
    total_steps=1,
    seed=42,
  )
  RLVRTrainer(cfg, emit=events.append).run()

  status_phases = [e["phase"] for e in events if e.get("event") == "status"]
  assert "loading_model" in status_phases
  assert "preparing" in status_phases
  assert "sampling" in status_phases
  assert "verifying" in status_phases
  assert "updating" in status_phases
  assert (tmp_path / "status_ckpt" / "adapters.safetensors").exists()
  assert (tmp_path / "status_ckpt" / "adapter_config.json").exists()


def test_sigint_mid_rollout_stops_under_2s_and_saves_checkpoint(tmp_path: Path) -> None:
  out_dir = tmp_path / "sigint_ckpt"
  cfg_path = tmp_path / "recipe.json"
  cfg_path.write_text(
    json.dumps({
      "model_id": "Qwen/Qwen3-0.6B",
      "algorithm": "dr_grpo",
      "domain": "math",
      "output_dir": str(out_dir),
      "group_size": 4,
      "max_completion_tokens": 256,
      "lora_rank": 8,
      "lora_alpha": 16.0,
      "lora_num_layers": 2,
      "total_steps": 5,
      "seed": 42,
    }),
    encoding="utf-8",
  )

  env = dict(os.environ)
  src_path = str(Path(__file__).resolve().parents[1] / "src")
  env["PYTHONPATH"] = f"{src_path}:{env.get('PYTHONPATH', '')}" if env.get("PYTHONPATH") else src_path
  env["PYTHONUNBUFFERED"] = "1"

  proc = subprocess.Popen(
    [sys.executable, "-u", "-m", "rlvr_engine.cli", "train", "--config", str(cfg_path)],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    env=env,
  )

  assert proc.stdout is not None
  saw_sampling = False
  lines: list[dict] = []
  deadline = time.monotonic() + 30.0
  while time.monotonic() < deadline:
    raw = proc.stdout.readline()
    if not raw:
      break
    try:
      ev = json.loads(raw)
    except json.JSONDecodeError:
      continue
    lines.append(ev)
    if ev.get("event") == "status" and ev.get("phase") == "sampling":
      saw_sampling = True
      break

  assert saw_sampling, f"Never entered sampling phase; saw: {lines}"
  # Let cold Metal kernel compilation / prompt prefill finish so SIGINT lands mid-decode.
  time.sleep(2.5)
  stop_start = time.perf_counter()
  proc.send_signal(signal.SIGINT)
  rest_out, rest_err = proc.communicate(timeout=5.0)
  stop_elapsed = time.perf_counter() - stop_start

  assert stop_elapsed < 2.0, f"SIGINT stop took {stop_elapsed:.2f}s (>= 2.0s)"
  assert proc.returncode == 0, f"Expected exit 0, got {proc.returncode}; stderr={rest_err}"

  for raw in rest_out.splitlines():
    raw = raw.strip()
    if raw:
      try:
        lines.append(json.loads(raw))
      except json.JSONDecodeError:
        pass

  event_types = [e.get("event") for e in lines]
  assert "checkpoint_saved" in event_types
  assert "stopped" in event_types
  assert (out_dir / "adapters.safetensors").exists()
  assert (out_dir / "adapter_config.json").exists()
