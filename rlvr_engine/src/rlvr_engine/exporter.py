"""Checkpoint merger and QuantLab handoff exporter (Hugging Face safetensors / MLX)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any

from mlx.utils import tree_unflatten
from mlx_lm import load as mlx_load
from mlx_lm.tuner.utils import load_adapters
from mlx_lm.utils import save as mlx_save


def _utc_now_iso() -> str:
  return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fuse_lora_layers(model: Any) -> int:
  """Fuse all LoRA layers in-place using `.fuse(dequantize=True)` and return fused layer count."""
  fused_entries: list[tuple[str, Any]] = []
  for name, module in model.named_modules():
    if name and hasattr(module, "fuse"):
      fused_entries.append((name, module.fuse(dequantize=True)))
  if fused_entries:
    model.update_modules(tree_unflatten(fused_entries))
  return len(fused_entries)


def export_checkpoint(
  *,
  model_id: str,
  adapter_path: str | Path,
  output_dir: str | Path,
  merge_weights: bool = True,
) -> dict[str, Any]:
  """Export standalone LoRA adapters or merged Hugging Face safetensors + tokenizer/config for QuantLab."""
  adapter_dir = Path(adapter_path)
  weights_file = adapter_dir / "adapters.safetensors"
  cfg_file = adapter_dir / "adapter_config.json"
  if not weights_file.exists() or not cfg_file.exists():
    raise FileNotFoundError(
      f"Expected adapters.safetensors and adapter_config.json inside {adapter_dir}."
    )

  dst = Path(output_dir)
  dst.mkdir(parents=True, exist_ok=True)

  if not merge_weights:
    shutil.copy2(weights_file, dst / "adapters.safetensors")
    shutil.copy2(cfg_file, dst / "adapter_config.json")
    manifest = {
      "source_model": model_id,
      "adapter_path": str(adapter_dir),
      "merged": False,
      "format": "mlx-lora-adapter",
      "exported_at": _utc_now_iso(),
    }
    (dst / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest

  model, tokenizer, config = mlx_load(model_id, return_config=True)
  load_adapters(model, str(adapter_dir))
  fused_count = fuse_lora_layers(model)

  mlx_save(dst, model_id, model, tokenizer, config, donate_model=True)

  manifest = {
    "source_model": model_id,
    "adapter_path": str(adapter_dir),
    "output_dir": str(dst),
    "merged": True,
    "fused_lora_layers": fused_count,
    "format": "huggingface-safetensors-mlx",
    "ready_for": ["QuantLab", "mlx_lm"],
    "exported_at": _utc_now_iso(),
  }
  (dst / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
  return manifest
