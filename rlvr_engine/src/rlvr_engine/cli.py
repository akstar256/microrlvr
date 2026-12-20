"""CLI entrypoints for MicroRLVR verifiers, trainer, evaluator, and checkpoint exporter."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time
from typing import Sequence

from .datasets import default_dataset_path, load_dataset
from .verifiers import VerifierRegistry


def _load_completions(path: Path) -> dict[str, str]:
  mapping: dict[str, str] = {}
  with path.open("r", encoding="utf-8") as handle:
    for lineno, raw in enumerate(handle, start=1):
      line = raw.strip()
      if not line:
        continue
      obj = json.loads(line)
      if "id" not in obj or "completion" not in obj:
        raise ValueError(f"Completions line {lineno} must contain 'id' and 'completion'.")
      mapping[str(obj["id"])] = str(obj["completion"])
  return mapping


def _build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(prog="python -m rlvr_engine.cli", description="MicroRLVR engine CLI.")
  sub = parser.add_subparsers(dest="command", required=True)

  verify = sub.add_parser("verify", help="Verify reference solutions or supplied completions against a dataset.")
  verify.add_argument("--domain", required=True, choices=["python", "sql", "sqlite", "math"])
  verify.add_argument("--dataset", help="Path to .jsonl dataset (defaults to bundled starter pack).")
  verify.add_argument("--completions", help="Optional .jsonl mapping {id, completion} to score.")
  verify.add_argument("--split", default="all", choices=["all", "train", "eval"])
  verify.add_argument("--partial-reward", action="store_true")
  verify.add_argument("--json", action="store_true", dest="as_json")

  train = sub.add_parser("train", help="Run on-device MLX RLVR post-training and emit NDJSON telemetry.")
  train.add_argument("--config", required=True, help="Path to recipe JSON config file.")
  train.add_argument("--output-dir", help="Override checkpoint output directory.")
  train.add_argument("--dataset", help="Override dataset .jsonl path.")
  train.add_argument("--domain", choices=["python", "sql", "sqlite", "math"], help="Override domain.")
  train.add_argument("--max-steps", type=int, help="Override total training steps.")

  ev = sub.add_parser("eval", help="Evaluate held-out Pass@1 / Pass@k for base and/or post-RL adapter.")
  ev.add_argument("--model", required=True, help="Base Hugging Face model ID or local path.")
  ev.add_argument("--domain", required=True, choices=["python", "sql", "sqlite", "math"])
  ev.add_argument("--dataset", help="Optional custom .jsonl dataset path.")
  ev.add_argument("--split", default="eval", choices=["all", "train", "eval"])
  ev.add_argument("--adapter", help="Path to LoRA adapter directory.")
  ev.add_argument("--compare-base", action="store_true", help="Evaluate base model via zero-copy LoRA disable too.")
  ev.add_argument("--k", default="1,4", help="Comma-separated k values for Pass@k (e.g. 1,4).")
  ev.add_argument("--n-samples", type=int, default=4)
  ev.add_argument("--max-tokens", type=int, default=256)
  ev.add_argument("--max-problems", type=int, help="Limit number of evaluated problems.")
  ev.add_argument("--temperature", type=float, default=0.6)
  ev.add_argument("--seed", type=int, default=42)
  ev.add_argument("--json", action="store_true", dest="as_json")

  exp = sub.add_parser("export", help="Export standalone LoRA adapters or merged safetensors checkpoint for QuantLab.")
  exp.add_argument("--model", required=True, help="Base Hugging Face model ID or local path.")
  exp.add_argument("--adapter", required=True, help="Path to LoRA adapter directory.")
  exp.add_argument("--output", required=True, help="Destination directory.")
  exp.add_argument("--merge-weights", action="store_true", help="Fuse LoRA weights into base Hugging Face safetensors.")
  exp.add_argument("--json", action="store_true", dest="as_json")
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  parser = _build_parser()
  args = parser.parse_args(argv)

  if args.command == "verify":
    domain = VerifierRegistry.normalize_domain(args.domain)
    dataset_path = Path(args.dataset) if args.dataset else default_dataset_path(domain)
    records = load_dataset(dataset_path, domain=domain, split=args.split)

    if args.completions:
      comp_map = _load_completions(Path(args.completions))
      completions = [comp_map.get(r["id"], "") for r in records]
    else:
      completions = [r["reference_solution"] for r in records]

    registry = VerifierRegistry()
    start = time.perf_counter()
    results = registry.verify_batch(
      domain,
      completions,
      records,
      partial_reward=args.partial_reward,
    )
    total_ms = (time.perf_counter() - start) * 1000.0

    passed = sum(1 for r in results if r.passed)
    failures = Counter(r.failure_reason for r in results if not r.passed and r.failure_reason)
    summary = {
      "domain": domain,
      "dataset": str(dataset_path),
      "split": args.split,
      "total": len(records),
      "passed": passed,
      "failed": len(records) - passed,
      "pass_rate": passed / len(records) if records else 0.0,
      "total_ms": round(total_ms, 2),
      "mean_ms": round(total_ms / len(records), 2) if records else 0.0,
      "failures": dict(failures),
    }

    if args.as_json:
      print(json.dumps(summary, indent=2))
    else:
      print(
        f"[{domain}] {passed}/{len(records)} passed "
        f"({summary['pass_rate'] * 100:.1f}%) in {summary['total_ms']:.1f} ms "
        f"(mean {summary['mean_ms']:.1f} ms/item)"
      )
      if failures:
        print("Failures:", dict(failures))
    return 0 if passed == len(records) else 1

  if args.command == "train":
    try:
      os.setsid()
    except OSError:
      pass

    from .trainer import RLVRTrainer, TrainerConfig

    raw_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.output_dir:
      raw_cfg["output_dir"] = args.output_dir
    if args.dataset:
      raw_cfg["dataset_path"] = args.dataset
    if args.domain:
      raw_cfg["domain"] = args.domain
    if args.max_steps is not None:
      raw_cfg["total_steps"] = args.max_steps

    cfg = TrainerConfig.from_dict(raw_cfg)
    trainer = RLVRTrainer(cfg)
    trainer.run()
    return 0

  if args.command == "eval":
    from .evaluator import evaluate_model_split

    k_values = [int(x.strip()) for x in args.k.split(",") if x.strip()]
    report = evaluate_model_split(
      model_id=args.model,
      domain=args.domain,
      split=args.split,
      dataset_path=args.dataset,
      adapter_path=args.adapter,
      compare_base=args.compare_base,
      k_values=k_values,
      n_samples=args.n_samples,
      max_tokens=args.max_tokens,
      temperature=args.temperature,
      max_problems=args.max_problems,
      seed=args.seed,
    )
    if args.as_json:
      print(json.dumps(report, indent=2))
    else:
      post = report["post_rl"]
      print(f"[eval:{report['domain']}] post_rl pass@k={post['pass_at_k']} mean_len={post['mean_completion_length']} tps={post['tokens_per_sec']}")
      if report["base"] is not None:
        print(f"[eval:{report['domain']}] base    pass@k={report['base']['pass_at_k']} flips={len(report['flips'])}")
    return 0

  if args.command == "export":
    from .exporter import export_checkpoint

    manifest = export_checkpoint(
      model_id=args.model,
      adapter_path=args.adapter,
      output_dir=args.output,
      merge_weights=args.merge_weights,
    )
    if args.as_json:
      print(json.dumps(manifest, indent=2))
    else:
      print(f"Exported checkpoint ({'merged' if manifest['merged'] else 'adapter'}) to {args.output}")
    return 0

  return 2


if __name__ == "__main__":
  raise SystemExit(main())
