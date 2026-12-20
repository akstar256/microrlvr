"""CLI entrypoints for MicroRLVR deterministic verifiers and MLX RLVR training."""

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
    # Create an isolated process group so parent stop() signals reap all children cleanly.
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

  return 2


if __name__ == "__main__":
  raise SystemExit(main())
