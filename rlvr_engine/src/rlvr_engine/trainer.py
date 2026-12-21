"""Memory-efficient on-device MLX RLVR trainer (GRPO / Dr. GRPO / DAPO)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time
from typing import Any, Callable, Iterator

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load as mlx_load
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear, LoRASwitchLinear
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers

from .algorithms import (
  DAPOConfig,
  compute_dr_grpo_advantages,
  compute_grpo_advantages,
  compute_policy_entropy,
  dapo_loss,
  dr_grpo_loss,
  grpo_loss,
  is_zero_variance_group,
)
from .datasets import default_dataset_path, load_dataset
from .verifiers import VerificationResult, VerifierRegistry

_CHECKPOINTED_LAYER_TYPES: set[type] = set()


def _utc_now_iso() -> str:
  return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _round_list(values: list[float], digits: int = 4) -> list[float]:
  return [round(float(v), digits) if math.isfinite(float(v)) else 0.0 for v in values]


def _normalize_algorithm(value: str) -> str:
  key = str(value).strip().lower()
  if key in ("grpo", "vanilla_grpo", "vanilla"):
    return "grpo"
  if key in ("dr_grpo", "drgrpo", "dr. grpo", "dr-grpo"):
    return "dr_grpo"
  if key == "dapo":
    return "dapo"
  raise ValueError(f"Unsupported algorithm variant: {value!r}")


@dataclass(slots=True)
class TrainerConfig:
  model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
  algorithm: str = "dr_grpo"
  domain: str = "math"
  dataset_path: str | None = None
  output_dir: str = "checkpoints/run"
  group_size: int = 4
  max_completion_tokens: int = 128
  learning_rate: float = 5e-6
  kl_coefficient: float = 0.04
  clip_low: float = 0.20
  clip_high: float = 0.20
  dynamic_sampling: bool = False
  token_level_loss: bool = False
  format_reward_weight: float = 0.1
  verifier_timeout_s: float = 2.0
  lora_rank: int = 16
  lora_alpha: float = 32.0
  lora_num_layers: int = 8
  lora_dropout: float = 0.0
  temperature: float = 0.7
  top_p: float = 0.95
  max_grad_norm: float = 1.0
  gradient_checkpointing: bool = True
  max_resample_attempts: int = 4
  seed: int = 42
  total_steps: int = 20
  save_every_steps: int = 0
  partial_reward: bool = False
  include_tokens_in_telemetry: bool = True

  @classmethod
  def from_dict(cls, raw: dict[str, Any]) -> "TrainerConfig":
    """Accept both Swift camelCase RLVRRecipe JSON and Python snake_case dicts."""
    def pick(*keys: str, default: Any = None) -> Any:
      for k in keys:
        if k in raw and raw[k] is not None:
          return raw[k]
      return default

    algo = _normalize_algorithm(pick("algorithm", default="dr_grpo"))
    verifier_order = pick("verifierOrder", "verifier_order")
    default_domain = verifier_order[0] if isinstance(verifier_order, list) and verifier_order else "math"
    domain = VerifierRegistry.normalize_domain(str(pick("domain", default=default_domain)))

    defaults = cls()
    clip_high_default = 0.28 if algo == "dapo" else 0.20
    dyn_default = algo == "dapo"
    tok_loss_default = algo == "dapo"

    return cls(
      model_id=str(pick("modelID", "model_id", default=defaults.model_id)),
      algorithm=algo,
      domain=domain,
      dataset_path=pick("datasetPath", "dataset_path"),
      output_dir=str(pick("outputDir", "output_dir", default=defaults.output_dir)),
      group_size=int(pick("groupSize", "group_size", default=defaults.group_size)),
      max_completion_tokens=int(pick("maxCompletionTokens", "max_completion_tokens", default=defaults.max_completion_tokens)),
      learning_rate=float(pick("learningRate", "learning_rate", default=defaults.learning_rate)),
      kl_coefficient=float(pick("klCoefficient", "kl_coefficient", default=defaults.kl_coefficient)),
      clip_low=float(pick("clipLow", "clip_low", default=defaults.clip_low)),
      clip_high=float(pick("clipHigh", "clip_high", default=clip_high_default)),
      dynamic_sampling=bool(pick("dynamicSampling", "dynamic_sampling", default=dyn_default)),
      token_level_loss=bool(pick("tokenLevelLoss", "token_level_loss", default=tok_loss_default)),
      format_reward_weight=float(pick("formatRewardWeight", "format_reward_weight", default=defaults.format_reward_weight)),
      verifier_timeout_s=float(pick("verifierTimeoutSeconds", "verifier_timeout_s", default=defaults.verifier_timeout_s)),
      lora_rank=int(pick("loraRank", "lora_rank", default=defaults.lora_rank)),
      lora_alpha=float(pick("loraAlpha", "lora_alpha", default=defaults.lora_alpha)),
      lora_num_layers=int(pick("loraNumLayers", "lora_num_layers", default=defaults.lora_num_layers)),
      lora_dropout=float(pick("loraDropout", "lora_dropout", default=defaults.lora_dropout)),
      temperature=float(pick("temperature", default=defaults.temperature)),
      top_p=float(pick("topP", "top_p", default=defaults.top_p)),
      max_grad_norm=float(pick("maxGradNorm", "max_grad_norm", default=defaults.max_grad_norm)),
      gradient_checkpointing=bool(pick("gradientCheckpointing", "gradient_checkpointing", default=defaults.gradient_checkpointing)),
      max_resample_attempts=int(pick("maxResampleAttempts", "max_resample_attempts", default=defaults.max_resample_attempts)),
      seed=int(pick("seed", default=defaults.seed)),
      total_steps=int(pick("totalSteps", "total_steps", default=defaults.total_steps)),
      save_every_steps=int(pick("saveEverySteps", "save_every_steps", default=defaults.save_every_steps)),
      partial_reward=bool(pick("partialReward", "partial_reward", default=defaults.partial_reward)),
      include_tokens_in_telemetry=bool(pick("includeTokensInTelemetry", "include_tokens_in_telemetry", default=True)),
    )


@contextmanager
def disable_lora(model: nn.Module) -> Iterator[None]:
  """Temporarily zero LoRA adapter scaling for exact zero-copy reference policy passes."""
  saved: list[tuple[Any, Any]] = []
  for _, module in model.named_modules():
    if isinstance(module, (LoRALinear, LoRAEmbedding, LoRASwitchLinear)):
      saved.append((module, module.scale))
      module.scale = 0.0
  try:
    yield
  finally:
    for module, orig_scale in saved:
      module.scale = orig_scale


def detect_model_layer_count(model: nn.Module) -> int:
  """Safely inspect transformer block count across MLX model wrappers."""
  direct_layers = getattr(model, "layers", None)
  if direct_layers is not None:
    return len(direct_layers)
  inner = getattr(model, "model", None)
  inner_layers = getattr(inner, "layers", None) if inner is not None else None
  if inner_layers is not None:
    return len(inner_layers)
  return 0


def effective_lora_layer_count(model: nn.Module, requested_layers: int) -> int:
  """Clamp requested LoRA layer count to the loaded model's actual layer count."""
  num_layers = detect_model_layer_count(model)
  if num_layers > 0:
    return max(1, min(requested_layers, num_layers))
  return max(1, requested_layers)


def apply_lora_adapters(model: nn.Module, config: TrainerConfig) -> dict[str, Any]:
  """Freeze base weights and inject trainable LoRA layers into the top transformer blocks."""
  model.freeze()
  lora_scale = config.lora_alpha / max(1, config.lora_rank)
  lora_cfg = {
    "rank": config.lora_rank,
    "dropout": config.lora_dropout,
    "scale": lora_scale,
  }
  effective_layers = effective_lora_layer_count(model, config.lora_num_layers)
  linear_to_lora_layers(model, effective_layers, lora_cfg, use_dora=False)
  return lora_cfg


def enable_gradient_checkpointing(model: nn.Module) -> bool:
  """Enable MLX gradient checkpointing on transformer block layers once per layer class."""
  backbone = getattr(model, "model", None)
  layers = getattr(backbone, "layers", None) if backbone is not None else None
  if not layers:
    return False
  layer_cls = type(layers[0])
  if layer_cls in _CHECKPOINTED_LAYER_TYPES:
    return True
  grad_checkpoint(layers[0])
  _CHECKPOINTED_LAYER_TYPES.add(layer_cls)
  return True


def build_padded_batch(
  prompt_ids: list[int],
  completion_ids_list: list[list[int]],
  pad_token_id: int,
) -> tuple[mx.array, mx.array, mx.array]:
  """Build padded input_ids [G, S], target_ids [G, T], and completion_mask [G, T]."""
  max_comp = max((len(c) for c in completion_ids_list), default=1)
  max_comp = max(1, max_comp)
  rows: list[list[int]] = []
  masks: list[list[float]] = []
  targets: list[list[int]] = []
  for comp in completion_ids_list:
    pad_len = max_comp - len(comp)
    rows.append(prompt_ids + comp + [pad_token_id] * pad_len)
    targets.append(comp + [pad_token_id] * pad_len)
    masks.append([1.0] * len(comp) + [0.0] * pad_len)
  return (
    mx.array(rows, dtype=mx.int32),
    mx.array(targets, dtype=mx.int32),
    mx.array(masks, dtype=mx.float32),
  )


def compute_completion_logprobs_and_entropy(
  model: nn.Module,
  input_ids: mx.array,
  target_ids: mx.array,
  prompt_len: int,
  *,
  need_entropy: bool = True,
) -> tuple[mx.array, mx.array | None]:
  """Run one forward pass and return selected token logprobs [G, T] and optional entropy [G, T]."""
  logits = model(input_ids)
  comp_len = target_ids.shape[1]
  start = max(0, prompt_len - 1)
  comp_logits = logits[:, start : start + comp_len, :].astype(mx.float32)
  lse = mx.logsumexp(comp_logits, axis=-1, keepdims=True)
  log_probs = comp_logits - lse
  selected = mx.take_along_axis(log_probs, target_ids[..., None], axis=-1).squeeze(-1)
  entropy = compute_policy_entropy(log_probs) if need_entropy else None
  return selected, entropy


def compute_reference_logprobs_zero_copy(
  model: nn.Module,
  input_ids: mx.array,
  target_ids: mx.array,
  prompt_len: int,
) -> mx.array:
  """Evaluate base reference logprobs by temporarily zeroing LoRA scale and stop-gradient."""
  with disable_lora(model):
    ref_logp, _ = compute_completion_logprobs_and_entropy(
      model,
      input_ids,
      target_ids,
      prompt_len,
      need_entropy=False,
    )
    ref_logp = mx.stop_gradient(ref_logp)
    mx.eval(ref_logp)
  return ref_logp


def save_lora_checkpoint(
  model: nn.Module,
  config: TrainerConfig,
  lora_cfg: dict[str, Any],
  output_dir: str | Path,
  step: int,
) -> tuple[Path, Path]:
  """Save trainable LoRA tensors to adapters.safetensors and adapter_config.json."""
  dest = Path(output_dir)
  dest.mkdir(parents=True, exist_ok=True)

  adapter_path = dest / "adapters.safetensors"
  config_path = dest / "adapter_config.json"

  weights = dict(tree_flatten(model.trainable_parameters()))
  mx.save_safetensors(str(adapter_path), weights)

  effective_layers = effective_lora_layer_count(model, config.lora_num_layers)
  metadata = {
    "model": config.model_id,
    "algorithm": config.algorithm,
    "domain": config.domain,
    "step": step,
    "saved_at": _utc_now_iso(),
    "num_layers": effective_layers,
    "fine_tune_type": "lora",
    "lora_parameters": lora_cfg,
  }
  config_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  return adapter_path, config_path


def _emit_ndjson(payload: dict[str, Any], stream: Any = None) -> None:
  out = stream if stream is not None else sys.stdout
  out.write(json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n")
  out.flush()


def _format_prompt(tokenizer: Any, problem: dict[str, Any]) -> str:
  domain = problem.get("domain", "math")
  system_by_domain = {
    "math": "Solve the math problem step by step and place only the final answer inside \\boxed{}.",
    "python": "Write clean Python code inside a single ```python code block.",
    "sql": "Write a single read-only SQLite query inside a ```sql code block.",
  }
  system_msg = system_by_domain.get(domain, "Respond concisely and accurately.")
  user_msg = problem["prompt"]
  if problem.get("schema_sql"):
    user_msg = f"{user_msg}\n\nSchema:\n{problem['schema_sql']}"

  if hasattr(tokenizer, "apply_chat_template"):
    messages = [
      {"role": "system", "content": system_msg},
      {"role": "user", "content": user_msg},
    ]
    try:
      return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
      pass
  return f"{system_msg}\n\n{user_msg}\n"


def _sample_rollouts(
  model: nn.Module,
  tokenizer: Any,
  prompt_ids: list[int],
  group_size: int,
  max_tokens: int,
  temperature: float,
  top_p: float,
  *,
  should_stop: Callable[[], bool] | None = None,
  on_rollout_start: Callable[[int], None] | None = None,
) -> tuple[list[list[int]], list[str], int]:
  prompt_arr = mx.array(prompt_ids, dtype=mx.int32)
  sampler = make_sampler(temp=temperature, top_p=top_p)
  eos_ids = set(getattr(tokenizer, "eos_token_ids", set()) or set())
  eos_single = getattr(tokenizer, "eos_token_id", None)
  if eos_single is not None:
    eos_ids.add(int(eos_single))

  comp_ids_list: list[list[int]] = []
  comp_texts: list[str] = []
  total_generated = 0

  for i in range(group_size):
    if should_stop is not None and should_stop():
      break
    if on_rollout_start is not None:
      on_rollout_start(i + 1)
    tokens: list[int] = []
    for tok, _logprobs in generate_step(prompt_arr, model, max_tokens=max_tokens, sampler=sampler):
      if should_stop is not None and should_stop():
        break
      tok_id = int(tok.item()) if hasattr(tok, "item") else int(tok)
      if tok_id in eos_ids:
        if not tokens:
          tokens.append(tok_id)
        break
      tokens.append(tok_id)
    if should_stop is not None and should_stop():
      break
    if not tokens:
      fallback = int(eos_single) if eos_single is not None else 0
      tokens = [fallback]
    comp_ids_list.append(tokens)
    comp_texts.append(tokenizer.decode(tokens))
    total_generated += len(tokens)

  mx.clear_cache()
  return comp_ids_list, comp_texts, total_generated


def _compute_advantages(rewards: mx.array, config: TrainerConfig) -> mx.array:
  if config.algorithm == "grpo":
    return compute_grpo_advantages(rewards)
  if config.algorithm == "dr_grpo":
    return compute_dr_grpo_advantages(rewards)
  # DAPO drops std(r) by default to match bias-free Dr. GRPO scaling.
  return compute_dr_grpo_advantages(rewards)


def _compute_objective(
  logp_theta: mx.array,
  logp_old: mx.array,
  logp_ref: mx.array,
  advantages: mx.array,
  mask: mx.array,
  config: TrainerConfig,
) -> tuple[mx.array, dict[str, mx.array]]:
  if config.algorithm == "grpo":
    return grpo_loss(
      logp_theta,
      logp_old,
      logp_ref,
      advantages,
      mask,
      clip_eps=config.clip_low,
      clip_high=config.clip_high,
      token_level_loss=config.token_level_loss,
      kl_beta=config.kl_coefficient,
    )
  if config.algorithm == "dr_grpo":
    return dr_grpo_loss(
      logp_theta,
      logp_old,
      logp_ref,
      advantages,
      mask,
      max_length=config.max_completion_tokens,
      clip_eps=config.clip_low,
      clip_high=config.clip_high,
      token_level_loss=config.token_level_loss,
      kl_beta=config.kl_coefficient,
    )
  dapo_cfg = DAPOConfig(
    clip_low=config.clip_low,
    clip_high=config.clip_high,
    dynamic_sampling=config.dynamic_sampling,
    token_level_loss=config.token_level_loss,
    kl_beta=config.kl_coefficient,
    max_length=config.max_completion_tokens,
  )
  return dapo_loss(logp_theta, logp_old, logp_ref, advantages, mask, config=dapo_cfg)


def _check_finite_tree(tree: Any) -> bool:
  for _, arr in tree_flatten(tree):
    if not bool(mx.all(mx.isfinite(arr)).item()):
      return False
  return True


class RLVRTrainer:
  """Single-base-model MLX RLVR trainer with NDJSON telemetry and graceful signal checkpointing."""

  def __init__(
    self,
    config: TrainerConfig,
    *,
    emit: Callable[[dict[str, Any]], None] | None = None,
  ) -> None:
    self.config = config
    self._emit = emit if emit is not None else _emit_ndjson
    self._stop_requested = False
    self._prev_sigint: Any = None
    self._prev_sigterm: Any = None

  def _handle_stop_signal(self, signum: int, frame: Any) -> None:
    self._stop_requested = True

  def _install_signal_handlers(self) -> None:
    try:
      self._prev_sigint = signal.signal(signal.SIGINT, self._handle_stop_signal)
      self._prev_sigterm = signal.signal(signal.SIGTERM, self._handle_stop_signal)
    except ValueError:
      # Running off main thread (e.g. embedded test runner).
      pass

  def _restore_signal_handlers(self) -> None:
    try:
      if self._prev_sigint is not None:
        signal.signal(signal.SIGINT, self._prev_sigint)
      if self._prev_sigterm is not None:
        signal.signal(signal.SIGTERM, self._prev_sigterm)
    except ValueError:
      pass

  def run(self) -> dict[str, Any]:
    cfg = self.config
    mx.random.seed(cfg.seed)
    rng = random.Random(cfg.seed)
    mx.reset_peak_memory()

    dataset_path = Path(cfg.dataset_path) if cfg.dataset_path else default_dataset_path(cfg.domain)
    train_problems = load_dataset(dataset_path, domain=cfg.domain, split="train")
    rng.shuffle(train_problems)

    self._install_signal_handlers()
    run_id = f"run-{int(time.time())}"
    last_step = -1
    adapter_path: Path | None = None
    steps_summary: list[dict[str, Any]] = []

    try:
      self._emit({
        "event": "status",
        "phase": "loading_model",
        "message": f"Loading {cfg.model_id} into Unified Memory…",
      })
      model, tokenizer = mlx_load(cfg.model_id)
      lora_cfg = apply_lora_adapters(model, cfg)
      if cfg.gradient_checkpointing:
        enable_gradient_checkpointing(model)

      self._emit({
        "event": "status",
        "phase": "preparing",
        "message": "Model loaded · Preparing Step 0…",
      })

      optimizer = opt.AdamW(learning_rate=cfg.learning_rate)
      registry = VerifierRegistry()
      pad_token_id = getattr(tokenizer, "pad_token_id", None)
      if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", None) or 0
      pad_token_id = int(pad_token_id)

      self._emit({
        "event": "started",
        "run_id": run_id,
        "timestamp": _utc_now_iso(),
        "model_id": cfg.model_id,
        "algorithm": cfg.algorithm,
        "domain": cfg.domain,
        "dataset": str(dataset_path),
        "total_steps": cfg.total_steps,
        "group_size": cfg.group_size,
        "max_completion_tokens": cfg.max_completion_tokens,
      })

      problem_cursor = 0
      for step in range(cfg.total_steps):
        if self._stop_requested:
          break

        step_start = time.perf_counter()
        zero_adv_skips = 0
        chosen_problem = train_problems[problem_cursor % len(train_problems)]
        chosen_prompt_ids: list[int] = []
        chosen_comp_ids: list[list[int]] = []
        chosen_comp_texts: list[str] = []
        chosen_results: list[VerificationResult] = []
        chosen_rewards: list[float] = []
        tokens_generated_total = 0

        max_attempts = cfg.max_resample_attempts if cfg.dynamic_sampling else 1
        for attempt in range(max_attempts):
          if self._stop_requested:
            break
          problem = train_problems[problem_cursor % len(train_problems)]
          problem_cursor += 1

          formatted_prompt = _format_prompt(tokenizer, problem)
          prompt_ids = list(tokenizer.encode(formatted_prompt))
          comp_ids_list, comp_texts, gen_toks = _sample_rollouts(
            model,
            tokenizer,
            prompt_ids,
            cfg.group_size,
            cfg.max_completion_tokens,
            cfg.temperature,
            cfg.top_p,
            should_stop=lambda: self._stop_requested,
            on_rollout_start=lambda idx, _step=step: self._emit({
              "event": "status",
              "phase": "sampling",
              "step": _step,
              "rollout": idx,
              "group_size": cfg.group_size,
              "message": f"Step {_step} · Sampling rollout {idx}/{cfg.group_size}…",
            }),
          )
          tokens_generated_total += gen_toks
          if self._stop_requested or len(comp_ids_list) < cfg.group_size:
            break

          self._emit({
            "event": "status",
            "phase": "verifying",
            "step": step,
            "message": f"Step {step} · Verifying {cfg.group_size} rollouts…",
          })
          results = registry.verify_batch(
            cfg.domain,
            comp_texts,
            problem,
            partial_reward=cfg.partial_reward,
            format_reward_weight=cfg.format_reward_weight,
            timeout_s=cfg.verifier_timeout_s,
          )
          rewards = [r.reward + r.format_reward for r in results]

          chosen_problem = problem
          chosen_prompt_ids = prompt_ids
          chosen_comp_ids = comp_ids_list
          chosen_comp_texts = comp_texts
          chosen_results = results
          chosen_rewards = rewards

          if is_zero_variance_group(rewards):
            zero_adv_skips += 1
            if cfg.dynamic_sampling and attempt + 1 < max_attempts:
              continue
          break

        if self._stop_requested or len(chosen_comp_ids) < cfg.group_size:
          break

        self._emit({
          "event": "status",
          "phase": "updating",
          "step": step,
          "message": f"Step {step} · Updating LoRA weights…",
        })

        input_ids, target_ids, mask = build_padded_batch(chosen_prompt_ids, chosen_comp_ids, pad_token_id)
        prompt_len = len(chosen_prompt_ids)
        rewards_arr = mx.array(chosen_rewards, dtype=mx.float32)
        if is_zero_variance_group(chosen_rewards):
          advantages_arr = mx.zeros_like(rewards_arr)
        else:
          advantages_arr = _compute_advantages(rewards_arr, cfg)
        mx.eval(advantages_arr)

        # Reference logprobs via zero-copy LoRA scale toggle inside stop_gradient.
        ref_logp = compute_reference_logprobs_zero_copy(model, input_ids, target_ids, prompt_len)

        # Snapshot behavior policy logprobs and entropies prior to the optimizer step.
        old_logp_raw, old_entropy_raw = compute_completion_logprobs_and_entropy(
          model,
          input_ids,
          target_ids,
          prompt_len,
          need_entropy=True,
        )
        old_logp = mx.stop_gradient(old_logp_raw)
        assert old_entropy_raw is not None
        old_entropy = mx.stop_gradient(old_entropy_raw)
        mx.eval(old_logp, old_entropy)

        has_nonzero_grad = not is_zero_variance_group(chosen_rewards)
        grad_finite = True

        def _loss_fn(m: nn.Module) -> tuple[mx.array, dict[str, mx.array]]:
          lp_theta, _ = compute_completion_logprobs_and_entropy(
            m,
            input_ids,
            target_ids,
            prompt_len,
            need_entropy=False,
          )
          return _compute_objective(lp_theta, old_logp, ref_logp, advantages_arr, mask, cfg)

        loss_and_grad = nn.value_and_grad(model, _loss_fn)
        (loss_val, metrics), grads = loss_and_grad(model)
        mx.eval(loss_val, metrics, grads)

        grad_finite = _check_finite_tree(grads)
        loss_scalar = float(loss_val.item())
        if not math.isfinite(loss_scalar) or not grad_finite:
          raise FloatingPointError(f"Non-finite loss/gradient detected at step {step}: loss={loss_scalar}")

        if has_nonzero_grad:
          if cfg.max_grad_norm > 0:
            grads, _grad_norm = opt.clip_grad_norm(grads, max_norm=cfg.max_grad_norm)
          optimizer.update(model, grads)
          mx.eval(model.trainable_parameters(), optimizer.state)

        mean_entropy_val = float((mx.sum(old_entropy * mask) / mx.maximum(mx.sum(mask), 1.0)).item())
        kl_val = float(metrics["mean_kl"].item())
        clip_val = float(metrics["clip_fraction"].item())

        correct_lens = [len(c) for c, r in zip(chosen_comp_ids, chosen_results) if r.passed]
        wrong_lens = [len(c) for c, r in zip(chosen_comp_ids, chosen_results) if not r.passed]
        mean_correct_len = (sum(correct_lens) / len(correct_lens)) if correct_lens else 0.0
        mean_wrong_len = (sum(wrong_lens) / len(wrong_lens)) if wrong_lens else 0.0
        mean_reward_val = sum(chosen_rewards) / max(1, len(chosen_rewards))
        mean_format_val = sum(r.format_reward for r in chosen_results) / max(1, len(chosen_results))
        pass_rate_val = sum(1 for r in chosen_results if r.passed) / max(1, len(chosen_results))

        elapsed_s = max(1e-6, time.perf_counter() - step_start)
        tokens_per_sec = tokens_generated_total / elapsed_s
        peak_bytes = int(mx.get_peak_memory())
        peak_gib = peak_bytes / (1024.0 ** 3)

        adv_list = [float(x) for x in advantages_arr.tolist()]
        old_lp_cpu = old_logp.tolist()
        old_ent_cpu = old_entropy.tolist()

        samples_payload: list[dict[str, Any]] = []
        for idx, (c_ids, c_text, res, adv) in enumerate(
          zip(chosen_comp_ids, chosen_comp_texts, chosen_results, adv_list)
        ):
          length = len(c_ids)
          sample: dict[str, Any] = {
            "id": f"s{step}-{chosen_problem['id']}-g{idx}",
            "completion": c_text,
            "reward": round(float(res.reward), 4),
            "format_reward": round(float(res.format_reward), 4),
            "advantage": round(adv, 4),
            "token_count": length,
            "verifier_passed": bool(res.passed),
            "verifier_latency_ms": round(float(res.execution_ms), 2),
            "failure_reason": res.failure_reason,
            "stderr_snippet": res.stderr_snippet,
          }
          if cfg.include_tokens_in_telemetry:
            sample["token_ids"] = c_ids
            sample["token_logprobs"] = _round_list(old_lp_cpu[idx][:length])
            sample["token_entropies"] = _round_list(old_ent_cpu[idx][:length])
            sample["token_advantages"] = _round_list([adv] * length)
          samples_payload.append(sample)

        step_event = {
          "event": "step",
          "step": step,
          "timestamp": _utc_now_iso(),
          "loss": round(loss_scalar, 6),
          "mean_reward": round(mean_reward_val, 4),
          "mean_format_reward": round(mean_format_val, 4),
          "pass_rate": round(pass_rate_val, 4),
          "kl_divergence": round(kl_val, 6),
          "mean_entropy": round(mean_entropy_val, 4),
          "clip_fraction": round(clip_val, 4),
          "mean_correct_length": round(mean_correct_len, 2),
          "mean_wrong_length": round(mean_wrong_len, 2),
          "zero_advantage_skips": zero_adv_skips,
          "peak_memory_bytes": peak_bytes,
          "peak_memory_gib": round(peak_gib, 3),
          "tokens_per_sec": round(tokens_per_sec, 1),
          "rollout_group": {
            "prompt_id": chosen_problem["id"],
            "prompt": chosen_problem["prompt"],
            "domain": cfg.domain,
            "samples": samples_payload,
          },
        }
        self._emit(step_event)
        steps_summary.append(step_event)
        last_step = step

        if cfg.save_every_steps > 0 and (step + 1) % cfg.save_every_steps == 0:
          adapter_path, _ = save_lora_checkpoint(model, cfg, lora_cfg, cfg.output_dir, step)
          self._emit({
            "event": "checkpoint_saved",
            "step": step,
            "path": str(Path(cfg.output_dir)),
            "adapter_file": str(adapter_path),
          })

        mx.clear_cache()

      adapter_path, _ = save_lora_checkpoint(model, cfg, lora_cfg, cfg.output_dir, max(0, last_step))
      self._emit({
        "event": "checkpoint_saved",
        "step": max(0, last_step),
        "path": str(Path(cfg.output_dir)),
        "adapter_file": str(adapter_path),
      })

      if self._stop_requested:
        self._emit({
          "event": "stopped",
          "step": max(0, last_step),
          "reason": "signal",
          "checkpoint_path": str(adapter_path),
        })
      else:
        self._emit({
          "event": "completed",
          "total_steps": len(steps_summary),
          "checkpoint_path": str(adapter_path),
          "peak_memory_gib": round(mx.get_peak_memory() / (1024.0 ** 3), 3),
        })

      return {
        "steps": steps_summary,
        "checkpoint_path": str(adapter_path),
        "peak_memory_gib": mx.get_peak_memory() / (1024.0 ** 3),
        "stopped": self._stop_requested,
      }
    except Exception as exc:
      self._emit({
        "event": "error",
        "step": max(0, last_step),
        "message": str(exc),
        "fatal": True,
      })
      raise
    finally:
      self._restore_signal_handlers()
