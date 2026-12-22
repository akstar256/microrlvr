<div align="center">

<img src="docs/app-icon.png" alt="MicroRLVR App Icon" width="96" height="96" />

# MicroRLVR

**On-Device RLVR Post-Training Microscope for Apple Silicon**

Run, inspect, and compare **Vanilla GRPO**, **Dr. GRPO**, and **DAPO** with **Swift 6**, **SwiftUI**, **Metal**, **MLX**, and deterministic **Math / Python / SQL** verifiers — entirely offline inside a native `.microrlvr` macOS workspace.

<p>
  <img src="https://img.shields.io/badge/platform-macOS%2027.0%2B%20%28Apple%20Silicon%29-15171A?style=flat-square" alt="Platform: macOS 27.0+ (Apple Silicon)" />
  <img src="https://img.shields.io/badge/Swift-6.0-F05138?style=flat-square" alt="Swift 6.0" />
  <img src="https://img.shields.io/badge/MLX-GRPO%20%7C%20Dr.%20GRPO%20%7C%20DAPO-38A3A5?style=flat-square" alt="MLX: GRPO | Dr. GRPO | DAPO" />
  <a href="#running-tests"><img src="https://img.shields.io/badge/Tests-124%20Passing%20%2848%20Swift%20%2B%2076%20Python%29-22C55E?style=flat-square" alt="Tests: 124 Passing (48 Swift + 76 Python)" /></a>
</p>

</div>

---

## Overview

**MicroRLVR** is a native macOS desktop instrument for studying **Reinforcement Learning with Verifiable Rewards (RLVR)** locally on Apple Silicon Macs.

Instead of firing blind cloud training jobs and squinting at terminal logs after the fact, MicroRLVR puts a **120fps Metal microscope** over every step of on-device LoRA post-training: **group rollout advantage fields**, **per-token gradient & entropy ribbons**, **deterministic verifier stderr traces**, **live Mach Unified Memory telemetry**, and **multi-run ablation benchmarking** with held-out **Pass@1 / Pass@4** evaluation — all persisted in a single `.microrlvr` document package.

### Why It Exists

Post-training small reasoning models (`Qwen2.5-1.5B-Instruct`, `Qwen3-0.6B`) with group-relative RL fails in subtle ways that aggregate loss curves hide:
- **Zero-variance group starvation:** When every rollout in a group fails (`0/G`) or passes (`G/G`), group-normalized advantage collapses to `0` and the step wastes compute with zero gradient signal.
- **Wrong-answer length inflation:** Vanilla GRPO's length normalization and standard policy clipping can accidentally dilute gradients on long incorrect completions, pushing models to ramble rather than reason.
- **Silent entropy collapse & format hacking:** Mean reward can look flat or rising even as token entropy craters into degenerate repetition loops or the model games formatting tags (`\boxed{...}`) without improving real correctness.
- **Blind tuning across algorithms:** Comparing Vanilla GRPO, Dr. GRPO, and DAPO (`Clip-Higher`, `Dynamic Sampling`, `Token-Level Loss`) usually requires juggling separate scripts, logs, and ad-hoc eval notebooks.

**MicroRLVR makes every rollout, advantage sign, token spike, and failure mode visible in real time.**

### Who It Is Made For

- **ML Engineers & Researchers** running fast, reproducible GRPO / Dr. GRPO / DAPO ablations locally on 16–24 GiB+ Apple Silicon Macs before scaling up to cloud clusters.
- **Post-Training Learners & Students** who want to *see* how group advantages, KL divergence (`k3`), entropy, Clip-Higher (`0.20 / 0.28`), Dynamic Sampling, and Token-Level Loss reshape model behavior token by token.
- **On-Device AI Builders** pairing RLVR fine-tuning on **MLX** with downstream **QuantLab** / Core AI deployment via one-click adapter export.

### Supported Models & Verifier Domains

MicroRLVR works with local Hugging Face / MLX checkpoints cached in `~/.cache/huggingface/hub` and ships with **three deterministic offline verifier domains** (plus drag-to-reorder priority in the inspector):

- **Cached Starter Models:**
  - `Qwen/Qwen2.5-1.5B-Instruct` (`2.89 GiB`, Starter Default)
  - `Qwen/Qwen3-0.6B` (`1.41 GiB`)
  - Any compatible local MLX-LM causal transformer checkpoint supported by `mlx-lm`
- **Deterministic Verifier Domains:**
  - **Symbolic Math (`sympy`):** Extracts `\boxed{...}` or `<answer>...</answer>` expressions, strips formatting edge cases, and checks algebraic equivalence via `sympy`.
  - **Python Unit Tests (`python_sandbox`):** Executes generated Python code in an isolated subprocess sandbox against unit test assertions, surfacing exact `syntax_error`, `runtime_error`, and `wrong_answer` traces.
  - **SQLite Equivalence (`sql_verifier`):** Runs generated SQL queries against in-memory SQLite fixtures and compares result sets deterministically against ground-truth queries.

> **Dynamic Apple Silicon Scaling:** MicroRLVR probes your Mac's actual Unified Memory, Metal Working Set, Max Buffer size, `uv` path, Python packages, and cached models at launch—automatically warning when a recipe's batch budget (`G × L`) approaches your hardware ceiling.

---

## Screenshots

### 1. Environment Probe & Live Hardware Verification
Before starting any run, MicroRLVR verifies Apple Silicon chip specs, Unified Memory ceiling, Metal limits, `uv` + `~/MicroRLVREnv` package versions (`mlx`, `mlx-lm`, `mlx-metal`, `safetensors`, `sympy`, `numpy`, `pytest`), and locally cached base models.

![MicroRLVR Environment Probe](docs/screenshots/environment-probe.png)

### 2. Rollout Field (`Metal`) — Advantage, Length & Zero-Variance Contrast
Inspect every rollout in a group (`G` rows × `L` tokens) rendered on Metal with live entropy shading, advantage polarity (**amber `+A`**, **red `-A`**, **teal `Pass`**, **muted slate `Skipped`**), and step replay scrubbing (`Step 0 → Live`).

- **DAPO (`Qwen2.5-1.5B-Instruct` · MATH `math-031` · `G=6`, `L=320`) — Clean 3-fail / 3-pass length separation:**
![MicroRLVR Rollout Field DAPO Math](docs/screenshots/rollout-field-dapo-math.png)

- **DAPO (`Qwen2.5-1.5B-Instruct` · Python Unit Tests `py-029` · `G=6`, `L=320`) — Mixed `wrong_answer`, `runtime_error`, `syntax_error` vs. verified passing implementations:**
![MicroRLVR Rollout Field DAPO Python](docs/screenshots/rollout-field-dapo-python.png)

- **Vanilla GRPO (`math-034`, `0/6` all-fail) — Zero-variance skipped group rendered in muted slate:**
![MicroRLVR Rollout Field Zero-Variance Skipped Group](docs/screenshots/rollout-field-zero-variance.png)

### 3. Training Dynamics (`Metal` + Swift Charts)
Track policy drift (`KL k3`), mean token entropy, clip fraction, reward vs. pass rate, and correct-vs-wrong response length trajectories across every step—with interactive crosshair scrubbing and live failure-mode alerts.

- **DAPO (`15 steps`, `KL Beta = 0.000`, all 3 DAPO enhancements ON) — Stable entropy and tight reward/pass alignment:**
![MicroRLVR Training Dynamics DAPO](docs/screenshots/training-dynamics-dapo.png)

- **Dr. GRPO (`15 steps`, `KL Beta = 0.020`, `Dynamic Sampling ON`) — Live diagnostic alerts catching length inflation (`1.73×`) and 4-gram repetition loops:**
![MicroRLVR Training Dynamics Dr. GRPO](docs/screenshots/training-dynamics-dr-grpo.png)

### 4. Token Microscope (`Metal`) — Wrong vs. Pass Side-by-Side
Click any rollout card to inspect its exact completion trace, extracted answer or verifier stderr trace, token IDs, per-token log-probability, entropy, and advantage inside the Metal **Token Gradient & Entropy Ribbon** (with a `4,096`-token safety cap).

- **Rollout 1 (`math-018` · `extract_failed`, `A = -0.733`, `320 tok`) — Truncated before `\boxed{...}` with red negative-advantage ribbon:**
![MicroRLVR Token Microscope Failed Rollout](docs/screenshots/token-microscope-wrong.png)

- **Rollout 2 (`math-018` · `Verified Pass`, `A = +0.367`, `214 tok`) — Clean derivation and `\boxed{\frac{5}{36}}` extraction in `0.1 ms`:**
![MicroRLVR Token Microscope Passing Rollout](docs/screenshots/token-microscope-pass.png)

### 5. Ablation & Eval Arena — Verified MATH & Python Benchmarks
Pin multiple completed runs in the same `.microrlvr` workspace to overlay Reward, Pass Rate, KL/Entropy, and Correct-vs-Wrong Length curves, run deterministic **held-out Pass@1 / Pass@4 evaluations**, export checkpoints for **QuantLab**, and generate a local **On-Device Diagnostic Summary** + Markdown report.

- **MATH Ablation Arena — All 4 pinned runs (`Recipe 1` through `Recipe 3b DAPO`) overlaid:**
![MicroRLVR Ablation Arena MATH Overview](docs/screenshots/ablation-arena-math-top.png)

- **MATH Held-Out Evaluation (`10 problems · n=4`) — DAPO achieves `+20.0 pp` Pass@1 (`47.5% → 67.5%`) & `+20.0 pp` Pass@4 (`60.0% → 80.0%`) with 3/3 positive flips and 0 regressions:**
![MicroRLVR Ablation Arena MATH Evaluation and Summary](docs/screenshots/ablation-arena-math-eval.png)

- **Python Unit Tests Held-Out Evaluation (`10 problems · n=4`) — DAPO achieves `+7.5 pp` Pass@1 (`60.0% → 67.5%`) & `+10.0 pp` Pass@4 (`80.0% → 90.0%`) while shortening mean completions (`194.5 → 168.9 tok`):**
![MicroRLVR Ablation Arena Python Evaluation](docs/screenshots/ablation-arena-python.png)

#### Verified Benchmark Summary (`Qwen/Qwen2.5-1.5B-Instruct` · Apple M5 · 24 GiB Unified Memory · Held-Out `10 problems · n=4`)

##### MATH (`sympy` Verifier)
| Run | Steps | Config (`G / L / LR / KL / r / Layers`) | DAPO Toggles | Peak Mem | Pass@1 (Base → Post) | Pass@4 (Base → Post) | Mean Len |
| --- | :---: | --- | --- | :---: | :---: | :---: | :---: |
| `recipe 1 test` (Dr. GRPO) | `5` | `4 / 256 / 5e-6 / 0.040 / 16 / 8` | All OFF | `6.46 GiB` | `45.0% → 42.5%` (`-2.5 pp`) | `60.0% → 60.0%` | `99.2 → 101.0 tok` |
| `recipe 2 test` (Dr. GRPO) | `15` | `6 / 320 / 1e-5 / 0.020 / 16 / 12` | DynSamp ON | `9.70 GiB` | `47.5% → 57.5%` (`+10.0 pp`) | `60.0% → 70.0%` (`+10.0 pp`) | `84.0 → 154.8 tok` |
| `recipe 3a vanilla grpo` (GRPO) | `15` | `6 / 320 / 1e-5 / 0.020 / 16 / 12` | All OFF | `9.67 GiB` | `47.5% → 57.5%` (`+10.0 pp`) | `60.0% → 60.0%` | `84.0 → 142.9 tok` |
| **`recipe 3b dapo` (DAPO)** | **`15`** | **`6 / 320 / 1e-5 / 0.000 / 16 / 12`** | **All 3 ON** | **`9.69 GiB`** | **`47.5% → 67.5%` (`+20.0 pp`)** | **`60.0% → 80.0%` (`+20.0 pp`)** | **`84.0 → 200.4 tok`** |

##### Python Unit Tests (`python_sandbox` Verifier)
| Run | Steps | Config (`G / L / LR / KL / r / Layers`) | DAPO Toggles | Peak Mem | Pass@1 (Base → Post) | Pass@4 (Base → Post) | Mean Len |
| --- | :---: | --- | --- | :---: | :---: | :---: | :---: |
| `recipe 3 test vanilla` (GRPO) | `15` | `6 / 320 / 1e-5 / 0.020 / 16 / 12` | All OFF | `9.66 GiB` | `60.0% → 60.0%` (`+0.0 pp`) | `80.0% → 70.0%` (`-10.0 pp`) | `194.5 → 192.1 tok` |
| **`recipe 3 test dapo` (DAPO)** | **`15`** | **`6 / 320 / 1e-5 / 0.000 / 16 / 12`** | **All 3 ON** | **`9.66 GiB`** | **`60.0% → 67.5%` (`+7.5 pp`)** | **`80.0% → 90.0%` (`+10.0 pp`)** | **`194.5 → 168.9 tok`** |

> **Key Takeaways:**
> - **DAPO outperformed every baseline on both domains** at identical memory (`~9.66–9.69 GiB` peak on 24 GiB Unified Memory), doubling the Pass@1 lift over Vanilla GRPO on MATH (`+20.0 pp` vs. `+10.0 pp`) with **3/3 positive flips and 0 regressions**.
> - **On Python Unit Tests**, Vanilla GRPO stalled (`+0.0 pp` Pass@1, `-10.0 pp` Pass@4), whereas DAPO raised **Pass@1 to `67.5%` (`+7.5 pp`)** and **Pass@4 to `90.0%` (`+10.0 pp`)** while *shortening* mean completions (`194.5 → 168.9 tok`).
> - **Length-bias diagnostics:** On Python, enabling Token-Level Loss still surfaced a legitimate `1.52×` length-inflation warning at Step 9—MicroRLVR now adapts its recommendation based on whether `Token-Level Loss` and `Dynamic Sampling` are already enabled.

### 6. Interactive 4-Stage Onboarding
First-launch guided tour featuring interactive pass-rate advantage sliders, algorithm gradient-weight comparison (`Vanilla GRPO`, `Dr. GRPO`, `DAPO`), live token-entropy scrubbing, and automatic environment readiness verification.

![MicroRLVR Interactive 4-Stage Onboarding](docs/screenshots/onboarding.jpg)

---

## Key Features

- **Three On-Device RLVR Algorithms (Pure MLX):** Switch between **Vanilla GRPO**, **Dr. GRPO**, and **DAPO** with independent toggles for **Clip-Higher (`0.20 / 0.28`)**, **Dynamic Sampling**, and **Token-Level Loss**, plus Float32 zero-variance advantage clamping and LoRA layer clamping to match the loaded model's layer count.
- **Deterministic Offline Verifiers (Zero API Cost):**
  - `math_verifier.py` (`sympy` symbolic equivalence + `\boxed{...}` / `<answer>` extraction)
  - `python_sandbox.py` (isolated subprocess execution with syntax/runtime/wrong-answer traces)
  - `sql_verifier.py` (in-memory SQLite fixture execution & deterministic result-set equivalence)
- **Live Metal Microscope (`MTKView`):** Custom Metal shaders power the **Rollout Advantage & Entropy Field** (`RLVRFieldShader.metal`, supporting up to `G=32`), **Policy Drift & Entropy Oscilloscope** (`KLDriftRibbon.metal`), and **Token Gradient & Entropy Ribbon** (`TokenHeatShader.metal`).
- **Context-Aware Failure-Mode Diagnostics:** Real-time alerts for **Entropy Collapse**, **Wrong-Answer Length Inflation** (adapts advice based on algorithm and `tokenLevelLoss`), **Zero-Advantage Group Starvation** (adapts advice based on `dynamicSampling`), and **Reward Hacking / Degenerate 4-Gram Repetition**.
- **Native `.microrlvr` Document Workspace & QuantLab Handoff:** Full macOS `DocumentGroup` autosave, pinned ablation history, held-out `Pass@1 / Pass@4` evaluation, Markdown report export (`BenchmarkReportExporter`), and adapter export ready for downstream compression in **QuantLab**.
- **Live Mach Unified Memory Telemetry:** Bottom status bar displaying real-time host status (`Nominal`), process footprint, kernel wired memory, Metal allocation, and your Mac's Metal working set.

---

## Prerequisites & Resources

> [!IMPORTANT]
> MicroRLVR targets **macOS 27.0+** on **Apple Silicon (`arm64`)**. The Python training engine (`rlvr_engine`) requires **Python 3.12** (`>=3.12,<3.13`) and **MLX**. Complete Steps A & B below before launching a training run.

### 1. Hardware & System Requirements

| Requirement | Minimum / Recommended | Notes |
| --- | --- | --- |
| **Mac** | Apple Silicon (`arm64`) | Required for MLX Metal acceleration & Unified Memory |
| **OS** | **macOS 27.0+** | Uses macOS 27 SwiftUI `DocumentGroup` & Metal APIs |
| **Unified Memory** | **16 GiB min / 24 GiB+ recommended** | `Qwen2.5-1.5B-Instruct` (`G=6, L=320`) peaks at `~9.7 GiB` |
| **Xcode** | **Xcode 27.0+** with Metal Toolchain | Required to compile Swift 6 targets & `.metal` shaders |
| **Python** | **3.12.x** (`>=3.12,<3.13`) | Managed cleanly via `uv` inside `~/MicroRLVREnv/.venv` |

### 2. Required Tools

- **`uv` (Python Environment Manager):** [docs.astral.sh/uv](https://docs.astral.sh/uv/)
  ```bash
  brew install uv
  ```
- **Pinned Python Dependencies** (defined in `rlvr_engine/pyproject.toml`):
  - [`mlx`](https://github.com/ml-explore/mlx) `==0.33.0`, `mlx-lm==0.32.2`, `mlx-metal==0.33.0`
  - `safetensors==0.8.0`, `sympy==1.14.0`, `numpy==2.5.5`
  - `pytest==9.2.0` *(dev / test suite)*

### 3. Setup Guide (Python Engine & Starter Model)

#### Step A — Create `~/MicroRLVREnv/.venv` and Install `rlvr_engine`
MicroRLVR looks for `~/MicroRLVREnv/.venv/bin/python` by default (you can also pick a custom interpreter in **Environment → Choose Python...** or **Settings**):

```bash
uv venv ~/MicroRLVREnv/.venv --python 3.12
uv pip install --python ~/MicroRLVREnv/.venv/bin/python -e ./rlvr_engine pytest==9.2.0
```

Verify the environment imports cleanly:
```bash
~/MicroRLVREnv/.venv/bin/python -c "import mlx, mlx_lm, sympy, safetensors, numpy; print('Ready')"
```

#### Step B — Cache a Starter Base Model (Optional Pre-Download)
Public Hugging Face checkpoints require no token. Pre-download either starter model so the **Environment Probe** marks it `Cached` immediately:

```bash
# Starter Default (~2.89 GiB)
~/MicroRLVREnv/.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct')"

# Lightweight Option (~1.41 GiB)
~/MicroRLVREnv/.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B')"
```

#### Step C — Engine Path Auto-Resolution
When launched from Xcode or `/Applications/MicroRLVR.app`, `ProbeSettings.resolveEngineSrcPath()` automatically locates `rlvr_engine/src` via:
1. Custom override in **Settings** (`microrlvr.engineSrcPath`)
2. App bundle resources (`Contents/Resources/rlvr_engine/src`)
3. `MICRORLVR_ENGINE_SRC` environment variable
4. Ancestor directory scan from the workspace/project root

---

## Building & Running

1. Open `MicroRLVR.xcodeproj` in **Xcode 27.0+**.
2. The project ships with **ad-hoc local signing** (`CODE_SIGN_IDENTITY = "-"`, empty `DEVELOPMENT_TEAM`) and bundle ID `com.akstar256.microrlvr` so it builds cleanly on any Mac without team-ID errors.
3. Keep **App Sandbox disabled** (`ENABLE_APP_SANDBOX = NO`) so MicroRLVR can spawn your local `~/MicroRLVREnv/.venv/bin/python` training subprocess and read `~/.cache/huggingface/hub`.
4. Select the **`MicroRLVR`** scheme with destination **My Mac**, and press **Cmd + R** (`⌘R`).
5. On first launch, the **4-Stage Onboarding** confirms your hardware, Python/MLX runtime, and cached models, then drops you straight into a starter experiment.

---

## Running Tests

MicroRLVR has **124 automated tests** across Swift and Python:
- **Swift Testing (`MicroRLVRTests`):** **48 tests across 12 suites** covering design contrast, recipe validation, edge-case hardening, `.microrlvr` document persistence, context-aware failure-mode diagnostics (`tokenLevelLoss` & `dynamicSampling`), Mach memory telemetry, Metal shader pipelines, Python env probing, and subprocess orchestration.
- **Python (`rlvr_engine/tests`):** **76 pytest tests** covering GRPO / Dr. GRPO / DAPO math, dataset loaders, Math/Python/SQL verifiers, trainer signal handling, held-out evaluation, adapter export, and MLX smoke checks.

Run the Swift test suite in Xcode (**Cmd + U**) or from Terminal:

```bash
xcodebuild test \
  -project MicroRLVR.xcodeproj \
  -scheme MicroRLVR \
  -destination "platform=macOS"
```

Run the Python engine test suite:

```bash
~/MicroRLVREnv/.venv/bin/pytest rlvr_engine/tests
```

---

## Project Architecture

```text
App/
├── App.swift                       # Lifecycle, DocumentGroup (.microrlvr), onboarding gate
├── ContentView.swift               # NavigationSplitView shell & tab routing
├── Info.plist                      # Bundle metadata & com.microrlvr.experiment UTType
└── Assets.xcassets/                # Optical Microscope Lens app icon (16px–1024px)
MicroRLVRApp/Views/                 # Environment, Rollout Field, Dynamics, Tokens, Arena,
                                    # Inspector, Memory Bar, Settings, 4-stage Onboarding
MicroRLVRCore/
├── Bridge/                         # EngineRunner, RLVRProcessOrchestrator, SessionStore
├── Diagnostics/                    # FailureModeAnalyzer, AblationSummaryAdvisor
├── Environment/                    # MachMemoryMonitor, PythonEnvProbe, ProbeSettings
├── Models/                         # RLVRRecipe, AlgorithmVariant, StepTelemetry, Manifest
└── Reporting/                      # BenchmarkReportExporter (Markdown reports)
MicroRLVRMetal/                     # MTKView canvases & Metal shaders (Field, KL, TokenHeat)
MicroRLVRTests/                     # 48 Swift Testing cases across 12 suites
rlvr_engine/
├── pyproject.toml                  # Pinned Python 3.12 + MLX 0.33.0 dependencies
├── src/rlvr_engine/
│   ├── algorithms/                 # grpo.py, dr_grpo.py, dapo.py
│   ├── datasets/                   # loader.py + starter math/python/sql JSONL suites
│   ├── verifiers/                  # math_verifier, python_sandbox, sql_verifier
│   ├── cli.py                      # JSONL event-stream CLI invoked by SwiftUI app
│   ├── trainer.py                  # On-device MLX LoRA RLVR loop & signal handling
│   ├── evaluator.py                # Held-out Pass@1 / Pass@4 evaluator
│   └── exporter.py                 # Adapter export for QuantLab / downstream inference
└── tests/                          # 76 pytest tests covering engine & verifiers
docs/                               # App icon, tech stack icons, and Retina screenshots
```

---

## Tech Stack

<p align="left">
  <img src="docs/icons/swift.png" alt="Swift" width="36" height="36" />&nbsp;&nbsp;
  <img src="docs/icons/swiftui.png" alt="SwiftUI" width="36" height="36" />&nbsp;&nbsp;
  <img src="docs/icons/metal.png" alt="Metal" width="36" height="36" />&nbsp;&nbsp;
  <img src="docs/icons/python.png" alt="Python" width="36" height="36" />&nbsp;&nbsp;
  <img src="docs/icons/mlx.png" alt="MLX" height="36" />
</p>

- **UI & Document Architecture:** Swift 6, SwiftUI (macOS 27 `DocumentGroup`, `@Observable`), Swift Charts
- **GPU Visualization:** Metal & MetalKit (`RLVRFieldShader.metal`, `KLDriftRibbon.metal`, `TokenHeatShader.metal`)
- **On-Device RLVR Engine:** Python 3.12, MLX `0.33.0`, `mlx-lm 0.32.2`, `mlx-metal 0.33.0`, `safetensors`, `numpy`
- **Deterministic Verifiers:** `sympy 1.14.0` (Math), isolated Python subprocess sandbox (Unit Tests), in-memory SQLite (SQL Equivalence)
