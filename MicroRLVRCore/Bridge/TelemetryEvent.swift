import Foundation

public enum TelemetryEvent: Equatable, Sendable {
  case status(phase: String, message: String)
  case started(runID: String, modelID: String, algorithm: String, domain: String, totalSteps: Int)
  case step(telemetry: StepTelemetry, rollouts: [RolloutSnapshot])
  case checkpointSaved(step: Int, path: String, adapterFile: String)
  case completed(totalSteps: Int, checkpointPath: String?)
  case stopped(step: Int, reason: String, checkpointPath: String?)
  case error(message: String, fatal: Bool)
}

public enum TelemetryNDJSONParser {
  private struct WireSample: Decodable {
    let id: String
    let completion: String
    let reward: Double
    let format_reward: Double?
    let advantage: Double
    let token_count: Int
    let verifier_passed: Bool
    let verifier_latency_ms: Double
    let failure_reason: String?
    let stderr_snippet: String?
    let token_ids: [Int]?
    let token_logprobs: [Float]?
    let token_entropies: [Float]?
    let token_advantages: [Float]?
  }

  private struct WireRolloutGroup: Decodable {
    let prompt_id: String
    let prompt: String?
    let domain: String
    let samples: [WireSample]
  }

  private struct WireEnvelope: Decodable {
    let event: String
    let run_id: String?
    let model_id: String?
    let algorithm: String?
    let domain: String?
    let total_steps: Int?
    let step: Int?
    let timestamp: String?
    let loss: Double?
    let mean_reward: Double?
    let mean_format_reward: Double?
    let pass_rate: Double?
    let kl_divergence: Double?
    let mean_entropy: Double?
    let clip_fraction: Double?
    let mean_correct_length: Double?
    let mean_wrong_length: Double?
    let zero_advantage_skips: Int?
    let peak_memory_bytes: UInt64?
    let peak_memory_gib: Double?
    let tokens_per_sec: Double?
    let path: String?
    let adapter_file: String?
    let checkpoint_path: String?
    let reason: String?
    let message: String?
    let phase: String?
    let fatal: Bool?
    let rollout_group: WireRolloutGroup?
  }

  public static func parseLine(_ data: Data) -> TelemetryEvent? {
    guard !data.isEmpty else { return nil }
    guard let env = try? JSONDecoder().decode(WireEnvelope.self, from: data) else {
      return nil
    }

    switch env.event {
    case "status":
      return .status(
        phase: env.phase ?? "working",
        message: env.message ?? "Working…"
      )

    case "started":
      return .started(
        runID: env.run_id ?? "unknown",
        modelID: env.model_id ?? "",
        algorithm: env.algorithm ?? "",
        domain: env.domain ?? "math",
        totalSteps: env.total_steps ?? 0
      )

    case "step":
      guard let step = env.step,
            let loss = env.loss,
            let meanReward = env.mean_reward,
            let passRate = env.pass_rate,
            let kl = env.kl_divergence,
            let entropy = env.mean_entropy,
            let clip = env.clip_fraction,
            let correctLen = env.mean_correct_length,
            let wrongLen = env.mean_wrong_length else {
        return nil
      }

      let peakBytes: UInt64
      if let explicitBytes = env.peak_memory_bytes {
        peakBytes = explicitBytes
      } else if let gib = env.peak_memory_gib {
        peakBytes = UInt64(max(0, gib * 1_073_741_824.0))
      } else {
        peakBytes = 0
      }

      let telemetry = StepTelemetry(
        step: step,
        timestampISO8601: env.timestamp ?? "",
        loss: loss,
        meanReward: meanReward,
        meanFormatReward: env.mean_format_reward ?? 0,
        passRate: passRate,
        klDivergence: kl,
        meanEntropy: entropy,
        clipFraction: clip,
        meanCorrectLength: correctLen,
        meanIncorrectLength: wrongLen,
        zeroAdvantageSkipped: env.zero_advantage_skips ?? 0,
        peakMemoryBytes: peakBytes,
        tokensPerSec: env.tokens_per_sec ?? 0
      )

      var rollouts: [RolloutSnapshot] = []
      if let group = env.rollout_group {
        let domain = Self.decodeDomain(group.domain)
        rollouts.reserveCapacity(group.samples.count)
        for sample in group.samples {
          let trace: String?
          if let snippet = sample.stderr_snippet, !snippet.isEmpty {
            trace = snippet
          } else {
            trace = nil
          }
          rollouts.append(
            RolloutSnapshot(
              id: sample.id,
              step: step,
              promptID: group.prompt_id,
              prompt: group.prompt,
              domain: domain,
              completion: sample.completion,
              reward: sample.reward,
              formatReward: sample.format_reward ?? 0,
              advantage: sample.advantage,
              tokenCount: sample.token_count,
              verifierPassed: sample.verifier_passed,
              verifierLatencyMs: sample.verifier_latency_ms,
              failureReason: sample.failure_reason,
              verifierTrace: trace,
              tokenIDs: sample.token_ids,
              tokenLogprobs: sample.token_logprobs,
              tokenEntropies: sample.token_entropies,
              tokenAdvantages: sample.token_advantages
            )
          )
        }
      }
      return .step(telemetry: telemetry, rollouts: rollouts)

    case "checkpoint_saved":
      return .checkpointSaved(
        step: env.step ?? 0,
        path: env.path ?? "",
        adapterFile: env.adapter_file ?? ""
      )

    case "completed":
      return .completed(
        totalSteps: env.total_steps ?? 0,
        checkpointPath: env.checkpoint_path
      )

    case "stopped":
      return .stopped(
        step: env.step ?? 0,
        reason: env.reason ?? "stopped",
        checkpointPath: env.checkpoint_path
      )

    case "error":
      return .error(
        message: env.message ?? "Unknown training error",
        fatal: env.fatal ?? true
      )

    default:
      return nil
    }
  }

  private static func decodeDomain(_ raw: String) -> VerifierDomain {
    switch raw.lowercased() {
    case "python", "py": .python
    case "sql", "sqlite": .sqlite
    default: .math
    }
  }
}
