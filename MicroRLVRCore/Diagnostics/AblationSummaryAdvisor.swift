import Foundation
import FoundationModels

public enum AblationSummaryOutcome: Equatable, Sendable {
  case generated(String)
  case unavailable(String)
  case failed(String)
}

public enum AblationSummaryAdvisor {
  public static func summarize(runs: [AblationRun]) async -> AblationSummaryOutcome {
    guard !runs.isEmpty else {
      return .failed("Pin at least one training run before requesting a diagnostic summary.")
    }

    let model = SystemLanguageModel.default
    switch model.availability {
    case .available:
      break
    case .unavailable(let reason):
      return .unavailable("On-device Apple Intelligence is currently unavailable (\(String(describing: reason))).")
    }

    var lines: [String] = []
    for run in runs {
      let ratio = run.wrongToCorrectLengthRatio.map { String(format: "%.2fx", $0) } ?? "n/a"
      let evalNote: String
      if let ev = run.evalReport {
        let p1 = ev.postRL.passAt1.map { String(format: "%.1f%%", $0 * 100) } ?? "n/a"
        let p4 = ev.postRL.passAt4.map { String(format: "%.1f%%", $0 * 100) } ?? "n/a"
        evalNote = "held-out Pass@1=\(p1), Pass@4=\(p4)"
      } else {
        evalNote = "no held-out eval recorded"
      }
      let alertKinds = run.alerts.map(\.kind.rawValue).joined(separator: ", ")
      lines.append(
        "- Run '\(run.name)' (\(run.algorithm.displayName), domain=\(run.domain.rawValue), steps=\(run.telemetry.count)): "
        + "final_reward=\(String(format: "%.3f", run.finalReward)), "
        + "pass_rate=\(String(format: "%.1f%%", run.finalPassRate * 100)), "
        + "kl=\(String(format: "%.4f", run.finalKL)), "
        + "entropy=\(String(format: "%.3f", run.finalEntropy)), "
        + "wrong/correct_len=\(ratio), "
        + "peak_mem=\(String(format: "%.2f", run.peakMemoryGiB))GiB, "
        + "\(evalNote), alerts=[\(alertKinds)]."
      )
    }

    let promptText = """
    Analyze the following RLVR post-training ablation metrics concisely in 4-6 crisp bullet points.
    Focus on reward/pass lift, KL stability, entropy collapse, response-length bias, and any concrete tuning recommendation.
    Do not invent metrics that are not listed below.

    \(lines.joined(separator: "\n"))
    """

    let session = LanguageModelSession {
      "You are an objective ML post-training researcher analyzing GRPO, Dr. GRPO, and DAPO experiment telemetry."
    }

    do {
      let response = try await session.respond(to: promptText)
      return .generated(response.content)
    } catch let error as LanguageModelError {
      let message: String
      switch error {
      case .contextSizeExceeded:
        message = "The ablation metrics exceeded the on-device model context window."
      case .guardrailViolation, .refusal:
        message = "The on-device model declined to summarize this input."
      case .rateLimited:
        message = "Apple Intelligence is temporarily rate-limited. Try again shortly."
      case .unsupportedLanguageOrLocale:
        message = "The current language or locale is not supported by Apple Intelligence."
      case .timeout:
        message = "The on-device diagnostic summary timed out."
      default:
        message = error.localizedDescription
      }
      return .failed(message)
    } catch {
      return .failed(error.localizedDescription)
    }
  }
}
