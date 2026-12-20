import Foundation

public struct DiagnosticAlert: Codable, Equatable, Identifiable, Sendable {
  public enum Kind: String, Codable, Sendable {
    case entropyCollapse = "entropy_collapse"
    case lengthBiasDivergence = "length_bias_divergence"
    case zeroAdvantageStarvation = "zero_advantage_starvation"
    case rewardHacking = "reward_hacking"
    case klSpike = "kl_spike"
    case memoryPressure = "memory_pressure"
    case verifierTimeout = "verifier_timeout"
  }

  public enum Severity: String, Codable, Sendable {
    case warning
    case critical
  }

  public let id: UUID
  public let kind: Kind
  public let severity: Severity
  public let step: Int
  public let title: String
  public let detail: String

  public init(
    id: UUID = UUID(),
    kind: Kind,
    severity: Severity,
    step: Int,
    title: String,
    detail: String
  ) {
    self.id = id
    self.kind = kind
    self.severity = severity
    self.step = step
    self.title = title
    self.detail = detail
  }
}
