import Foundation

public enum AlgorithmVariant: String, CaseIterable, Codable, Identifiable, Sendable {
  case grpo
  case drGRPO = "dr_grpo"
  case dapo

  public var id: String { rawValue }

  public var displayName: String {
    switch self {
    case .grpo: "Vanilla GRPO"
    case .drGRPO: "Dr. GRPO"
    case .dapo: "DAPO"
    }
  }

  public var shortLabel: String {
    switch self {
    case .grpo: "GRPO"
    case .drGRPO: "Dr. GRPO"
    case .dapo: "DAPO"
    }
  }

  public var summary: String {
    switch self {
    case .grpo:
      "Std-normalized group advantage with per-response length scaling and symmetric PPO clip."
    case .drGRPO:
      "Removes std(r) division and per-response length scaling to eliminate difficulty and rambling bias."
    case .dapo:
      "Adds asymmetric Clip-Higher, dynamic zero-variance group filtering, and token-level loss averaging."
    }
  }

  public var usesStdNormalization: Bool {
    self == .grpo
  }

  public var usesFixedLengthConstant: Bool {
    self != .grpo
  }

  public var defaultClipLow: Double { 0.20 }

  public var defaultClipHigh: Double {
    self == .dapo ? 0.28 : 0.20
  }

  public var enablesDynamicSamplingByDefault: Bool {
    self == .dapo
  }

  public var enablesTokenLevelLossByDefault: Bool {
    self == .dapo
  }
}
