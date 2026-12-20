import Foundation

public struct RolloutSnapshot: Codable, Equatable, Identifiable, Sendable {
  public let id: String
  public let step: Int
  public let promptID: String
  public let domain: VerifierDomain
  public let completion: String
  public let reward: Double
  public let formatReward: Double
  public let advantage: Double
  public let tokenCount: Int
  public let verifierPassed: Bool
  public let verifierLatencyMs: Double
  public let verifierTrace: String?

  public init(
    id: String,
    step: Int,
    promptID: String,
    domain: VerifierDomain,
    completion: String,
    reward: Double,
    formatReward: Double,
    advantage: Double,
    tokenCount: Int,
    verifierPassed: Bool,
    verifierLatencyMs: Double,
    verifierTrace: String? = nil
  ) {
    self.id = id
    self.step = step
    self.promptID = promptID
    self.domain = domain
    self.completion = completion
    self.reward = reward
    self.formatReward = formatReward
    self.advantage = advantage
    self.tokenCount = tokenCount
    self.verifierPassed = verifierPassed
    self.verifierLatencyMs = verifierLatencyMs
    self.verifierTrace = verifierTrace
  }
}
