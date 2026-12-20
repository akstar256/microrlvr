import Foundation

public struct RolloutSnapshot: Codable, Equatable, Identifiable, Sendable {
  public let id: String
  public let step: Int
  public let promptID: String
  public let prompt: String?
  public let domain: VerifierDomain
  public let completion: String
  public let reward: Double
  public let formatReward: Double
  public let advantage: Double
  public let tokenCount: Int
  public let verifierPassed: Bool
  public let verifierLatencyMs: Double
  public let failureReason: String?
  public let verifierTrace: String?
  public let tokenIDs: [Int]?
  public let tokenLogprobs: [Float]?
  public let tokenEntropies: [Float]?
  public let tokenAdvantages: [Float]?

  public init(
    id: String,
    step: Int,
    promptID: String,
    prompt: String? = nil,
    domain: VerifierDomain,
    completion: String,
    reward: Double,
    formatReward: Double,
    advantage: Double,
    tokenCount: Int,
    verifierPassed: Bool,
    verifierLatencyMs: Double,
    failureReason: String? = nil,
    verifierTrace: String? = nil,
    tokenIDs: [Int]? = nil,
    tokenLogprobs: [Float]? = nil,
    tokenEntropies: [Float]? = nil,
    tokenAdvantages: [Float]? = nil
  ) {
    self.id = id
    self.step = step
    self.promptID = promptID
    self.prompt = prompt
    self.domain = domain
    self.completion = completion
    self.reward = reward
    self.formatReward = formatReward
    self.advantage = advantage
    self.tokenCount = tokenCount
    self.verifierPassed = verifierPassed
    self.verifierLatencyMs = verifierLatencyMs
    self.failureReason = failureReason
    self.verifierTrace = verifierTrace
    self.tokenIDs = tokenIDs
    self.tokenLogprobs = tokenLogprobs
    self.tokenEntropies = tokenEntropies
    self.tokenAdvantages = tokenAdvantages
  }
}
