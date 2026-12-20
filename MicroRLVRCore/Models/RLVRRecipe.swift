import Foundation

public struct RLVRRecipe: Codable, Equatable, Sendable {
  public static let defaultStarterModelID = "Qwen/Qwen2.5-1.5B-Instruct"

  public var modelID: String
  public var algorithm: AlgorithmVariant
  public var verifierOrder: [VerifierDomain]
  public var groupSize: Int
  public var maxCompletionTokens: Int
  public var learningRate: Double
  public var klCoefficient: Double
  public var clipLow: Double
  public var clipHigh: Double
  public var dynamicSampling: Bool
  public var tokenLevelLoss: Bool
  public var formatRewardWeight: Double
  public var verifierTimeoutSeconds: Double
  public var loraRank: Int
  public var loraAlpha: Double
  public var seed: UInt64
  public var totalSteps: Int

  public init(
    modelID: String = RLVRRecipe.defaultStarterModelID,
    algorithm: AlgorithmVariant = .drGRPO,
    verifierOrder: [VerifierDomain] = [.math, .sqlite, .python],
    groupSize: Int = 8,
    maxCompletionTokens: Int = 512,
    learningRate: Double = 5e-6,
    klCoefficient: Double = 0.04,
    clipLow: Double = 0.20,
    clipHigh: Double = 0.20,
    dynamicSampling: Bool = false,
    tokenLevelLoss: Bool = false,
    formatRewardWeight: Double = 0.1,
    verifierTimeoutSeconds: Double = 2.0,
    loraRank: Int = 16,
    loraAlpha: Double = 32.0,
    seed: UInt64 = 42,
    totalSteps: Int = 120
  ) {
    self.modelID = modelID
    self.algorithm = algorithm
    self.verifierOrder = verifierOrder
    self.groupSize = groupSize
    self.maxCompletionTokens = maxCompletionTokens
    self.learningRate = learningRate
    self.klCoefficient = klCoefficient
    self.clipLow = clipLow
    self.clipHigh = clipHigh
    self.dynamicSampling = dynamicSampling
    self.tokenLevelLoss = tokenLevelLoss
    self.formatRewardWeight = formatRewardWeight
    self.verifierTimeoutSeconds = verifierTimeoutSeconds
    self.loraRank = loraRank
    self.loraAlpha = loraAlpha
    self.seed = seed
    self.totalSteps = totalSteps
  }
}
