import Foundation

public struct RLVRRecipe: Codable, Equatable, Sendable {
  public static let defaultStarterModelID = "Qwen/Qwen2.5-1.5B-Instruct"

  public var modelID: String
  public var algorithm: AlgorithmVariant
  public var verifierOrder: [VerifierDomain]
  public var datasetPath: String?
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
  public var loraNumLayers: Int
  public var seed: UInt64
  public var totalSteps: Int

  public init(
    modelID: String = RLVRRecipe.defaultStarterModelID,
    algorithm: AlgorithmVariant = .drGRPO,
    verifierOrder: [VerifierDomain] = [.math, .sqlite, .python],
    datasetPath: String? = nil,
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
    loraNumLayers: Int = 8,
    seed: UInt64 = 42,
    totalSteps: Int = 120
  ) {
    self.modelID = modelID
    self.algorithm = algorithm
    self.verifierOrder = verifierOrder
    self.datasetPath = datasetPath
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
    self.loraNumLayers = loraNumLayers
    self.seed = seed
    self.totalSteps = totalSteps
  }

  public init(from decoder: Decoder) throws {
    let container = try decoder.container(keyedBy: CodingKeys.self)
    self.modelID = try container.decode(String.self, forKey: .modelID)
    self.algorithm = try container.decode(AlgorithmVariant.self, forKey: .algorithm)
    self.verifierOrder = try container.decode([VerifierDomain].self, forKey: .verifierOrder)
    self.datasetPath = try container.decodeIfPresent(String.self, forKey: .datasetPath)
    self.groupSize = try container.decode(Int.self, forKey: .groupSize)
    self.maxCompletionTokens = try container.decode(Int.self, forKey: .maxCompletionTokens)
    self.learningRate = try container.decode(Double.self, forKey: .learningRate)
    self.klCoefficient = try container.decode(Double.self, forKey: .klCoefficient)
    self.clipLow = try container.decode(Double.self, forKey: .clipLow)
    self.clipHigh = try container.decode(Double.self, forKey: .clipHigh)
    self.dynamicSampling = try container.decode(Bool.self, forKey: .dynamicSampling)
    self.tokenLevelLoss = try container.decode(Bool.self, forKey: .tokenLevelLoss)
    self.formatRewardWeight = try container.decode(Double.self, forKey: .formatRewardWeight)
    self.verifierTimeoutSeconds = try container.decode(Double.self, forKey: .verifierTimeoutSeconds)
    self.loraRank = try container.decode(Int.self, forKey: .loraRank)
    self.loraAlpha = try container.decode(Double.self, forKey: .loraAlpha)
    self.loraNumLayers = try container.decodeIfPresent(Int.self, forKey: .loraNumLayers) ?? 8
    self.seed = try container.decode(UInt64.self, forKey: .seed)
    self.totalSteps = try container.decode(Int.self, forKey: .totalSteps)
  }

  public var activeDomain: VerifierDomain {
    verifierOrder.first ?? .math
  }

  public var isClipHigherEnabled: Bool {
    clipHigh > clipLow + 1e-4
  }
}
