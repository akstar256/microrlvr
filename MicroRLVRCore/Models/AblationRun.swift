import Foundation

public struct EvalProblemResult: Codable, Equatable, Identifiable, Sendable {
  public let id: String
  public let passedCount: Int
  public let nSamples: Int
  public let passAtK: [String: Double]
  public let failureReasons: [String]
  public let meanTokens: Double

  enum CodingKeys: String, CodingKey {
    case id
    case passedCount = "passed_count"
    case nSamples = "n_samples"
    case passAtK = "pass_at_k"
    case failureReasons = "failure_reasons"
    case meanTokens = "mean_tokens"
  }

  public init(
    id: String,
    passedCount: Int,
    nSamples: Int,
    passAtK: [String: Double],
    failureReasons: [String] = [],
    meanTokens: Double = 0
  ) {
    self.id = id
    self.passedCount = passedCount
    self.nSamples = nSamples
    self.passAtK = passAtK
    self.failureReasons = failureReasons
    self.meanTokens = meanTokens
  }
}

public struct EvalSplitMetrics: Codable, Equatable, Sendable {
  public let passAtK: [String: Double]
  public let meanCompletionLength: Double
  public let tokensPerSec: Double
  public let totalProblems: Int
  public let problemResults: [EvalProblemResult]

  enum CodingKeys: String, CodingKey {
    case passAtK = "pass_at_k"
    case meanCompletionLength = "mean_completion_length"
    case tokensPerSec = "tokens_per_sec"
    case totalProblems = "total_problems"
    case problemResults = "problem_results"
  }

  public init(
    passAtK: [String: Double],
    meanCompletionLength: Double,
    tokensPerSec: Double,
    totalProblems: Int,
    problemResults: [EvalProblemResult] = []
  ) {
    self.passAtK = passAtK
    self.meanCompletionLength = meanCompletionLength
    self.tokensPerSec = tokensPerSec
    self.totalProblems = totalProblems
    self.problemResults = problemResults
  }

  public var passAt1: Double? { passAtK["1"] }
  public var passAt4: Double? { passAtK["4"] }
}

public struct EvalProblemFlip: Codable, Equatable, Identifiable, Sendable {
  public let id: String
  public let improved: Bool
  public let basePassed: Int
  public let postRLPassed: Int

  enum CodingKeys: String, CodingKey {
    case id
    case improved
    case basePassed = "base_passed"
    case postRLPassed = "post_rl_passed"
  }

  public init(id: String, improved: Bool, basePassed: Int, postRLPassed: Int) {
    self.id = id
    self.improved = improved
    self.basePassed = basePassed
    self.postRLPassed = postRLPassed
  }
}

public struct EvalComparisonReport: Codable, Equatable, Sendable {
  public let modelID: String
  public let adapterPath: String?
  public let domain: String
  public let split: String
  public let nSamples: Int
  public let kValues: [Int]
  public let base: EvalSplitMetrics?
  public let postRL: EvalSplitMetrics
  public let flips: [EvalProblemFlip]

  enum CodingKeys: String, CodingKey {
    case modelID = "model_id"
    case adapterPath = "adapter_path"
    case domain
    case split
    case nSamples = "n_samples"
    case kValues = "k_values"
    case base
    case postRL = "post_rl"
    case flips
  }

  public init(
    modelID: String,
    adapterPath: String? = nil,
    domain: String,
    split: String = "eval",
    nSamples: Int,
    kValues: [Int],
    base: EvalSplitMetrics? = nil,
    postRL: EvalSplitMetrics,
    flips: [EvalProblemFlip] = []
  ) {
    self.modelID = modelID
    self.adapterPath = adapterPath
    self.domain = domain
    self.split = split
    self.nSamples = nSamples
    self.kValues = kValues
    self.base = base
    self.postRL = postRL
    self.flips = flips
  }
}

public struct AblationRun: Codable, Equatable, Identifiable, Sendable {
  public let id: UUID
  public var name: String
  public let createdAt: Date
  public let algorithm: AlgorithmVariant
  public let modelID: String
  public let domain: VerifierDomain
  public let recipe: RLVRRecipe
  public let telemetry: [StepTelemetry]
  public let alerts: [DiagnosticAlert]
  public var checkpointPath: String?
  public var evalReport: EvalComparisonReport?

  public init(
    id: UUID = UUID(),
    name: String,
    createdAt: Date = Date(),
    algorithm: AlgorithmVariant,
    modelID: String,
    domain: VerifierDomain,
    recipe: RLVRRecipe,
    telemetry: [StepTelemetry],
    alerts: [DiagnosticAlert] = [],
    checkpointPath: String? = nil,
    evalReport: EvalComparisonReport? = nil
  ) {
    self.id = id
    self.name = name
    self.createdAt = createdAt
    self.algorithm = algorithm
    self.modelID = modelID
    self.domain = domain
    self.recipe = recipe
    self.telemetry = telemetry
    self.alerts = alerts
    self.checkpointPath = checkpointPath
    self.evalReport = evalReport
  }

  public var finalReward: Double {
    telemetry.last?.meanReward ?? 0
  }

  public var finalPassRate: Double {
    telemetry.last?.passRate ?? 0
  }

  public var finalKL: Double {
    telemetry.last?.klDivergence ?? 0
  }

  public var finalEntropy: Double {
    telemetry.last?.meanEntropy ?? 0
  }

  public var peakMemoryGiB: Double {
    Double(telemetry.map(\.peakMemoryBytes).max() ?? 0) / 1_073_741_824.0
  }

  public var wrongToCorrectLengthRatio: Double? {
    let pairs = telemetry.filter { $0.meanCorrectLength > 0 && $0.meanIncorrectLength > 0 }
    guard !pairs.isEmpty else { return nil }
    let avgCorrect = pairs.map(\.meanCorrectLength).reduce(0, +) / Double(pairs.count)
    let avgWrong = pairs.map(\.meanIncorrectLength).reduce(0, +) / Double(pairs.count)
    guard avgCorrect > 0 else { return nil }
    return avgWrong / avgCorrect
  }

  public var accentRGB: RGBAColor {
    switch algorithm {
    case .grpo: DesignTokens.Palette.slateText
    case .drGRPO: DesignTokens.Palette.positiveAmber
    case .dapo: DesignTokens.Palette.verifiedTeal
    }
  }
}
