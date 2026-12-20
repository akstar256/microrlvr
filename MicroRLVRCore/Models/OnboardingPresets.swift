import Foundation

public struct OnboardingStarterPreset: Identifiable, Equatable, Sendable {
  public let id: String
  public let title: String
  public let tagline: String
  public let preferredModelID: String
  public let prefersDefaultWhenMissing: Bool
  public let algorithm: AlgorithmVariant
  public let groupSize: Int
  public let maxCompletionTokens: Int
  public let totalSteps: Int
  public let primaryDomain: VerifierDomain
  public let clipLow: Double
  public let clipHigh: Double
  public let dynamicSampling: Bool
  public let tokenLevelLoss: Bool
  public let systemImage: String

  public init(
    id: String,
    title: String,
    tagline: String,
    preferredModelID: String,
    prefersDefaultWhenMissing: Bool,
    algorithm: AlgorithmVariant,
    groupSize: Int,
    maxCompletionTokens: Int,
    totalSteps: Int,
    primaryDomain: VerifierDomain,
    clipLow: Double,
    clipHigh: Double,
    dynamicSampling: Bool,
    tokenLevelLoss: Bool,
    systemImage: String
  ) {
    self.id = id
    self.title = title
    self.tagline = tagline
    self.preferredModelID = preferredModelID
    self.prefersDefaultWhenMissing = prefersDefaultWhenMissing
    self.algorithm = algorithm
    self.groupSize = groupSize
    self.maxCompletionTokens = maxCompletionTokens
    self.totalSteps = totalSteps
    self.primaryDomain = primaryDomain
    self.clipLow = clipLow
    self.clipHigh = clipHigh
    self.dynamicSampling = dynamicSampling
    self.tokenLevelLoss = tokenLevelLoss
    self.systemImage = systemImage
  }

  public static let fastSmokeTest = OnboardingStarterPreset(
    id: "fast_smoke",
    title: "Fast Smoke Test",
    tagline: "First verified pass & live Metal field in ~20 seconds.",
    preferredModelID: RLVRRecipe.defaultStarterModelID,
    prefersDefaultWhenMissing: false,
    algorithm: .drGRPO,
    groupSize: 4,
    maxCompletionTokens: 256,
    totalSteps: 5,
    primaryDomain: .math,
    clipLow: 0.20,
    clipHigh: 0.20,
    dynamicSampling: false,
    tokenLevelLoss: false,
    systemImage: "bolt.fill"
  )

  public static let reasoningModelLab = OnboardingStarterPreset(
    id: "reasoning_lab",
    title: "Reasoning Model Lab",
    tagline: "Inspect <think> traces and token entropy transitions.",
    preferredModelID: "Qwen/Qwen3-0.6B",
    prefersDefaultWhenMissing: true,
    algorithm: .drGRPO,
    groupSize: 4,
    maxCompletionTokens: 512,
    totalSteps: 10,
    primaryDomain: .math,
    clipLow: 0.20,
    clipHigh: 0.20,
    dynamicSampling: false,
    tokenLevelLoss: false,
    systemImage: "text.alignleft"
  )

  public static let dapoCodeAndSQL = OnboardingStarterPreset(
    id: "dapo_code_sql",
    title: "DAPO Code & SQL Ablation",
    tagline: "Compare zero-variance skipping and clip-higher dynamics.",
    preferredModelID: RLVRRecipe.defaultStarterModelID,
    prefersDefaultWhenMissing: false,
    algorithm: .dapo,
    groupSize: 4,
    maxCompletionTokens: 256,
    totalSteps: 15,
    primaryDomain: .python,
    clipLow: 0.20,
    clipHigh: 0.28,
    dynamicSampling: true,
    tokenLevelLoss: true,
    systemImage: "chevron.left.forwardslash.chevron.right"
  )

  public static let all: [OnboardingStarterPreset] = [
    .fastSmokeTest,
    .reasoningModelLab,
    .dapoCodeAndSQL,
  ]

  public func resolvedModelID(
    cachedModels: [CachedModelInfo],
    defaultModelID: String = RLVRRecipe.defaultStarterModelID
  ) -> String {
    if cachedModels.contains(where: { $0.modelID == preferredModelID }) {
      return preferredModelID
    }
    if prefersDefaultWhenMissing {
      if cachedModels.contains(where: { $0.modelID == defaultModelID }) || cachedModels.isEmpty {
        return defaultModelID
      }
      return cachedModels.first?.modelID ?? defaultModelID
    }
    return cachedModels.first?.modelID ?? defaultModelID
  }

  public func apply(
    to recipe: inout RLVRRecipe,
    cachedModels: [CachedModelInfo],
    defaultModelID: String = RLVRRecipe.defaultStarterModelID
  ) {
    recipe.modelID = resolvedModelID(cachedModels: cachedModels, defaultModelID: defaultModelID)
    recipe.algorithm = algorithm
    recipe.groupSize = groupSize
    recipe.maxCompletionTokens = maxCompletionTokens
    recipe.totalSteps = totalSteps
    recipe.clipLow = clipLow
    recipe.clipHigh = clipHigh
    recipe.dynamicSampling = dynamicSampling
    recipe.tokenLevelLoss = tokenLevelLoss
    recipe.datasetPath = nil

    var ordered = recipe.verifierOrder.filter { $0 != primaryDomain }
    for domain in VerifierDomain.allCases where domain != primaryDomain && !ordered.contains(domain) {
      ordered.append(domain)
    }
    recipe.verifierOrder = [primaryDomain] + ordered
  }
}
