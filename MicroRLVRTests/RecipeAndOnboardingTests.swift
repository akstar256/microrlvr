import Foundation
import MicroRLVRCore
import Testing

struct RecipeAndOnboardingTests {
  @Test func `Parses and clamps Max Tokens within 32 to 4096`() {
    #expect(RecipeInputValidation.parseAndClampMaxTokens("384", fallback: 256) == 384)
    #expect(RecipeInputValidation.parseAndClampMaxTokens(" 1,536 ", fallback: 256) == 1536)
    #expect(RecipeInputValidation.parseAndClampMaxTokens("12", fallback: 256) == 32)
    #expect(RecipeInputValidation.parseAndClampMaxTokens("99999", fallback: 256) == 4096)
    #expect(RecipeInputValidation.parseAndClampMaxTokens("abc", fallback: 512) == 512)
    #expect(RecipeInputValidation.parseAndClampMaxTokens("", fallback: 768) == 768)
    #expect(RecipeInputValidation.maxTokenPresets == [128, 256, 512, 1024, 2048, 4096])
  }

  @Test func `Parses and clamps scientific and decimal Learning Rate inputs`() {
    #expect(abs(RecipeInputValidation.parseAndClampLearningRate("3e-6", fallback: 5e-6) - 3e-6) < 1e-12)
    #expect(abs(RecipeInputValidation.parseAndClampLearningRate("0.00001", fallback: 5e-6) - 1e-5) < 1e-12)
    #expect(abs(RecipeInputValidation.parseAndClampLearningRate(" 2.5E-5 ", fallback: 5e-6) - 2.5e-5) < 1e-12)
    #expect(RecipeInputValidation.parseAndClampLearningRate("1e-9", fallback: 5e-6) == 1e-7)
    #expect(RecipeInputValidation.parseAndClampLearningRate("0.5", fallback: 5e-6) == 1e-2)
    #expect(RecipeInputValidation.parseAndClampLearningRate("0", fallback: 5e-6) == 5e-6)
    #expect(RecipeInputValidation.parseAndClampLearningRate("-3e-6", fallback: 5e-6) == 5e-6)
    #expect(RecipeInputValidation.parseAndClampLearningRate("NaN", fallback: 5e-6) == 5e-6)
    #expect(RecipeInputValidation.parseAndClampLearningRate("invalid", fallback: 2e-6) == 2e-6)
    #expect(RecipeInputValidation.formatLearningRate(5e-6) == "5.0e-6")
  }

  @Test func `Clamps stepper hyperparameters, KL beta, and computes token budget warning`() {
    #expect(RecipeInputValidation.parseAndClampInt("1", in: RecipeInputValidation.groupSizeRange, fallback: 4) == 2)
    #expect(RecipeInputValidation.parseAndClampInt("16", in: RecipeInputValidation.groupSizeRange, fallback: 4) == 16)
    #expect(RecipeInputValidation.parseAndClampInt("64", in: RecipeInputValidation.groupSizeRange, fallback: 4) == 32)

    #expect(RecipeInputValidation.parseAndClampInt("1", in: RecipeInputValidation.loraRankRange, fallback: 16) == 2)
    #expect(RecipeInputValidation.parseAndClampInt("32", in: RecipeInputValidation.loraRankRange, fallback: 16) == 32)
    #expect(RecipeInputValidation.parseAndClampInt("256", in: RecipeInputValidation.loraRankRange, fallback: 16) == 128)

    #expect(RecipeInputValidation.parseAndClampInt("0", in: RecipeInputValidation.loraLayersRange, fallback: 8) == 1)
    #expect(RecipeInputValidation.parseAndClampInt("12", in: RecipeInputValidation.loraLayersRange, fallback: 8) == 12)
    #expect(RecipeInputValidation.parseAndClampInt("99", in: RecipeInputValidation.loraLayersRange, fallback: 8) == 36)

    #expect(RecipeInputValidation.parseAndClampInt("0", in: RecipeInputValidation.totalStepsRange, fallback: 20) == 1)
    #expect(RecipeInputValidation.parseAndClampInt("250", in: RecipeInputValidation.totalStepsRange, fallback: 20) == 250)
    #expect(RecipeInputValidation.parseAndClampInt("5000", in: RecipeInputValidation.totalStepsRange, fallback: 20) == 2000)

    #expect(RecipeInputValidation.clampKLCoefficient(-0.2) == 0.0)
    #expect(RecipeInputValidation.clampKLCoefficient(2.5) == 1.0)
    #expect(RecipeInputValidation.clampKLCoefficient(.nan) == 0.04)

    #expect(RecipeInputValidation.tokenBudget(groupSize: 8, maxTokens: 512) == 4096)
    #expect(!RecipeInputValidation.isHighMemoryBudget(groupSize: 8, maxTokens: 512))
    #expect(RecipeInputValidation.isHighMemoryBudget(groupSize: 8, maxTokens: 513))
  }

  @Test func `Onboarding starter presets apply recipes and resolve model fallbacks`() {
    let qwen15 = CachedModelInfo(
      modelID: "Qwen/Qwen2.5-1.5B-Instruct",
      localPath: "/models/qwen15",
      sizeBytes: 3_000_000_000,
      isStarterDefault: true
    )
    let qwen06 = CachedModelInfo(
      modelID: "Qwen/Qwen3-0.6B",
      localPath: "/models/qwen06",
      sizeBytes: 1_200_000_000,
      isStarterDefault: false
    )
    let customModel = CachedModelInfo(
      modelID: "org/Custom-1B",
      localPath: "/models/custom",
      sizeBytes: 1_500_000_000,
      isStarterDefault: false
    )

    var recipe = RLVRRecipe(datasetPath: "/tmp/custom.jsonl")
    OnboardingStarterPreset.fastSmokeTest.apply(to: &recipe, cachedModels: [qwen15, qwen06])
    #expect(recipe.modelID == "Qwen/Qwen2.5-1.5B-Instruct")
    #expect(recipe.algorithm == .drGRPO)
    #expect(recipe.groupSize == 4)
    #expect(recipe.maxCompletionTokens == 256)
    #expect(recipe.totalSteps == 5)
    #expect(recipe.activeDomain == .math)
    #expect(recipe.datasetPath == nil)

    OnboardingStarterPreset.reasoningModelLab.apply(to: &recipe, cachedModels: [qwen15, qwen06])
    #expect(recipe.modelID == "Qwen/Qwen3-0.6B")
    #expect(recipe.maxCompletionTokens == 512)
    #expect(recipe.totalSteps == 10)

    // When Qwen3-0.6B is absent, Reasoning Model Lab falls back to default starter model.
    OnboardingStarterPreset.reasoningModelLab.apply(to: &recipe, cachedModels: [qwen15])
    #expect(recipe.modelID == "Qwen/Qwen2.5-1.5B-Instruct")

    // When default model is absent, Fast Smoke and DAPO fall back to first cached model.
    OnboardingStarterPreset.dapoCodeAndSQL.apply(to: &recipe, cachedModels: [customModel])
    #expect(recipe.modelID == "org/Custom-1B")
    #expect(recipe.algorithm == .dapo)
    #expect(recipe.dynamicSampling)
    #expect(recipe.tokenLevelLoss)
    #expect(recipe.clipLow == 0.20)
    #expect(recipe.clipHigh == 0.28)
    #expect(recipe.totalSteps == 15)
    #expect(recipe.activeDomain == .python)
    #expect(recipe.verifierOrder.count == VerifierDomain.allCases.count)
  }

  @Test func `MachMemorySnapshot evaluates nil and explicit kernelPressureLevel 1 2 4 accurately`() {
    let ws: UInt64 = 16 * 1_073_741_824
    let physical: UInt64 = 24 * 1_073_741_824

    func makeSnapshot(allocGiB: UInt64, systemActiveGiB: UInt64 = 4, kernelLevel: Int32?) -> MemorySnapshot {
      MemorySnapshot(
        processFootprintBytes: allocGiB * 1_073_741_824,
        processResidentBytes: allocGiB * 1_073_741_824,
        systemWiredBytes: 4 * 1_073_741_824,
        systemActiveBytes: systemActiveGiB * 1_073_741_824,
        systemCompressedBytes: 0,
        physicalMemoryBytes: physical,
        metalDeviceName: "Apple M5",
        metalAllocatedBytes: allocGiB * 1_073_741_824,
        metalRecommendedWorkingSetBytes: ws,
        hasUnifiedMemory: true,
        kernelPressureLevel: kernelLevel
      )
    }

    // Synthetic kernelPressureLevel == nil
    #expect(makeSnapshot(allocGiB: 2, kernelLevel: nil).pressureLevel == .nominal)
    #expect(makeSnapshot(allocGiB: 11, kernelLevel: nil).pressureLevel == .elevated)
    #expect(makeSnapshot(allocGiB: 14, kernelLevel: nil).pressureLevel == .critical)

    // Explicit kernelPressureLevel = 1 (normal), 2 (warning), 4 (critical)
    #expect(makeSnapshot(allocGiB: 3, kernelLevel: 1).pressureLevel == .nominal)
    #expect(makeSnapshot(allocGiB: 3, kernelLevel: 2).pressureLevel == .elevated)
    #expect(makeSnapshot(allocGiB: 3, kernelLevel: 4).pressureLevel == .critical)

    // High Metal working-set ratio still escalates even when kernel pressure reports normal.
    #expect(makeSnapshot(allocGiB: 12, kernelLevel: 1).pressureLevel == .elevated)
    #expect(makeSnapshot(allocGiB: 15, kernelLevel: 1).pressureLevel == .critical)
  }
}
