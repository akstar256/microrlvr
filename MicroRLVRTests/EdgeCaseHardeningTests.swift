import Foundation
import Metal
import MicroRLVRCore
import MicroRLVRMetal
import Testing

struct EdgeCaseHardeningTests {
  @Test func `EngineRunner resolveAdapterDirectory handles directories with or without trailing slash and files`() throws {
    let fm = FileManager.default
    let dir = fm.temporaryDirectory.appending(path: "microrlvr-adapter-dir-\(UUID().uuidString)")
    try fm.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: dir) }

    let dirNoSlash = dir.path(percentEncoded: false).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
    let normalizedNoSlash = "/" + dirNoSlash
    let withSlash = normalizedNoSlash + "/"
    let adapterFile = dir.appending(path: "adapters.safetensors")
    try Data("test".utf8).write(to: adapterFile)

    #expect(EngineRunner.resolveAdapterDirectory(normalizedNoSlash) == normalizedNoSlash)
    #expect(EngineRunner.resolveAdapterDirectory(withSlash) == normalizedNoSlash)
    #expect(EngineRunner.resolveAdapterDirectory(adapterFile.path(percentEncoded: false)) == normalizedNoSlash)
  }

  @Test @MainActor func `Zero-advantage starvation ignores DAPO mixed groups and adapts advice when enabled`() {
    let analyzer = FailureModeAnalyzer()

    // 4 steps where Dynamic Sampling retried (zeroAdvantageSkipped > 0) yet succeeded with mixed pass rates.
    let mixedSteps = (0..<4).map { step in
      StepTelemetry(
        step: step,
        timestampISO8601: "",
        loss: 0.2,
        meanReward: 0.5,
        passRate: 0.5,
        klDivergence: 0.01,
        meanEntropy: 1.0,
        clipFraction: 0.02,
        meanCorrectLength: 80,
        meanIncorrectLength: 85,
        zeroAdvantageSkipped: 2,
        peakMemoryBytes: 0
      )
    }
    let mixedAlerts = analyzer.analyze(telemetry: mixedSteps, rollouts: [], algorithm: .dapo, dynamicSampling: true)
    #expect(!mixedAlerts.contains { $0.kind == .zeroAdvantageStarvation })

    // 3 consecutive steps ending in 0% pass rate must fire, with advice tailored to dynamicSampling.
    let starvedSteps = (0..<3).map { step in
      StepTelemetry(
        step: step,
        timestampISO8601: "",
        loss: 0.0,
        meanReward: 0.0,
        passRate: 0.0,
        klDivergence: 0.0,
        meanEntropy: 1.0,
        clipFraction: 0.0,
        meanCorrectLength: 0,
        meanIncorrectLength: 80,
        zeroAdvantageSkipped: 3,
        peakMemoryBytes: 0
      )
    }
    let dapoAlert = analyzer.analyze(telemetry: starvedSteps, rollouts: [], algorithm: .dapo, dynamicSampling: true)
      .first { $0.kind == .zeroAdvantageStarvation }
    #expect(dapoAlert?.detail.contains("raising Group Size (G)") == true)
    #expect(dapoAlert?.detail.contains("Enable DAPO Dynamic Sampling") == false)

    let grpoAlert = analyzer.analyze(telemetry: starvedSteps, rollouts: [], algorithm: .grpo, dynamicSampling: false)
      .first { $0.kind == .zeroAdvantageStarvation }
    #expect(grpoAlert?.detail.contains("Enable DAPO Dynamic Sampling") == true)

    // Session store forwards document.recipe.dynamicSampling.
    let doc = MicroRLVRExperimentDocument(
      snapshot: ExperimentPackageSnapshot(
        manifest: ExperimentManifest(name: "DAPO Test"),
        recipe: RLVRRecipe(algorithm: .dapo, dynamicSampling: true)
      )
    )
    let store = RLVRSessionStore()
    store.attach(document: doc)
    store.applyBatch(events: starvedSteps.map { .step(telemetry: $0, rollouts: []) })
    let forwarded = store.alerts.first { $0.kind == .zeroAdvantageStarvation }
    #expect(forwarded?.detail.contains("raising Group Size (G)") == true)
  }

  @Test func `RecipeInputValidation covers all inspector boundary values and invalid drafts`() {
    #expect(RecipeInputValidation.parseAndClampInt("2", in: RecipeInputValidation.groupSizeRange, fallback: 4) == 2)
    #expect(RecipeInputValidation.parseAndClampInt("32", in: RecipeInputValidation.groupSizeRange, fallback: 4) == 32)
    #expect(RecipeInputValidation.parseAndClampInt("1", in: RecipeInputValidation.groupSizeRange, fallback: 4) == 2)
    #expect(RecipeInputValidation.parseAndClampInt("64", in: RecipeInputValidation.groupSizeRange, fallback: 4) == 32)

    #expect(RecipeInputValidation.parseAndClampMaxTokens("32", fallback: 256) == 32)
    #expect(RecipeInputValidation.parseAndClampMaxTokens("4096", fallback: 256) == 4096)

    #expect(RecipeInputValidation.parseAndClampKLCoefficient("0.000", fallback: 0.04) == 0.0)
    #expect(RecipeInputValidation.parseAndClampKLCoefficient("1.000", fallback: 0.04) == 1.0)
    #expect(RecipeInputValidation.parseAndClampKLCoefficient("-0.5", fallback: 0.04) == 0.0)
    #expect(RecipeInputValidation.parseAndClampKLCoefficient("2.5", fallback: 0.04) == 1.0)
    #expect(RecipeInputValidation.parseKLCoefficient("abc") == nil)
    #expect(RecipeInputValidation.parseKLCoefficient("NaN") == nil)
    #expect(RecipeInputValidation.parseAndClampKLCoefficient("abc", fallback: 0.04) == 0.04)
    #expect(RecipeInputValidation.formatKLCoefficient(0.0) == "0.000")

    #expect(RecipeInputValidation.parseAndClampLearningRate("1e-7", fallback: 5e-6) == 1e-7)
    #expect(RecipeInputValidation.parseAndClampLearningRate("1e-2", fallback: 5e-6) == 1e-2)
    #expect(RecipeInputValidation.parseAndClampInt("1", in: RecipeInputValidation.loraRankRange, fallback: 16) == 2)
    #expect(RecipeInputValidation.parseAndClampInt("128", in: RecipeInputValidation.loraRankRange, fallback: 16) == 128)
    #expect(RecipeInputValidation.parseAndClampInt("1", in: RecipeInputValidation.loraLayersRange, fallback: 8) == 1)
    #expect(RecipeInputValidation.parseAndClampInt("36", in: RecipeInputValidation.loraLayersRange, fallback: 8) == 36)
    #expect(RecipeInputValidation.parseAndClampInt("1", in: RecipeInputValidation.totalStepsRange, fallback: 10) == 1)
    #expect(RecipeInputValidation.parseAndClampInt("5000", in: RecipeInputValidation.totalStepsRange, fallback: 10) == 2000)
  }

  @Test @MainActor func `Orchestrator cleans up temp recipe JSON in temporaryDirectory and never writes beside document`() async throws {
    let fm = FileManager.default
    let docDir = fm.temporaryDirectory.appending(path: "microrlvr-doc-folder-\(UUID().uuidString)")
    try fm.createDirectory(at: docDir, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: docDir) }
    let docURL = docDir.appending(path: "experiment.microrlvr")

    let existingTempRecipes = Set(
      (try? fm.contentsOfDirectory(atPath: fm.temporaryDirectory.path(percentEncoded: false)))?
        .filter { $0.hasPrefix("microrlvr-recipe-") && $0.hasSuffix(".json") } ?? []
    )

    let store = RLVRSessionStore()
    let orchestrator = RLVRProcessOrchestrator(sessionStore: store)
    await #expect(throws: OrchestratorError.self) {
      try await orchestrator.start(
        recipe: RLVRRecipe(),
        documentURL: docURL,
        pythonPath: "/tmp/does-not-exist-\(UUID().uuidString)/python"
      )
    }

    let docFolderEntries = try fm.contentsOfDirectory(atPath: docDir.path(percentEncoded: false))
    #expect(!docFolderEntries.contains { $0.hasPrefix("microrlvr-recipe-") })

    let afterTempRecipes = Set(
      (try? fm.contentsOfDirectory(atPath: fm.temporaryDirectory.path(percentEncoded: false)))?
        .filter { $0.hasPrefix("microrlvr-recipe-") && $0.hasSuffix(".json") } ?? []
    )
    #expect(afterTempRecipes.subtracting(existingTempRecipes).isEmpty)
  }

  @Test @MainActor func `Metal renderers handle G=2, G=32, 4096 tokens, and format-reward variance`() throws {
    // Row geometry fits inside inner height for G=2 and G=32 without clipping.
    let geom2 = RLVRFieldRenderer.rowGeometry(rowCount: 2, viewportHeight: 340)
    #expect(geom2.gap == 10.0)
    #expect(geom2.startY >= 16.0 - 0.01)
    #expect(geom2.startY + geom2.totalHeight <= 324.0 + 0.01)

    let geom32 = RLVRFieldRenderer.rowGeometry(rowCount: 32, viewportHeight: 340)
    #expect(geom32.gap == 3.0)
    #expect(geom32.rowHeight >= 4.0)
    #expect(geom32.startY >= 16.0 - 0.01)
    #expect(geom32.startY + geom32.totalHeight <= 324.0 + 0.01)

    let device = try #require(MetalCapabilities.sharedDevice)
    let fieldRenderer = RLVRFieldRenderer(device: device)

    // Format-reward-only variance must NOT be marked zero-variance.
    let fmtVarSamples = [
      RolloutSnapshot(id: "r0", step: 0, promptID: "m0", domain: .math, completion: "\\boxed{1}", reward: 0.0, formatReward: 0.1, advantage: 0.05, tokenCount: 12, verifierPassed: false, verifierLatencyMs: 1.0),
      RolloutSnapshot(id: "r1", step: 0, promptID: "m0", domain: .math, completion: "nope", reward: 0.0, formatReward: 0.0, advantage: -0.05, tokenCount: 12, verifierPassed: false, verifierLatencyMs: 1.0),
    ]
    fieldRenderer.configure(rollouts: fmtVarSamples, maxTokens: 4096, selectedRolloutID: nil, onHoverIndex: { _ in }, onSelectRollout: { _ in })
    #expect(!fieldRenderer.isZeroVarianceActive)

    // Exact zero-variance group must be marked zero-variance.
    let zeroSamples = [
      RolloutSnapshot(id: "z0", step: 1, promptID: "m0", domain: .math, completion: "a", reward: 0.0, formatReward: 0.0, advantage: 0.0, tokenCount: 10, verifierPassed: false, verifierLatencyMs: 1.0),
      RolloutSnapshot(id: "z1", step: 1, promptID: "m0", domain: .math, completion: "b", reward: 0.0, formatReward: 0.0, advantage: 0.0, tokenCount: 10, verifierPassed: false, verifierLatencyMs: 1.0),
    ]
    fieldRenderer.configure(rollouts: zeroSamples, maxTokens: 4096, selectedRolloutID: nil, onHoverIndex: { _ in }, onSelectRollout: { _ in })
    #expect(fieldRenderer.isZeroVarianceActive)

    // TokenHeatRenderer accepts full 4096-token completions without truncation.
    #expect(TokenHeatRenderer.maxTokens == 4096)
    let tokenRenderer = TokenHeatRenderer(device: device)
    let tokens = (0..<4096).map { i in
      TokenHeatData(advantage: i % 2 == 0 ? 0.5 : -0.5, entropy: 0.8, logprob: -0.4, isTransition: i == 0 ? 1 : 0)
    }
    tokenRenderer.configure(tokens: tokens, hoveredIndex: nil, selectedIndex: 4095, onHoverIndex: { _ in }, onSelectIndex: { _ in })
    #expect(tokenRenderer.tokenCount == 4096)
  }
}
