import Foundation
import MicroRLVRCore
import Testing

struct Phase4StateTests {
  @Test @MainActor func `Session store tracks active step, rollout selection, and recipe lock state`() {
    let store = RLVRSessionStore()
    let doc = MicroRLVRExperimentDocument()
    store.attach(document: doc)

    #expect(!store.runState.isActive)
    store.setRunState(.running)
    #expect(store.runState.isActive)
    store.setRunState(.paused)
    #expect(store.runState.isActive)

    let step0 = StepTelemetry(
      step: 0,
      timestampISO8601: "2026-12-20T12:00:00Z",
      loss: 0.4,
      meanReward: 0.5,
      passRate: 0.5,
      klDivergence: 0.01,
      meanEntropy: 1.2,
      clipFraction: 0.02,
      meanCorrectLength: 60,
      meanIncorrectLength: 75,
      zeroAdvantageSkipped: 0,
      peakMemoryBytes: 4_000_000_000,
      tokensPerSec: 25.0
    )
    let sample0 = RolloutSnapshot(
      id: "s0-p0-g0",
      step: 0,
      promptID: "math-001",
      prompt: "Solve 2+2",
      domain: .math,
      completion: "\\boxed{4}",
      reward: 1.0,
      formatReward: 0.1,
      advantage: 0.5,
      tokenCount: 3,
      verifierPassed: true,
      verifierLatencyMs: 1.1,
      tokenIDs: [10, 11, 12],
      tokenLogprobs: [-0.2, -0.1, -0.05],
      tokenEntropies: [0.5, 0.3, 0.1],
      tokenAdvantages: [0.5, 0.5, 0.5]
    )
    let sample1 = RolloutSnapshot(
      id: "s0-p0-g1",
      step: 0,
      promptID: "math-001",
      prompt: "Solve 2+2",
      domain: .math,
      completion: "\\boxed{5}",
      reward: 0.0,
      formatReward: 0.1,
      advantage: -0.5,
      tokenCount: 3,
      verifierPassed: false,
      verifierLatencyMs: 1.2,
      failureReason: "wrong_answer",
      verifierTrace: "Expected '4', got '5'.",
      tokenIDs: [10, 11, 13],
      tokenLogprobs: [-0.2, -0.1, -0.9],
      tokenEntropies: [0.5, 0.3, 1.2],
      tokenAdvantages: [-0.5, -0.5, -0.5]
    )

    store.applyBatch(events: [.step(telemetry: step0, rollouts: [sample0, sample1])])
    #expect(store.displayedStep == 0)
    #expect(store.rollouts(forStep: 0).count == 2)
    #expect(store.selectedRollout()?.id == "s0-p0-g0")

    store.selectedRolloutID = "s0-p0-g1"
    #expect(store.selectedRollout()?.failureReason == "wrong_answer")
    #expect(store.selectedRollout()?.prompt == "Solve 2+2")

    store.setRunState(.completed)
    #expect(!store.runState.isActive)
    #expect(doc.rollouts.count == 2)
  }

  @Test func `Decodes legacy recipe JSON missing optional Phase 4 fields`() throws {
    let legacyJSON = """
    {
      "modelID": "Qwen/Qwen2.5-1.5B-Instruct",
      "algorithm": "dr_grpo",
      "verifierOrder": ["math", "sqlite", "python"],
      "groupSize": 8,
      "maxCompletionTokens": 512,
      "learningRate": 0.000005,
      "klCoefficient": 0.04,
      "clipLow": 0.2,
      "clipHigh": 0.2,
      "dynamicSampling": false,
      "tokenLevelLoss": false,
      "formatRewardWeight": 0.1,
      "verifierTimeoutSeconds": 2.0,
      "loraRank": 16,
      "loraAlpha": 32.0,
      "seed": 42,
      "totalSteps": 120
    }
    """
    let decoded = try JSONDecoder().decode(RLVRRecipe.self, from: Data(legacyJSON.utf8))
    #expect(decoded.datasetPath == nil)
    #expect(decoded.loraNumLayers == 8)
    #expect(decoded.activeDomain == .math)
  }

  @Test func `Resolves rlvr_engine source path from workspace`() {
    let resolved = ProbeSettings.resolveEngineSrcPath()
    #expect(resolved != nil)
    #expect(resolved?.hasSuffix("rlvr_engine/src") == true)
  }

  @Test @MainActor func `Replays 1000 telemetry steps into session store rapidly without drops`() {
    let store = RLVRSessionStore()
    var events: [TelemetryEvent] = []
    events.reserveCapacity(1000)
    for step in 0..<1000 {
      let tel = StepTelemetry(
        step: step,
        timestampISO8601: "2026-12-20T12:00:00Z",
        loss: 0.3,
        meanReward: 0.5,
        passRate: 0.5,
        klDivergence: 0.015,
        meanEntropy: 1.0,
        clipFraction: 0.03,
        meanCorrectLength: 60,
        meanIncorrectLength: 65,
        zeroAdvantageSkipped: 0,
        peakMemoryBytes: 4_500_000_000,
        tokensPerSec: 25.0
      )
      events.append(.step(telemetry: tel, rollouts: []))
    }

    let start = ContinuousClock.now
    for chunkStart in stride(from: 0, to: 1000, by: 32) {
      let end = min(1000, chunkStart + 32)
      store.applyBatch(events: Array(events[chunkStart..<end]))
    }
    let elapsed = ContinuousClock.now - start

    #expect(store.telemetry.count == 1000)
    #expect(store.droppedLineCount == 0)
    #expect(elapsed < .seconds(2))
  }
}
