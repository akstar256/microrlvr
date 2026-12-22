import Foundation
import MicroRLVRCore
import Testing

struct FailureModeAnalyzerTests {
  private let analyzer = FailureModeAnalyzer()

  @Test func `Detects entropy collapse when entropy drops over 60 percent and pass rate stalls`() {
    let steps: [StepTelemetry] = [
      StepTelemetry(step: 0, timestampISO8601: "", loss: 0.5, meanReward: 0.25, passRate: 0.25, klDivergence: 0.01, meanEntropy: 1.50, clipFraction: 0.02, meanCorrectLength: 100, meanIncorrectLength: 110, zeroAdvantageSkipped: 0, peakMemoryBytes: 0),
      StepTelemetry(step: 1, timestampISO8601: "", loss: 0.45, meanReward: 0.25, passRate: 0.25, klDivergence: 0.03, meanEntropy: 0.90, clipFraction: 0.04, meanCorrectLength: 100, meanIncorrectLength: 108, zeroAdvantageSkipped: 0, peakMemoryBytes: 0),
      StepTelemetry(step: 2, timestampISO8601: "", loss: 0.42, meanReward: 0.25, passRate: 0.25, klDivergence: 0.05, meanEntropy: 0.55, clipFraction: 0.06, meanCorrectLength: 98, meanIncorrectLength: 105, zeroAdvantageSkipped: 0, peakMemoryBytes: 0),
      StepTelemetry(step: 3, timestampISO8601: "", loss: 0.40, meanReward: 0.25, passRate: 0.25, klDivergence: 0.08, meanEntropy: 0.45, clipFraction: 0.08, meanCorrectLength: 95, meanIncorrectLength: 100, zeroAdvantageSkipped: 0, peakMemoryBytes: 0),
    ]

    let alerts = analyzer.analyze(telemetry: steps, rollouts: [])
    #expect(alerts.contains { $0.kind == .entropyCollapse })
  }

  @Test func `Detects wrong-answer length inflation bias`() {
    let steps: [StepTelemetry] = [
      StepTelemetry(step: 0, timestampISO8601: "", loss: 0.4, meanReward: 0.25, passRate: 0.25, klDivergence: 0.01, meanEntropy: 1.2, clipFraction: 0.01, meanCorrectLength: 100, meanIncorrectLength: 180, zeroAdvantageSkipped: 0, peakMemoryBytes: 0),
      StepTelemetry(step: 1, timestampISO8601: "", loss: 0.4, meanReward: 0.25, passRate: 0.25, klDivergence: 0.01, meanEntropy: 1.2, clipFraction: 0.01, meanCorrectLength: 100, meanIncorrectLength: 210, zeroAdvantageSkipped: 0, peakMemoryBytes: 0),
      StepTelemetry(step: 2, timestampISO8601: "", loss: 0.4, meanReward: 0.25, passRate: 0.25, klDivergence: 0.01, meanEntropy: 1.2, clipFraction: 0.01, meanCorrectLength: 100, meanIncorrectLength: 230, zeroAdvantageSkipped: 0, peakMemoryBytes: 0),
    ]

    let alerts = analyzer.analyze(telemetry: steps, rollouts: [])
    let alert = alerts.first { $0.kind == .lengthBiasDivergence }
    #expect(alert != nil)
    #expect(alert?.severity == .critical)
    #expect(alert?.detail.contains("Consider switching from Vanilla GRPO to Dr. GRPO.") == true)

    let drAlerts = analyzer.analyze(telemetry: steps, rollouts: [], algorithm: .drGRPO)
    let drAlert = drAlerts.first { $0.kind == .lengthBiasDivergence }
    #expect(drAlert?.detail.contains("Consider raising Max Tokens (L) to reduce truncations or enabling Token-Level Loss.") == true)
    #expect(drAlert?.detail.contains("Vanilla GRPO") == false)

    let dapoAlerts = analyzer.analyze(telemetry: steps, rollouts: [], algorithm: .dapo)
    let dapoAlert = dapoAlerts.first { $0.kind == .lengthBiasDivergence }
    #expect(dapoAlert?.detail.contains("Consider raising Max Tokens (L) to reduce truncations or enabling Token-Level Loss.") == true)

    let drWithTokenLoss = analyzer.analyze(telemetry: steps, rollouts: [], algorithm: .drGRPO, tokenLevelLoss: true)
      .first { $0.kind == .lengthBiasDivergence }
    #expect(drWithTokenLoss?.detail.contains("Consider raising Max Tokens (L) to reduce truncations or lowering Learning Rate.") == true)
    #expect(drWithTokenLoss?.detail.contains("enabling Token-Level Loss") == false)

    let dapoWithTokenLoss = analyzer.analyze(telemetry: steps, rollouts: [], algorithm: .dapo, tokenLevelLoss: true)
      .first { $0.kind == .lengthBiasDivergence }
    #expect(dapoWithTokenLoss?.detail.contains("Consider raising Max Tokens (L) to reduce truncations or lowering Learning Rate.") == true)
    #expect(dapoWithTokenLoss?.detail.contains("enabling Token-Level Loss") == false)
  }

  @Test @MainActor func `Session store passes attached document algorithm and tokenLevelLoss to FailureModeAnalyzer`() {
    let doc = MicroRLVRExperimentDocument(
      snapshot: ExperimentPackageSnapshot(
        manifest: ExperimentManifest(name: "DrGRPO Diag"),
        recipe: RLVRRecipe(algorithm: .drGRPO, tokenLevelLoss: false)
      )
    )
    let store = RLVRSessionStore()
    store.attach(document: doc)
    let step = StepTelemetry(
      step: 0,
      timestampISO8601: "2026-12-21T07:00:00Z",
      loss: 0.4,
      meanReward: 0.25,
      passRate: 0.25,
      klDivergence: 0.01,
      meanEntropy: 1.2,
      clipFraction: 0.01,
      meanCorrectLength: 100,
      meanIncorrectLength: 230,
      zeroAdvantageSkipped: 0,
      peakMemoryBytes: 0
    )
    store.applyBatch(events: [.step(telemetry: step, rollouts: [])])
    let alertOff = store.alerts.first { $0.kind == .lengthBiasDivergence }
    #expect(alertOff?.detail.contains("Consider raising Max Tokens (L) to reduce truncations or enabling Token-Level Loss.") == true)

    doc.recipe.tokenLevelLoss = true
    store.applyBatch(events: [.step(telemetry: step, rollouts: [])])
    let alertOn = store.alerts.first { $0.kind == .lengthBiasDivergence }
    #expect(alertOn?.detail.contains("Consider raising Max Tokens (L) to reduce truncations or lowering Learning Rate.") == true)
  }

  @Test func `Detects zero-advantage starvation over consecutive steps`() {
    let steps: [StepTelemetry] = (0..<4).map { idx in
      StepTelemetry(step: idx, timestampISO8601: "", loss: 0.0, meanReward: 0.0, passRate: 0.0, klDivergence: 0.0, meanEntropy: 1.2, clipFraction: 0.0, meanCorrectLength: 0, meanIncorrectLength: 90, zeroAdvantageSkipped: 1, peakMemoryBytes: 0)
    }

    let alerts = analyzer.analyze(telemetry: steps, rollouts: [])
    #expect(alerts.contains { $0.kind == .zeroAdvantageStarvation })
  }

  @Test func `Detects format reward hacking and degenerate n-gram repetition`() {
    let formatHackingSteps: [StepTelemetry] = [
      StepTelemetry(step: 0, timestampISO8601: "", loss: 0.4, meanReward: 0.02, meanFormatReward: 0.01, passRate: 0.20, klDivergence: 0.01, meanEntropy: 1.2, clipFraction: 0.01, meanCorrectLength: 90, meanIncorrectLength: 90, zeroAdvantageSkipped: 0, peakMemoryBytes: 0),
      StepTelemetry(step: 1, timestampISO8601: "", loss: 0.4, meanReward: 0.03, meanFormatReward: 0.02, passRate: 0.20, klDivergence: 0.01, meanEntropy: 1.2, clipFraction: 0.01, meanCorrectLength: 90, meanIncorrectLength: 90, zeroAdvantageSkipped: 0, peakMemoryBytes: 0),
      StepTelemetry(step: 2, timestampISO8601: "", loss: 0.4, meanReward: 0.09, meanFormatReward: 0.09, passRate: 0.20, klDivergence: 0.02, meanEntropy: 1.1, clipFraction: 0.02, meanCorrectLength: 90, meanIncorrectLength: 90, zeroAdvantageSkipped: 0, peakMemoryBytes: 0),
      StepTelemetry(step: 3, timestampISO8601: "", loss: 0.4, meanReward: 0.10, meanFormatReward: 0.10, passRate: 0.20, klDivergence: 0.02, meanEntropy: 1.1, clipFraction: 0.02, meanCorrectLength: 90, meanIncorrectLength: 90, zeroAdvantageSkipped: 0, peakMemoryBytes: 0),
    ]
    let fmtAlerts = analyzer.analyze(telemetry: formatHackingSteps, rollouts: [])
    #expect(fmtAlerts.contains { $0.kind == .rewardHacking })

    let loopedText = Array(repeating: "let us think again carefully", count: 10).joined(separator: " ")
    let rollout = RolloutSnapshot(
      id: "loop-0",
      step: 1,
      promptID: "math-001",
      domain: .math,
      completion: loopedText,
      reward: 0.0,
      formatReward: 0.0,
      advantage: -0.5,
      tokenCount: 50,
      verifierPassed: false,
      verifierLatencyMs: 2.0
    )
    let repAlerts = analyzer.analyze(telemetry: [], rollouts: [rollout])
    #expect(repAlerts.contains { $0.kind == .rewardHacking })
    #expect(FailureModeAnalyzer.ngramRepetitionRatio(in: loopedText) > 0.7)
  }

  @Test func `Does not fire false alerts on healthy training trajectory`() {
    let steps: [StepTelemetry] = [
      StepTelemetry(step: 0, timestampISO8601: "", loss: 0.50, meanReward: 0.25, meanFormatReward: 0.08, passRate: 0.25, klDivergence: 0.005, meanEntropy: 1.30, clipFraction: 0.02, meanCorrectLength: 110, meanIncorrectLength: 118, zeroAdvantageSkipped: 0, peakMemoryBytes: 0),
      StepTelemetry(step: 1, timestampISO8601: "", loss: 0.42, meanReward: 0.35, meanFormatReward: 0.09, passRate: 0.35, klDivergence: 0.012, meanEntropy: 1.18, clipFraction: 0.03, meanCorrectLength: 108, meanIncorrectLength: 115, zeroAdvantageSkipped: 0, peakMemoryBytes: 0),
      StepTelemetry(step: 2, timestampISO8601: "", loss: 0.36, meanReward: 0.48, meanFormatReward: 0.10, passRate: 0.48, klDivergence: 0.020, meanEntropy: 1.05, clipFraction: 0.04, meanCorrectLength: 105, meanIncorrectLength: 110, zeroAdvantageSkipped: 0, peakMemoryBytes: 0),
      StepTelemetry(step: 3, timestampISO8601: "", loss: 0.31, meanReward: 0.60, meanFormatReward: 0.10, passRate: 0.60, klDivergence: 0.028, meanEntropy: 0.96, clipFraction: 0.05, meanCorrectLength: 102, meanIncorrectLength: 106, zeroAdvantageSkipped: 0, peakMemoryBytes: 0),
    ]
    let alerts = analyzer.analyze(telemetry: steps, rollouts: [])
    #expect(alerts.isEmpty)
  }
}
