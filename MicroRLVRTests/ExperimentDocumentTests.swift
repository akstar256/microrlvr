import Foundation
import MicroRLVRCore
import Testing
import UniformTypeIdentifiers

struct ExperimentDocumentTests {
  @Test func `Package UTType conforms to package root`() {
    #expect(UTType.microRLVRExperiment.identifier == "com.microrlvr.experiment")
    #expect(UTType.microRLVRExperiment.conforms(to: .package))
  }

  @Test func `Round-trips .microrlvr package directory on disk`() throws {
    let fm = FileManager.default
    let packageURL = fm.temporaryDirectory.appending(path: "test-\(UUID().uuidString).microrlvr")
    defer { try? fm.removeItem(at: packageURL) }

    let fixedDate = Date(timeIntervalSince1970: 1_760_000_000)
    let original = ExperimentPackageSnapshot(
      manifest: ExperimentManifest(
        schemaVersion: 1,
        experimentID: UUID(),
        name: "Dr. GRPO Math Probe",
        createdAt: fixedDate,
        updatedAt: fixedDate,
        notes: "Phase 0 package serialization check",
        adapterPaths: ["adapters/step_0010.safetensors"]
      ),
      recipe: RLVRRecipe(
        modelID: "Qwen/Qwen2.5-1.5B-Instruct",
        algorithm: .dapo,
        verifierOrder: [.sqlite, .math, .python],
        groupSize: 8,
        maxCompletionTokens: 512,
        learningRate: 5e-6,
        klCoefficient: 0.04,
        clipLow: 0.20,
        clipHigh: 0.28,
        dynamicSampling: true,
        tokenLevelLoss: true
      ),
      telemetry: [
        StepTelemetry(
          step: 0,
          timestampISO8601: "2026-12-20T10:00:00Z",
          loss: 0.42,
          meanReward: 0.25,
          passRate: 0.25,
          klDivergence: 0.001,
          meanEntropy: 1.38,
          clipFraction: 0.02,
          meanCorrectLength: 182.0,
          meanIncorrectLength: 210.5,
          zeroAdvantageSkipped: 2,
          peakMemoryBytes: 6_442_450_944
        ),
        StepTelemetry(
          step: 1,
          timestampISO8601: "2026-12-20T10:00:04Z",
          loss: 0.39,
          meanReward: 0.375,
          passRate: 0.375,
          klDivergence: 0.004,
          meanEntropy: 1.31,
          clipFraction: 0.05,
          meanCorrectLength: 190.0,
          meanIncorrectLength: 195.0,
          zeroAdvantageSkipped: 1,
          peakMemoryBytes: 6_542_450_944
        ),
      ],
      rollouts: [
        RolloutSnapshot(
          id: "s1-p0-g0",
          step: 1,
          promptID: "math-001",
          domain: .math,
          completion: "\\boxed{42}",
          reward: 1.0,
          formatReward: 0.1,
          advantage: 0.625,
          tokenCount: 12,
          verifierPassed: true,
          verifierLatencyMs: 14.2,
          verifierTrace: nil
        )
      ],
      alerts: [
        DiagnosticAlert(
          kind: .klSpike,
          severity: .warning,
          step: 1,
          title: "KL drift check",
          detail: "Synthetic round-trip alert fixture"
        )
      ]
    )

    let writtenWrapper = try ExperimentPackageCoder.encode(snapshot: original)
    try writtenWrapper.write(to: packageURL, options: .atomic, originalContentsURL: nil)

    #expect(fm.fileExists(atPath: packageURL.appending(path: ExperimentPackageCoder.manifestFilename).path(percentEncoded: false)))
    #expect(fm.fileExists(atPath: packageURL.appending(path: ExperimentPackageCoder.recipeFilename).path(percentEncoded: false)))
    #expect(fm.fileExists(atPath: packageURL.appending(path: ExperimentPackageCoder.telemetryFilename).path(percentEncoded: false)))
    #expect(fm.fileExists(atPath: packageURL.appending(path: ExperimentPackageCoder.rolloutsFilename).path(percentEncoded: false)))
    #expect(fm.fileExists(atPath: packageURL.appending(path: ExperimentPackageCoder.alertsFilename).path(percentEncoded: false)))
    #expect(fm.fileExists(atPath: packageURL.appending(path: ExperimentPackageCoder.adaptersDirectoryName).path(percentEncoded: false)))

    let readWrapper = try FileWrapper(url: packageURL, options: .immediate)
    let decoded = try ExperimentPackageCoder.decode(from: readWrapper)
    #expect(decoded == original)
  }

  @Test func `Rejects corrupt package missing manifest`() {
    let emptyDir = FileWrapper(directoryWithFileWrappers: [:])
    #expect(throws: CocoaError.self) {
      _ = try ExperimentPackageCoder.decode(from: emptyDir)
    }
  }

  @Test @MainActor func `Document snapshot and apply round-trip cleanly`() async throws {
    let sourceDoc = MicroRLVRExperimentDocument(
      snapshot: ExperimentPackageSnapshot(
        manifest: ExperimentManifest(name: "Snapshot Check"),
        recipe: RLVRRecipe(algorithm: .grpo, groupSize: 6)
      )
    )
    let snapshot = try await sourceDoc.snapshot(contentType: .microRLVRExperiment)
    let targetDoc = MicroRLVRExperimentDocument()
    try await targetDoc.apply(snapshot: snapshot, previous: nil)

    #expect(targetDoc.manifest.name == "Snapshot Check")
    #expect(targetDoc.recipe.algorithm == .grpo)
    #expect(targetDoc.recipe.groupSize == 6)
  }
}
