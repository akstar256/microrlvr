import Foundation
import MicroRLVRCore
import Testing

struct Phase5And6Tests {
  @Test func `Round-trips AblationRun and EvalComparisonReport inside .microrlvr package`() throws {
    let fm = FileManager.default
    let pkgURL = fm.temporaryDirectory.appending(path: "ablation-\(UUID().uuidString).microrlvr")
    defer { try? fm.removeItem(at: pkgURL) }

    let fixedDate = Date(timeIntervalSince1970: 1_760_000_000)
    let evalReport = EvalComparisonReport(
      modelID: "Qwen/Qwen2.5-1.5B-Instruct",
      adapterPath: "/tmp/adapter",
      domain: "math",
      split: "eval",
      nSamples: 4,
      kValues: [1, 4],
      base: EvalSplitMetrics(passAtK: ["1": 0.25, "4": 0.50], meanCompletionLength: 112.0, tokensPerSec: 26.0, totalProblems: 10),
      postRL: EvalSplitMetrics(passAtK: ["1": 0.45, "4": 0.70], meanCompletionLength: 96.0, tokensPerSec: 28.0, totalProblems: 10),
      flips: [EvalProblemFlip(id: "math-007", improved: true, basePassed: 0, postRLPassed: 2)]
    )
    let run = AblationRun(
      id: UUID(),
      name: "Dr. GRPO #1",
      createdAt: fixedDate,
      algorithm: .drGRPO,
      modelID: "Qwen/Qwen2.5-1.5B-Instruct",
      domain: .math,
      recipe: RLVRRecipe(algorithm: .drGRPO),
      telemetry: [
        StepTelemetry(
          step: 0,
          timestampISO8601: "2026-12-20T12:00:00Z",
          loss: 0.31,
          meanReward: 0.40,
          passRate: 0.40,
          klDivergence: 0.012,
          meanEntropy: 1.05,
          clipFraction: 0.03,
          meanCorrectLength: 90,
          meanIncorrectLength: 95,
          zeroAdvantageSkipped: 0,
          peakMemoryBytes: 4_800_000_000,
          tokensPerSec: 24.5
        )
      ],
      alerts: [],
      checkpointPath: "/tmp/adapter/adapters.safetensors",
      evalReport: evalReport
    )

    let original = ExperimentPackageSnapshot(
      manifest: ExperimentManifest(name: "Ablation Test", createdAt: fixedDate, updatedAt: fixedDate),
      recipe: RLVRRecipe(algorithm: .drGRPO),
      savedRuns: [run]
    )

    let wrapper = try ExperimentPackageCoder.encode(snapshot: original)
    try wrapper.write(to: pkgURL, options: .atomic, originalContentsURL: nil)
    #expect(fm.fileExists(atPath: pkgURL.appending(path: ExperimentPackageCoder.ablationRunsFilename).path(percentEncoded: false)))

    let readWrapper = try FileWrapper(url: pkgURL, options: .immediate)
    let decoded = try ExperimentPackageCoder.decode(from: readWrapper)
    #expect(decoded.savedRuns == [run])
    #expect(decoded.savedRuns.first?.evalReport?.flips.first?.id == "math-007")
  }

  @Test func `Generates Markdown, CSV, and JSON benchmark report bundle`() throws {
    let fm = FileManager.default
    let outDir = fm.temporaryDirectory.appending(path: "microrlvr-report-\(UUID().uuidString)")
    defer { try? fm.removeItem(at: outDir) }

    let run = AblationRun(
      name: "DAPO, Math",
      algorithm: .dapo,
      modelID: "Qwen/Qwen2.5-1.5B-Instruct",
      domain: .math,
      recipe: RLVRRecipe(algorithm: .dapo, dynamicSampling: true, tokenLevelLoss: true),
      telemetry: [
        StepTelemetry(
          step: 0,
          timestampISO8601: "2026-12-20T12:00:00Z",
          loss: 0.25,
          meanReward: 0.55,
          passRate: 0.50,
          klDivergence: 0.018,
          meanEntropy: 0.98,
          clipFraction: 0.04,
          meanCorrectLength: 88,
          meanIncorrectLength: 92,
          zeroAdvantageSkipped: 1,
          peakMemoryBytes: 5_000_000_000,
          tokensPerSec: 25.0
        )
      ]
    )

    let bundle = try BenchmarkReportExporter.generate(
      experimentName: "v1.0 Study",
      recipe: RLVRRecipe(algorithm: .dapo),
      runs: [run]
    )
    try bundle.write(to: outDir)

    #expect(bundle.markdown.contains("# MicroRLVR Benchmark Report — v1.0 Study"))
    #expect(bundle.markdown.contains("DAPO"))
    #expect(bundle.csv.contains("\"DAPO, Math\",dapo,0"))
    #expect(bundle.summaryJSON.contains("\"experimentName\" : \"v1.0 Study\""))
    #expect(fm.fileExists(atPath: outDir.appending(path: "report.md").path(percentEncoded: false)))
    #expect(fm.fileExists(atPath: outDir.appending(path: "telemetry.csv").path(percentEncoded: false)))
    #expect(fm.fileExists(atPath: outDir.appending(path: "ablation_summary.json").path(percentEncoded: false)))
  }

  @Test func `Decodes Python eval CLI JSON payload`() throws {
    let json = """
    {
      "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
      "adapter_path": "/tmp/a",
      "domain": "math",
      "split": "eval",
      "n_samples": 4,
      "k_values": [1, 4],
      "base": {
        "pass_at_k": {"1": 0.25, "4": 0.5},
        "mean_completion_length": 110.0,
        "tokens_per_sec": 24.0,
        "total_problems": 2,
        "problem_results": []
      },
      "post_rl": {
        "pass_at_k": {"1": 0.5, "4": 0.75},
        "mean_completion_length": 95.0,
        "tokens_per_sec": 25.0,
        "total_problems": 2,
        "problem_results": [
          {"id": "math-001", "passed_count": 2, "n_samples": 4, "pass_at_k": {"1": 0.5, "4": 1.0}, "failure_reasons": [], "mean_tokens": 90.0}
        ]
      },
      "flips": [{"id": "math-001", "improved": true, "base_passed": 0, "post_rl_passed": 2}]
    }
    """
    let report = try JSONDecoder().decode(EvalComparisonReport.self, from: Data(json.utf8))
    #expect(report.base?.passAt1 == 0.25)
    #expect(report.postRL.passAt4 == 0.75)
    #expect(report.flips.count == 1)
  }
}
