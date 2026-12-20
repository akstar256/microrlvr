import Foundation

public struct BenchmarkReportBundle: Equatable, Sendable {
  public let markdown: String
  public let csv: String
  public let summaryJSON: String

  public init(markdown: String, csv: String, summaryJSON: String) {
    self.markdown = markdown
    self.csv = csv
    self.summaryJSON = summaryJSON
  }

  public func write(to directoryURL: URL) throws {
    let fm = FileManager.default
    try fm.createDirectory(at: directoryURL, withIntermediateDirectories: true)
    try Data(markdown.utf8).write(to: directoryURL.appending(path: "report.md"), options: .atomic)
    try Data(csv.utf8).write(to: directoryURL.appending(path: "telemetry.csv"), options: .atomic)
    try Data(summaryJSON.utf8).write(to: directoryURL.appending(path: "ablation_summary.json"), options: .atomic)
  }
}

public enum BenchmarkReportExporter {
  public static func generate(
    experimentName: String,
    recipe: RLVRRecipe,
    runs: [AblationRun],
    activeTelemetry: [StepTelemetry] = [],
    activeAlerts: [DiagnosticAlert] = []
  ) throws -> BenchmarkReportBundle {
    var effectiveRuns = runs
    if effectiveRuns.isEmpty && !activeTelemetry.isEmpty {
      effectiveRuns.append(
        AblationRun(
          name: "Current (\(recipe.algorithm.shortLabel))",
          algorithm: recipe.algorithm,
          modelID: recipe.modelID,
          domain: recipe.activeDomain,
          recipe: recipe,
          telemetry: activeTelemetry,
          alerts: activeAlerts
        )
      )
    }

    let markdown = buildMarkdown(
      experimentName: experimentName,
      recipe: recipe,
      runs: effectiveRuns
    )
    let csv = buildCSV(runs: effectiveRuns)

    let summaryPayload = SummaryPayload(
      experimentName: experimentName,
      generatedAt: ISO8601DateFormatter().string(from: Date()),
      recipe: recipe,
      runs: effectiveRuns.map { run in
        RunSummary(
          id: run.id.uuidString,
          name: run.name,
          algorithm: run.algorithm.rawValue,
          modelID: run.modelID,
          domain: run.domain.rawValue,
          steps: run.telemetry.count,
          finalReward: run.finalReward,
          finalPassRate: run.finalPassRate,
          finalKL: run.finalKL,
          finalEntropy: run.finalEntropy,
          peakMemoryGiB: run.peakMemoryGiB,
          wrongToCorrectLengthRatio: run.wrongToCorrectLengthRatio,
          alertCount: run.alerts.count,
          evalReport: run.evalReport
        )
      }
    )

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let jsonData = try encoder.encode(summaryPayload)
    let jsonString = String(decoding: jsonData, as: UTF8.self) + "\n"

    return BenchmarkReportBundle(markdown: markdown, csv: csv, summaryJSON: jsonString)
  }

  private struct SummaryPayload: Codable {
    let experimentName: String
    let generatedAt: String
    let recipe: RLVRRecipe
    let runs: [RunSummary]
  }

  private struct RunSummary: Codable {
    let id: String
    let name: String
    let algorithm: String
    let modelID: String
    let domain: String
    let steps: Int
    let finalReward: Double
    let finalPassRate: Double
    let finalKL: Double
    let finalEntropy: Double
    let peakMemoryGiB: Double
    let wrongToCorrectLengthRatio: Double?
    let alertCount: Int
    let evalReport: EvalComparisonReport?
  }

  private static func buildMarkdown(
    experimentName: String,
    recipe: RLVRRecipe,
    runs: [AblationRun]
  ) -> String {
    var lines: [String] = []
    lines.append("# MicroRLVR Benchmark Report — \(experimentName)")
    lines.append("")
    lines.append("- **Generated**: \(ISO8601DateFormatter().string(from: Date()))")
    lines.append("- **Base Model**: `\(recipe.modelID)`")
    lines.append("- **Active Domain**: `\(recipe.activeDomain.rawValue)`")
    lines.append("- **Group Size (G) / Max Tokens (L)**: \(recipe.groupSize) / \(recipe.maxCompletionTokens)")
    lines.append("- **Learning Rate / KL Beta**: \(String(format: "%.1e", recipe.learningRate)) / \(String(format: "%.3f", recipe.klCoefficient))")
    lines.append("")
    lines.append("## Ablation Runs")
    lines.append("")
    if runs.isEmpty {
      lines.append("_No training runs recorded._")
    } else {
      lines.append("| Run | Algorithm | Steps | Final Reward | Pass Rate | Final KL | Entropy | Peak Mem | Len Ratio (W/C) | Pass@1 (Post) | Pass@4 (Post) |")
      lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
      for run in runs {
        let ratio = run.wrongToCorrectLengthRatio.map { String(format: "%.2fx", $0) } ?? "—"
        let p1 = run.evalReport?.postRL.passAt1.map { String(format: "%.1f%%", $0 * 100) } ?? "—"
        let p4 = run.evalReport?.postRL.passAt4.map { String(format: "%.1f%%", $0 * 100) } ?? "—"
        lines.append(
          "| \(escapePipe(run.name)) | \(run.algorithm.displayName) | \(run.telemetry.count) | "
          + "\(String(format: "%.3f", run.finalReward)) | \(String(format: "%.1f%%", run.finalPassRate * 100)) | "
          + "\(String(format: "%.4f", run.finalKL)) | \(String(format: "%.3f", run.finalEntropy)) | "
          + "\(String(format: "%.2f GiB", run.peakMemoryGiB)) | \(ratio) | \(p1) | \(p4) |"
        )
      }
    }

    let alerts = runs.flatMap { run in run.alerts.map { (run.name, $0) } }
    if !alerts.isEmpty {
      lines.append("")
      lines.append("## Diagnostics & Alerts")
      lines.append("")
      for (runName, alert) in alerts {
        lines.append("- **[\(alert.severity.rawValue.uppercased())]** `\(runName)` (step \(alert.step)): \(alert.title) — \(alert.detail)")
      }
    }
    lines.append("")
    return lines.joined(separator: "\n")
  }

  private static func buildCSV(runs: [AblationRun]) -> String {
    var rows: [String] = [
      "run_name,algorithm,step,loss,mean_reward,mean_format_reward,pass_rate,kl_divergence,mean_entropy,clip_fraction,mean_correct_length,mean_wrong_length,zero_advantage_skips,peak_memory_gib,tokens_per_sec"
    ]
    for run in runs {
      let safeName = csvField(run.name)
      for t in run.telemetry {
        let peakGiB = Double(t.peakMemoryBytes) / 1_073_741_824.0
        rows.append(
          [
            safeName,
            run.algorithm.rawValue,
            "\(t.step)",
            String(format: "%.6f", t.loss),
            String(format: "%.4f", t.meanReward),
            String(format: "%.4f", t.meanFormatReward),
            String(format: "%.4f", t.passRate),
            String(format: "%.6f", t.klDivergence),
            String(format: "%.4f", t.meanEntropy),
            String(format: "%.4f", t.clipFraction),
            String(format: "%.2f", t.meanCorrectLength),
            String(format: "%.2f", t.meanIncorrectLength),
            "\(t.zeroAdvantageSkipped)",
            String(format: "%.3f", peakGiB),
            String(format: "%.1f", t.tokensPerSec),
          ].joined(separator: ",")
        )
      }
    }
    return rows.joined(separator: "\n") + "\n"
  }

  private static func escapePipe(_ value: String) -> String {
    value.replacingOccurrences(of: "|", with: "\\|")
  }

  private static func csvField(_ value: String) -> String {
    if value.contains(",") || value.contains("\"") || value.contains("\n") {
      return "\"\(value.replacingOccurrences(of: "\"", with: "\"\""))\""
    }
    return value
  }
}
