import AppKit
import Charts
import MicroRLVRCore
import SwiftUI

struct AblationArenaView: View {
  @Bindable var document: MicroRLVRExperimentDocument
  let store: RLVRSessionStore
  let configuredPythonPath: String
  let onPinCurrentRun: () -> Void
  let onExportReport: () -> Void

  @State private var selectedRunID: UUID?
  @State private var isEvaluating = false
  @State private var isExportingModel = false
  @State private var isAnalyzing = false
  @State private var advisorOutcome: AblationSummaryOutcome?
  @State private var actionStatusMessage: String?
  @State private var actionErrorMessage: String?

  private var displayedRuns: [AblationRun] {
    var runs = document.savedRuns
    if !store.telemetry.isEmpty {
      let alreadyPinned = runs.contains {
        $0.telemetry.count == store.telemetry.count
          && $0.telemetry.last?.step == store.telemetry.last?.step
          && $0.algorithm == document.recipe.algorithm
      }
      if !alreadyPinned {
        runs.append(
          AblationRun(
            name: "Live (\(document.recipe.algorithm.shortLabel))",
            algorithm: document.recipe.algorithm,
            modelID: document.recipe.modelID,
            domain: document.recipe.activeDomain,
            recipe: document.recipe,
            telemetry: store.telemetry,
            alerts: store.alerts,
            checkpointPath: store.lastCheckpointPath
          )
        )
      }
    }
    return runs
  }

  private var activeEvalRun: AblationRun? {
    if let id = selectedRunID, let match = document.savedRuns.first(where: { $0.id == id }) {
      return match
    }
    return document.savedRuns.last
  }

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: DesignTokens.Spacing.lg) {
        ArenaHeaderBar(
          canPin: !store.telemetry.isEmpty,
          canAnalyze: !displayedRuns.isEmpty,
          isEvaluating: isEvaluating,
          isExportingModel: isExportingModel,
          isAnalyzing: isAnalyzing,
          onPinCurrentRun: onPinCurrentRun,
          onRunEval: {
            Task { await runHeldOutEval() }
          },
          onExportMerged: {
            Task { await exportMergedCheckpoint() }
          },
          onAnalyze: {
            Task { await analyzeWithFoundationModels() }
          },
          onExportReport: onExportReport
        )

        if let actionStatusMessage {
          StatusInlineBanner(message: actionStatusMessage, isError: false)
        }
        if let actionErrorMessage {
          StatusInlineBanner(message: actionErrorMessage, isError: true)
        }

        if displayedRuns.isEmpty {
          VStack {
            ContentUnavailableView {
              Label("No Ablation Runs Recorded", systemImage: "square.split.2x1")
            } description: {
              Text("Complete a training run and pin it here to overlay Vanilla GRPO, Dr. GRPO, and DAPO side by side, run held-out Pass@1 / Pass@4 evals, or export a merged checkpoint for QuantLab.")
            } actions: {
              Button("Run Held-Out Base Eval", systemImage: "checkmark.shield") {
                Task { await runHeldOutEval() }
              }
              .buttonStyle(.borderedProminent)
              .disabled(isEvaluating)
            }
          }
          .frame(maxWidth: .infinity, minHeight: 360)
          .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
          .overlay {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
              .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
          }
        } else {
          PinnedRunsTableCard(
            runs: document.savedRuns,
            selectedRunID: $selectedRunID,
            onDelete: { id in
              document.savedRuns.removeAll { $0.id == id }
              if selectedRunID == id { selectedRunID = document.savedRuns.last?.id }
            }
          )

          VStack(spacing: DesignTokens.Spacing.md) {
            HStack(alignment: .top, spacing: DesignTokens.Spacing.md) {
              AblationRewardOverlayChart(runs: displayedRuns)
              AblationKLEntropyOverlayChart(runs: displayedRuns)
            }
            AblationLengthOverlayChart(runs: displayedRuns)
          }

          if let evalReport = activeEvalRun?.evalReport ?? document.savedRuns.compactMap(\.evalReport).last {
            EvalComparisonCard(report: evalReport)
          }

          if let outcome = advisorOutcome {
            DiagnosticSummaryCard(outcome: outcome)
          }
        }
      }
      .padding(DesignTokens.Spacing.xl)
      .frame(maxWidth: .infinity, alignment: .leading)
    }
    .background(DesignTokens.Colors.canvasVoid)
  }

  private func runHeldOutEval() async {
    guard !isEvaluating else { return }
    isEvaluating = true
    actionErrorMessage = nil
    actionStatusMessage = "Running held-out Pass@1 / Pass@4 evaluation on \(document.recipe.activeDomain.displayName)…"

    let targetRun = activeEvalRun
    let adapterPath = targetRun?.checkpointPath ?? store.lastCheckpointPath
    let modelID = targetRun?.modelID ?? document.recipe.modelID
    let domain = targetRun?.domain ?? document.recipe.activeDomain
    let datasetPath = targetRun?.recipe.datasetPath ?? document.recipe.datasetPath

    do {
      let report = try await EngineRunner.runEval(
        modelID: modelID,
        domain: domain,
        adapterPath: adapterPath,
        compareBase: adapterPath != nil,
        datasetPath: datasetPath,
        nSamples: 4,
        maxTokens: min(256, document.recipe.maxCompletionTokens),
        pythonPath: configuredPythonPath
      )
      if let targetID = targetRun?.id,
         let idx = document.savedRuns.firstIndex(where: { $0.id == targetID }) {
        document.savedRuns[idx].evalReport = report
      } else {
        let evalOnlyRun = AblationRun(
          name: "Eval (\(document.recipe.algorithm.shortLabel))",
          algorithm: document.recipe.algorithm,
          modelID: modelID,
          domain: domain,
          recipe: document.recipe,
          telemetry: store.telemetry,
          alerts: store.alerts,
          checkpointPath: adapterPath,
          evalReport: report
        )
        document.savedRuns.append(evalOnlyRun)
        selectedRunID = evalOnlyRun.id
      }
      let p1 = report.postRL.passAt1.map { String(format: "%.1f%%", $0 * 100) } ?? "—"
      let p4 = report.postRL.passAt4.map { String(format: "%.1f%%", $0 * 100) } ?? "—"
      actionStatusMessage = "Eval complete · Pass@1 \(p1) · Pass@4 \(p4)"
    } catch {
      actionStatusMessage = nil
      actionErrorMessage = error.localizedDescription
    }
    isEvaluating = false
  }

  private func exportMergedCheckpoint() async {
    guard !isExportingModel else { return }
    guard let adapterPath = activeEvalRun?.checkpointPath ?? store.lastCheckpointPath, !adapterPath.isEmpty else {
      actionErrorMessage = "No trained LoRA checkpoint is available yet. Run training first."
      return
    }

    let panel = NSOpenPanel()
    panel.title = "Choose Destination Folder for Merged Checkpoint"
    panel.prompt = "Export"
    panel.canChooseFiles = false
    panel.canChooseDirectories = true
    panel.canCreateDirectories = true
    guard panel.runModal() == .OK, let destURL = panel.url else { return }

    isExportingModel = true
    actionErrorMessage = nil
    actionStatusMessage = "Fusing LoRA adapter into Hugging Face safetensors for QuantLab…"

    do {
      let modelID = activeEvalRun?.modelID ?? document.recipe.modelID
      let result = try await EngineRunner.runExport(
        modelID: modelID,
        adapterPath: adapterPath,
        outputDir: destURL,
        mergeWeights: true,
        pythonPath: configuredPythonPath
      )
      actionStatusMessage = "Exported merged checkpoint (\(result.fusedLoRALayers ?? 0) fused layers) to \(destURL.lastPathComponent)."
    } catch {
      actionStatusMessage = nil
      actionErrorMessage = error.localizedDescription
    }
    isExportingModel = false
  }

  private func analyzeWithFoundationModels() async {
    guard !isAnalyzing else { return }
    isAnalyzing = true
    actionErrorMessage = nil
    let outcome = await AblationSummaryAdvisor.summarize(runs: displayedRuns)
    withAnimation(DesignTokens.Motion.crispSpring) {
      advisorOutcome = outcome
      isAnalyzing = false
    }
  }
}

private struct ArenaHeaderBar: View {
  let canPin: Bool
  let canAnalyze: Bool
  let isEvaluating: Bool
  let isExportingModel: Bool
  let isAnalyzing: Bool
  let onPinCurrentRun: () -> Void
  let onRunEval: () -> Void
  let onExportMerged: () -> Void
  let onAnalyze: () -> Void
  let onExportReport: () -> Void

  var body: some View {
    HStack(alignment: .center, spacing: DesignTokens.Spacing.sm) {
      VStack(alignment: .leading, spacing: 2) {
        Text("Ablation & Eval Arena")
          .font(.title2.weight(.semibold))
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Text("Compare pinned GRPO, Dr. GRPO, and DAPO runs, evaluate held-out Pass@k, and export checkpoints for QuantLab.")
          .font(.subheadline)
          .foregroundStyle(DesignTokens.Colors.textSecondary)
      }

      Spacer(minLength: DesignTokens.Spacing.sm)

      Button("Pin Run", systemImage: "pin", action: onPinCurrentRun)
        .buttonStyle(.bordered)
        .disabled(!canPin)

      Button(isEvaluating ? "Evaluating…" : "Run Eval", systemImage: "checkmark.shield", action: onRunEval)
        .buttonStyle(.bordered)
        .disabled(isEvaluating)

      Button(isExportingModel ? "Exporting…" : "Export QuantLab", systemImage: "shippingbox", action: onExportMerged)
        .buttonStyle(.bordered)
        .disabled(isExportingModel)

      Button(isAnalyzing ? "Analyzing…" : "Analyze", systemImage: "text.magnifyingglass", action: onAnalyze)
        .buttonStyle(.bordered)
        .disabled(!canAnalyze || isAnalyzing)

      Button("Report", systemImage: "square.and.arrow.up", action: onExportReport)
        .buttonStyle(.borderedProminent)
    }
  }
}

private struct StatusInlineBanner: View {
  let message: String
  let isError: Bool

  var body: some View {
    HStack(spacing: 8) {
      Image(systemName: isError ? "xmark.octagon.fill" : "info.circle.fill")
        .foregroundStyle(isError ? DesignTokens.Colors.negativeCrimson : DesignTokens.Colors.verifiedTeal)
        .accessibilityHidden(true)
      Text(message)
        .font(.subheadline)
        .foregroundStyle(isError ? DesignTokens.Colors.crimsonText : DesignTokens.Colors.textPrimary)
        .textSelection(.enabled)
      Spacer()
    }
    .padding(.horizontal, 12)
    .padding(.vertical, 8)
    .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
    .overlay {
      RoundedRectangle(cornerRadius: 10, style: .continuous)
        .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
    }
  }
}

private struct PinnedRunsTableCard: View {
  let runs: [AblationRun]
  @Binding var selectedRunID: UUID?
  let onDelete: (UUID) -> Void

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      Text("Pinned Runs (\(runs.count))")
        .font(.headline)
        .foregroundStyle(DesignTokens.Colors.textPrimary)

      if runs.isEmpty {
        Text("Pin completed runs to keep them saved inside this .microrlvr package.")
          .font(.subheadline)
          .foregroundStyle(DesignTokens.Colors.textSecondary)
          .padding(DesignTokens.Spacing.md)
          .frame(maxWidth: .infinity, alignment: .leading)
          .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
      } else {
        Table(runs, selection: $selectedRunID) {
          TableColumn("Run") { run in
            HStack(spacing: 6) {
              Circle()
                .fill(run.accentRGB.color)
                .frame(width: 8, height: 8)
                .accessibilityHidden(true)
              Text(run.name)
                .font(.subheadline.weight(.medium))
            }
          }
          TableColumn("Algorithm") { run in
            Text(run.algorithm.shortLabel)
              .font(.caption)
              .foregroundStyle(DesignTokens.Colors.textSecondary)
          }
          TableColumn("Steps") { run in
            Text("\(run.telemetry.count)")
              .font(DesignTokens.Typography.monoLabel)
              .monoNumeric()
          }
          TableColumn("Reward") { run in
            Text(String(format: "%.3f", run.finalReward))
              .font(DesignTokens.Typography.monoLabel)
              .monoNumeric()
          }
          TableColumn("Pass Rate") { run in
            Text(String(format: "%.1f%%", run.finalPassRate * 100))
              .font(DesignTokens.Typography.monoLabel)
              .monoNumeric()
          }
          TableColumn("Peak Mem") { run in
            Text(String(format: "%.2f GiB", run.peakMemoryGiB))
              .font(DesignTokens.Typography.monoLabel)
              .monoNumeric()
          }
          TableColumn("Pass@1") { run in
            Text(run.evalReport?.postRL.passAt1.map { String(format: "%.1f%%", $0 * 100) } ?? "—")
              .font(DesignTokens.Typography.monoLabel)
              .monoNumeric()
          }
          TableColumn("") { run in
            Button("Remove", systemImage: "trash") {
              onDelete(run.id)
            }
            .labelStyle(.iconOnly)
            .buttonStyle(.borderless)
            .accessibilityLabel("Remove \(run.name)")
          }
          .width(34)
        }
        .tableStyle(.inset(alternatesRowBackgrounds: true))
        .scrollDisabled(true)
        .scrollContentBackground(.hidden)
        .frame(height: CGFloat(max(1, runs.count)) * 30 + 34)
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay {
          RoundedRectangle(cornerRadius: 12, style: .continuous)
            .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
        }
      }
    }
  }
}

private struct AblationRewardOverlayChart: View {
  let runs: [AblationRun]

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      Text("Mean Reward & Pass Rate")
        .font(.headline)
        .foregroundStyle(DesignTokens.Colors.textPrimary)

      Chart {
        ForEach(runs) { run in
          ForEach(run.telemetry) { pt in
            LineMark(
              x: .value("Step", pt.step),
              y: .value("Reward", pt.meanReward),
              series: .value("Run", "\(run.name) Reward")
            )
            .foregroundStyle(run.accentRGB.color)
            .lineStyle(StrokeStyle(lineWidth: 2))

            LineMark(
              x: .value("Step", pt.step),
              y: .value("Pass Rate", pt.passRate),
              series: .value("Run", "\(run.name) Pass")
            )
            .foregroundStyle(run.accentRGB.color.opacity(0.65))
            .lineStyle(StrokeStyle(lineWidth: 1.5, dash: [4, 3]))
          }
        }
      }
      .chartYScale(domain: 0...1.2)
      .frame(height: 210)
    }
    .padding(DesignTokens.Spacing.lg)
    .frame(maxWidth: .infinity)
    .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    .overlay {
      RoundedRectangle(cornerRadius: 12, style: .continuous)
        .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
    }
  }
}

private struct AblationKLEntropyOverlayChart: View {
  let runs: [AblationRun]

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      Text("KL Divergence & Entropy")
        .font(.headline)
        .foregroundStyle(DesignTokens.Colors.textPrimary)

      Chart {
        ForEach(runs) { run in
          ForEach(run.telemetry) { pt in
            LineMark(
              x: .value("Step", pt.step),
              y: .value("KL", pt.klDivergence),
              series: .value("Run", "\(run.name) KL")
            )
            .foregroundStyle(run.accentRGB.color)
            .lineStyle(StrokeStyle(lineWidth: 2))

            LineMark(
              x: .value("Step", pt.step),
              y: .value("Entropy", pt.meanEntropy),
              series: .value("Run", "\(run.name) Entropy")
            )
            .foregroundStyle(run.accentRGB.color.opacity(0.65))
            .lineStyle(StrokeStyle(lineWidth: 1.5, dash: [4, 3]))
          }
        }
      }
      .frame(height: 210)
    }
    .padding(DesignTokens.Spacing.lg)
    .frame(maxWidth: .infinity)
    .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    .overlay {
      RoundedRectangle(cornerRadius: 12, style: .continuous)
        .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
    }
  }
}

private struct AblationLengthOverlayChart: View {
  let runs: [AblationRun]

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      HStack {
        Text("Response Length (Correct Solid · Wrong Dashed)")
          .font(.headline)
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Spacer()
        ForEach(runs) { run in
          LegendSwatch(color: run.accentRGB.color, label: run.name)
        }
      }

      Chart {
        ForEach(runs) { run in
          ForEach(run.telemetry) { pt in
            if pt.meanCorrectLength > 0 {
              LineMark(
                x: .value("Step", pt.step),
                y: .value("Tokens", pt.meanCorrectLength),
                series: .value("Run", "\(run.name) Correct")
              )
              .foregroundStyle(run.accentRGB.color)
              .lineStyle(StrokeStyle(lineWidth: 2))
            }
            if pt.meanIncorrectLength > 0 {
              LineMark(
                x: .value("Step", pt.step),
                y: .value("Tokens", pt.meanIncorrectLength),
                series: .value("Run", "\(run.name) Wrong")
              )
              .foregroundStyle(run.accentRGB.color.opacity(0.7))
              .lineStyle(StrokeStyle(lineWidth: 1.8, dash: [5, 3]))
            }
          }
        }
      }
      .chartXAxisLabel("Step")
      .chartYAxisLabel("Tokens")
      .frame(height: 200)
    }
    .padding(DesignTokens.Spacing.lg)
    .frame(maxWidth: .infinity)
    .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    .overlay {
      RoundedRectangle(cornerRadius: 12, style: .continuous)
        .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
    }
  }
}

private struct EvalComparisonCard: View {
  let report: EvalComparisonReport

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.md) {
      HStack {
        Text("Held-Out Evaluation (\(report.domain.uppercased()) · \(report.postRL.totalProblems) problems · n=\(report.nSamples))")
          .font(.headline)
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Spacer()
        Text(String(format: "%.1f tok/s", report.postRL.tokensPerSec))
          .font(DesignTokens.Typography.monoLabel)
          .monoNumeric()
          .foregroundStyle(DesignTokens.Colors.textSecondary)
      }

      HStack(spacing: DesignTokens.Spacing.lg) {
        if let base = report.base {
          evalBlock("Base (Pre-RL)", metrics: base, accent: DesignTokens.Colors.slateText)
          Divider().frame(height: 44)
        }
        evalBlock("Post-RL", metrics: report.postRL, accent: DesignTokens.Colors.verifiedTeal)
        if let baseP1 = report.base?.passAt1, let postP1 = report.postRL.passAt1 {
          Divider().frame(height: 44)
          VStack(alignment: .leading, spacing: 2) {
            Text("Δ Pass@1")
              .font(.caption)
              .foregroundStyle(DesignTokens.Colors.textSecondary)
            let delta = (postP1 - baseP1) * 100
            Text(String(format: "%+.1f pp", delta))
              .font(DesignTokens.Typography.monoMetric)
              .monoNumeric()
              .foregroundStyle(delta >= 0 ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.crimsonText)
          }
        }
        Spacer()
      }

      if !report.flips.isEmpty {
        VStack(alignment: .leading, spacing: 4) {
          Text("Per-Problem Flips (\(report.flips.count))")
            .font(.subheadline.weight(.medium))
            .foregroundStyle(DesignTokens.Colors.textSecondary)
          ForEach(report.flips) { flip in
            HStack(spacing: 8) {
              Image(systemName: flip.improved ? "arrow.up.right.circle.fill" : "arrow.down.right.circle.fill")
                .foregroundStyle(flip.improved ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.negativeCrimson)
                .accessibilityHidden(true)
              Text(flip.id)
                .font(DesignTokens.Typography.monoLabel)
              Text("\(flip.basePassed)/\(report.nSamples) → \(flip.postRLPassed)/\(report.nSamples)")
                .font(DesignTokens.Typography.monoLabel)
                .monoNumeric()
                .foregroundStyle(DesignTokens.Colors.textSecondary)
              Spacer()
            }
          }
        }
      }
    }
    .padding(DesignTokens.Spacing.lg)
    .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    .overlay {
      RoundedRectangle(cornerRadius: 12, style: .continuous)
        .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
    }
  }

  private func evalBlock(_ title: String, metrics: EvalSplitMetrics, accent: Color) -> some View {
    HStack(spacing: DesignTokens.Spacing.lg) {
      VStack(alignment: .leading, spacing: 2) {
        Text(title)
          .font(.caption)
          .foregroundStyle(DesignTokens.Colors.textSecondary)
        Text("Pass@1 \(metrics.passAt1.map { String(format: "%.1f%%", $0 * 100) } ?? "—")")
          .font(DesignTokens.Typography.monoReadout)
          .monoNumeric()
          .foregroundStyle(accent)
      }
      VStack(alignment: .leading, spacing: 2) {
        Text("Pass@4")
          .font(.caption)
          .foregroundStyle(DesignTokens.Colors.textSecondary)
        Text(metrics.passAt4.map { String(format: "%.1f%%", $0 * 100) } ?? "—")
          .font(DesignTokens.Typography.monoReadout)
          .monoNumeric()
          .foregroundStyle(DesignTokens.Colors.textPrimary)
      }
      VStack(alignment: .leading, spacing: 2) {
        Text("Mean Len")
          .font(.caption)
          .foregroundStyle(DesignTokens.Colors.textSecondary)
        Text(String(format: "%.1f tok", metrics.meanCompletionLength))
          .font(DesignTokens.Typography.monoReadout)
          .monoNumeric()
          .foregroundStyle(DesignTokens.Colors.textPrimary)
      }
    }
  }
}

private struct DiagnosticSummaryCard: View {
  let outcome: AblationSummaryOutcome

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      Text("On-Device Diagnostic Summary")
        .font(.headline)
        .foregroundStyle(DesignTokens.Colors.textPrimary)

      switch outcome {
      case .generated(let text):
        Text(text)
          .font(.body)
          .foregroundStyle(DesignTokens.Colors.textPrimary)
          .textSelection(.enabled)
      case .unavailable(let reason):
        Label(reason, systemImage: "exclamationmark.triangle")
          .font(.subheadline)
          .foregroundStyle(DesignTokens.Colors.positiveAmber)
      case .failed(let message):
        Label(message, systemImage: "xmark.octagon")
          .font(.subheadline)
          .foregroundStyle(DesignTokens.Colors.crimsonText)
      }
    }
    .padding(DesignTokens.Spacing.lg)
    .frame(maxWidth: .infinity, alignment: .leading)
    .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    .overlay {
      RoundedRectangle(cornerRadius: 12, style: .continuous)
        .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
    }
  }
}
