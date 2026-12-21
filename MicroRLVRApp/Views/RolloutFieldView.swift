import MicroRLVRCore
import MicroRLVRMetal
import Observation
import SwiftUI

@MainActor
@Observable
final class RolloutHoverState {
  var hoveredRowIndex: Int?
}

struct RolloutFieldView: View {
  let store: RLVRSessionStore
  let maxCompletionTokens: Int
  let onInspectRollout: (RolloutSnapshot) -> Void
  let onStartTraining: () -> Void

  @State private var hoverState = RolloutHoverState()

  private var displayedStepTelemetry: StepTelemetry? {
    guard let targetStep = store.displayedStep else { return nil }
    return store.telemetry.first { $0.step == targetStep } ?? store.telemetry.last
  }

  private var displayedRollouts: [RolloutSnapshot] {
    store.rollouts(forStep: store.displayedStep)
  }

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: DesignTokens.Spacing.lg) {
        if let stepData = displayedStepTelemetry {
          RolloutKPIStrip(
            stepData: stepData,
            totalStepsRecorded: store.telemetry.count
          )

          if !store.alerts.isEmpty {
            FailureAlertsStrip(alerts: store.alerts)
          }

          VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
            HStack(alignment: .firstTextBaseline) {
              Text("Rollout Advantage & Entropy Field")
                .font(.headline)
                .foregroundStyle(DesignTokens.Colors.textPrimary)

              RolloutHoverReadoutText(
                hoverState: hoverState,
                rollouts: displayedRollouts
              )

              Spacer()

              FieldLegendRow()
            }

            RLVRFieldCanvas(
              rollouts: displayedRollouts,
              maxTokens: maxCompletionTokens,
              selectedRolloutID: store.selectedRolloutID,
              onHoverIndex: { idx in
                if hoverState.hoveredRowIndex != idx {
                  hoverState.hoveredRowIndex = idx
                }
              },
              onSelectRollout: onInspectRollout
            )
            .frame(minHeight: 340, maxHeight: 440)
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay {
              RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
            }

            if store.telemetry.count > 1 {
              StepScrubberBar(
                telemetry: store.telemetry,
                inspectedStep: store.inspectedStep,
                displayedStep: stepData.step,
                onScrub: { newStep in store.inspectedStep = newStep },
                onFollowLive: { store.inspectedStep = nil }
              )
            }
          }

          RolloutSampleCardsSection(
            rollouts: displayedRollouts,
            selectedID: store.selectedRolloutID,
            onSelect: onInspectRollout
          )
        } else {
          EmptyMicroscopeState(
            title: "No Rollouts Recorded",
            symbol: "waveform.path.ecg",
            description: store.runState.isActive
              ? (store.statusMessage ?? "Loading model weights into Unified Memory and generating the first rollout group…")
              : "Start a training run to visualize per-step group advantages and token entropy at 120fps.",
            isLoading: store.runState.isActive,
            onStartTraining: onStartTraining
          )
        }
      }
      .padding(DesignTokens.Spacing.xl)
      .frame(maxWidth: .infinity, alignment: .leading)
    }
    .background(DesignTokens.Colors.canvasVoid)
    .focusable()
    .focusEffectDisabled()
    .onKeyPress(.space) {
      if let selected = store.selectedRollout() {
        onInspectRollout(selected)
        return .handled
      }
      return .ignored
    }
  }
}

private struct RolloutHoverReadoutText: View {
  let hoverState: RolloutHoverState
  let rollouts: [RolloutSnapshot]

  var body: some View {
    if let hovered = hoverState.hoveredRowIndex, hovered >= 0, hovered < rollouts.count {
      let sample = rollouts[hovered]
      Text("Row \(hovered + 1) · A=\(String(format: "%+.3f", sample.advantage)) · \(sample.tokenCount) tok")
        .font(DesignTokens.Typography.monoLabel)
        .monoNumeric()
        .foregroundStyle(DesignTokens.Colors.positiveAmber)
    }
  }
}

private struct RolloutKPIStrip: View {
  let stepData: StepTelemetry
  let totalStepsRecorded: Int

  var body: some View {
    HStack(spacing: 0) {
      KPICell(label: "Step", value: "\(stepData.step)", detail: "\(totalStepsRecorded) logged")
      Divider().padding(.vertical, 10)
      KPICell(label: "Mean Reward", value: String(format: "%.3f", stepData.meanReward), accent: DesignTokens.Colors.positiveAmber)
      Divider().padding(.vertical, 10)
      KPICell(label: "Pass Rate", value: String(format: "%.1f%%", stepData.passRate * 100), accent: DesignTokens.Colors.verifiedTeal)
      Divider().padding(.vertical, 10)
      KPICell(label: "KL (k3)", value: String(format: "%.4f", stepData.klDivergence))
      Divider().padding(.vertical, 10)
      KPICell(label: "Entropy", value: String(format: "%.3f", stepData.meanEntropy))
      Divider().padding(.vertical, 10)
      KPICell(label: "Throughput", value: String(format: "%.1f tok/s", stepData.tokensPerSec))
      Divider().padding(.vertical, 10)
      KPICell(
        label: "Zero-Adv Skips",
        value: "\(stepData.zeroAdvantageSkipped)",
        accent: stepData.zeroAdvantageSkipped > 0 ? DesignTokens.Colors.slateText : DesignTokens.Colors.textPrimary
      )
    }
    .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    .overlay {
      RoundedRectangle(cornerRadius: 12, style: .continuous)
        .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
    }
  }
}

private struct KPICell: View {
  let label: String
  let value: String
  var detail: String? = nil
  var accent: Color = DesignTokens.Colors.textPrimary

  var body: some View {
    VStack(alignment: .leading, spacing: 2) {
      Text(label)
        .font(.caption)
        .foregroundStyle(DesignTokens.Colors.textSecondary)
      Text(value)
        .font(DesignTokens.Typography.monoReadout)
        .monoNumeric()
        .foregroundStyle(accent)
        .lineLimit(1)
      if let detail {
        Text(detail)
          .font(.caption2)
          .monoNumeric()
          .foregroundStyle(DesignTokens.Colors.textTertiary)
      }
    }
    .padding(.horizontal, 12)
    .padding(.vertical, 10)
    .frame(maxWidth: .infinity, alignment: .leading)
  }
}

struct FailureAlertsStrip: View {
  let alerts: [DiagnosticAlert]

  var body: some View {
    VStack(spacing: 6) {
      ForEach(alerts) { alert in
        HStack(alignment: .top, spacing: DesignTokens.Spacing.sm) {
          Image(systemName: alert.severity == .critical ? "xmark.octagon.fill" : "exclamationmark.triangle.fill")
            .foregroundStyle(alert.severity == .critical ? DesignTokens.Colors.negativeCrimson : DesignTokens.Colors.positiveAmber)
            .font(.subheadline)
            .padding(.top, 1)
            .accessibilityHidden(true)
          VStack(alignment: .leading, spacing: 1) {
            Text("\(alert.title) · Step \(alert.step)")
              .font(.subheadline.weight(.semibold))
              .foregroundStyle(alert.severity == .critical ? DesignTokens.Colors.crimsonText : DesignTokens.Colors.positiveAmber)
            Text(alert.detail)
              .font(.caption)
              .foregroundStyle(DesignTokens.Colors.textSecondary)
          }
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
  }
}

private struct FieldLegendRow: View {
  var body: some View {
    HStack(spacing: 12) {
      LegendSwatch(color: DesignTokens.Colors.positiveAmber, label: "+A")
      LegendSwatch(color: DesignTokens.Colors.negativeCrimson, label: "−A")
      LegendSwatch(color: DesignTokens.Colors.verifiedTeal, label: "Pass (r=1)")
      LegendSwatch(color: DesignTokens.Colors.neutralSlate, label: "Skipped")
    }
  }
}

struct LegendSwatch: View {
  let color: Color
  let label: String

  var body: some View {
    HStack(spacing: 4) {
      RoundedRectangle(cornerRadius: 2, style: .continuous)
        .fill(color)
        .frame(width: 8, height: 8)
        .accessibilityHidden(true)
      Text(label)
        .font(.caption)
        .foregroundStyle(DesignTokens.Colors.textSecondary)
    }
  }
}

private struct StepScrubberBar: View {
  let telemetry: [StepTelemetry]
  let inspectedStep: Int?
  let displayedStep: Int
  let onScrub: (Int) -> Void
  let onFollowLive: () -> Void

  var body: some View {
    let minStep = Double(telemetry.first?.step ?? 0)
    let maxStep = Double(max(telemetry.last?.step ?? 1, (telemetry.first?.step ?? 0) + 1))

    HStack(spacing: DesignTokens.Spacing.md) {
      Text("Replay Step")
        .font(.caption)
        .foregroundStyle(DesignTokens.Colors.textSecondary)

      Slider(
        value: Binding(
          get: { Double(displayedStep) },
          set: { onScrub(Int($0.rounded())) }
        ),
        in: minStep...maxStep
      ) {
        Text("Replay step")
      } minimumValueLabel: {
        Text("\(Int(minStep))")
          .font(DesignTokens.Typography.monoLabel)
          .monoNumeric()
          .foregroundStyle(DesignTokens.Colors.textTertiary)
      } maximumValueLabel: {
        Text("\(Int(maxStep))")
          .font(DesignTokens.Typography.monoLabel)
          .monoNumeric()
          .foregroundStyle(DesignTokens.Colors.textTertiary)
      }
      .labelsHidden()

      Button(inspectedStep == nil ? "Live" : "Follow Live", action: onFollowLive)
        .buttonStyle(.bordered)
        .controlSize(.small)
        .disabled(inspectedStep == nil)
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

private struct RolloutSampleCardsSection: View {
  let rollouts: [RolloutSnapshot]
  let selectedID: String?
  let onSelect: (RolloutSnapshot) -> Void

  private let columns = [GridItem(.adaptive(minimum: 220, maximum: 320), spacing: 10, alignment: .top)]

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      Text("Group Rollouts (Click to Inspect Tokens)")
        .font(.headline)
        .foregroundStyle(DesignTokens.Colors.textPrimary)

      LazyVGrid(columns: columns, spacing: 10) {
        ForEach(rollouts) { sample in
          RolloutCardItem(
            sample: sample,
            isSelected: sample.id == selectedID,
            onSelect: { onSelect(sample) }
          )
        }
      }
      .clipped()
    }
  }
}

private struct RolloutCardItem: View {
  let sample: RolloutSnapshot
  let isSelected: Bool
  let onSelect: () -> Void

  private var advantageColor: Color {
    if abs(sample.advantage) < 0.0005 { return DesignTokens.Colors.slateText }
    return sample.advantage > 0 ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.crimsonText
  }

  var body: some View {
    Button(action: onSelect) {
      VStack(alignment: .leading, spacing: 6) {
        HStack {
          Image(systemName: sample.verifierPassed ? "checkmark.circle.fill" : "xmark.circle.fill")
            .font(.caption)
            .foregroundStyle(sample.verifierPassed ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.negativeCrimson)
            .accessibilityHidden(true)
          Text(sample.promptID)
            .font(DesignTokens.Typography.monoLabel)
            .foregroundStyle(DesignTokens.Colors.textPrimary)
            .lineLimit(1)
          Spacer()
          Text(String(format: "A %+.2f", sample.advantage))
            .font(DesignTokens.Typography.monoLabel)
            .monoNumeric()
            .foregroundStyle(advantageColor)
        }

        Text(sample.completion.trimmingCharacters(in: .whitespacesAndNewlines))
          .font(DesignTokens.Typography.monoLabel)
          .foregroundStyle(DesignTokens.Colors.textSecondary)
          .lineLimit(2, reservesSpace: true)
          .frame(maxWidth: .infinity, alignment: .leading)

        Spacer(minLength: 0)

        HStack {
          Text("\(sample.tokenCount) tok")
            .font(.caption2)
            .monoNumeric()
            .foregroundStyle(DesignTokens.Colors.textTertiary)
          Spacer()
          if let reason = sample.failureReason {
            Text(reason)
              .font(.caption2)
              .foregroundStyle(DesignTokens.Colors.crimsonText)
          } else {
            Text(String(format: "%.1f ms", sample.verifierLatencyMs))
              .font(.caption2)
              .monoNumeric()
              .foregroundStyle(DesignTokens.Colors.textTertiary)
          }
        }
      }
      .padding(10)
      .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
      .background(
        isSelected ? DesignTokens.Colors.controlWell : DesignTokens.Colors.instrumentSurface,
        in: RoundedRectangle(cornerRadius: 10, style: .continuous)
      )
      .overlay(alignment: .leading) {
        if isSelected {
          RoundedRectangle(cornerRadius: 1.5, style: .continuous)
            .fill(DesignTokens.Colors.positiveAmber)
            .frame(width: 2)
            .padding(.vertical, 8)
            .padding(.leading, 2)
        }
      }
      .overlay {
        RoundedRectangle(cornerRadius: 10, style: .continuous)
          .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
      }
      .contentShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
    }
    .buttonStyle(.plain)
    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
  }
}

struct EmptyMicroscopeState: View {
  let title: String
  let symbol: String
  let description: String
  let isLoading: Bool
  let onStartTraining: () -> Void

  var body: some View {
    VStack(spacing: DesignTokens.Spacing.md) {
      if isLoading {
        ProgressView()
        Text(description)
          .font(.subheadline)
          .foregroundStyle(DesignTokens.Colors.textSecondary)
          .multilineTextAlignment(.center)
          .padding(.horizontal, DesignTokens.Spacing.xl)
      } else {
        ContentUnavailableView {
          Label(title, systemImage: symbol)
        } description: {
          Text(description)
        } actions: {
          Button("Start Training", systemImage: "play.fill", action: onStartTraining)
            .buttonStyle(.borderedProminent)
        }
      }
    }
    .frame(maxWidth: .infinity, minHeight: 380)
    .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    .overlay {
      RoundedRectangle(cornerRadius: 12, style: .continuous)
        .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
    }
  }
}
