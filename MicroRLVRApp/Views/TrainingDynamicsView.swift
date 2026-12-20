import Charts
import MicroRLVRCore
import MicroRLVRMetal
import Observation
import SwiftUI

@MainActor
@Observable
final class DynamicsHoverState {
  var hoveredStep: StepTelemetry?
}

struct TrainingDynamicsView: View {
  let store: RLVRSessionStore
  let klCeiling: Double
  let onStartTraining: () -> Void

  @State private var hoverState = DynamicsHoverState()

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: DesignTokens.Spacing.lg) {
        if !store.telemetry.isEmpty {
          if !store.alerts.isEmpty {
            FailureAlertsStrip(alerts: store.alerts)
          }

          VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
            HStack(alignment: .firstTextBaseline) {
              Text("Policy Drift & Entropy Oscilloscope")
                .font(.headline)
                .foregroundStyle(DesignTokens.Colors.textPrimary)

              Spacer()

              HStack(spacing: 12) {
                LegendSwatch(color: DesignTokens.Colors.positiveAmber, label: "KL (k3)")
                LegendSwatch(color: DesignTokens.Colors.verifiedTeal, label: "Entropy")
                LegendSwatch(color: DesignTokens.Colors.slateText, label: "Clip Frac")
                LegendSwatch(color: DesignTokens.Colors.negativeCrimson, label: "Alert Band")
              }
            }

            KLDriftRibbonCanvas(
              telemetry: store.telemetry,
              alerts: store.alerts,
              klCeiling: klCeiling,
              onHoverStep: { step in
                if hoverState.hoveredStep?.step != step?.step {
                  hoverState.hoveredStep = step
                }
              }
            )
            .frame(height: 260)
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay {
              RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
            }

            HoverTelemetryReadoutBar(hoverState: hoverState, fallback: store.latestStepTelemetry)
          }

          HStack(alignment: .top, spacing: DesignTokens.Spacing.lg) {
            RewardAndPassChartCard(telemetry: store.telemetry)
            ResponseLengthChartCard(telemetry: store.telemetry)
          }
        } else {
          EmptyMicroscopeState(
            title: "No Dynamics Telemetry",
            symbol: "chart.xyaxis.line",
            description: store.runState.isActive
              ? (store.statusMessage ?? "Waiting for step 0 telemetry from the MLX engine…")
              : "Start a training run to inspect KL divergence, policy entropy, clip fraction, and response-length drift.",
            isLoading: store.runState.isActive,
            onStartTraining: onStartTraining
          )
        }
      }
      .padding(DesignTokens.Spacing.xl)
      .frame(maxWidth: .infinity, alignment: .leading)
    }
    .background(DesignTokens.Colors.canvasVoid)
  }
}

private struct HoverTelemetryReadoutBar: View {
  let hoverState: DynamicsHoverState
  let fallback: StepTelemetry?

  var body: some View {
    let isHovering = hoverState.hoveredStep != nil
    let point = hoverState.hoveredStep ?? fallback

    HStack(spacing: DesignTokens.Spacing.lg) {
      if let point {
        Text(isHovering ? "Crosshair" : "Latest")
          .font(.caption.weight(.medium))
          .foregroundStyle(DesignTokens.Colors.textSecondary)
        readout("Step", "\(point.step)", DesignTokens.Colors.textPrimary)
        readout("KL", String(format: "%.5f", point.klDivergence), DesignTokens.Colors.positiveAmber)
        readout("Entropy", String(format: "%.3f", point.meanEntropy), DesignTokens.Colors.verifiedTeal)
        readout("Clip", String(format: "%.1f%%", point.clipFraction * 100), DesignTokens.Colors.slateText)
        readout("Loss", String(format: "%.5f", point.loss), DesignTokens.Colors.textPrimary)
      }
      Spacer()
    }
    .padding(.horizontal, 12)
    .padding(.vertical, 7)
    .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
    .overlay {
      RoundedRectangle(cornerRadius: 8, style: .continuous)
        .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
    }
  }

  private func readout(_ label: String, _ value: String, _ color: Color) -> some View {
    HStack(spacing: 4) {
      Text(label)
        .font(.caption)
        .foregroundStyle(DesignTokens.Colors.textTertiary)
      Text(value)
        .font(DesignTokens.Typography.monoLabel)
        .monoNumeric()
        .foregroundStyle(color)
    }
  }
}

private struct RewardAndPassChartCard: View {
  let telemetry: [StepTelemetry]

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      HStack {
        Text("Reward & Pass Rate")
          .font(.headline)
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Spacer()
        LegendSwatch(color: DesignTokens.Colors.positiveAmber, label: "Reward")
        LegendSwatch(color: DesignTokens.Colors.verifiedTeal, label: "Pass Rate")
      }

      Chart {
        ForEach(telemetry) { item in
          LineMark(
            x: .value("Step", item.step),
            y: .value("Value", item.meanReward),
            series: .value("Series", "Mean Reward")
          )
          .foregroundStyle(DesignTokens.Colors.positiveAmber)
          .lineStyle(StrokeStyle(lineWidth: 2))

          LineMark(
            x: .value("Step", item.step),
            y: .value("Value", item.passRate),
            series: .value("Series", "Pass Rate")
          )
          .foregroundStyle(DesignTokens.Colors.verifiedTeal)
          .lineStyle(StrokeStyle(lineWidth: 2))
        }
      }
      .chartYScale(domain: 0...1.2)
      .chartXAxisLabel("Step")
      .frame(height: 220)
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

private struct ResponseLengthChartCard: View {
  let telemetry: [StepTelemetry]

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      HStack {
        Text("Correct vs. Wrong Length")
          .font(.headline)
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Spacer()
        LegendSwatch(color: DesignTokens.Colors.verifiedTeal, label: "Correct")
        LegendSwatch(color: DesignTokens.Colors.negativeCrimson, label: "Wrong")
      }

      Chart {
        ForEach(telemetry) { item in
          if item.meanCorrectLength > 0 {
            LineMark(
              x: .value("Step", item.step),
              y: .value("Tokens", item.meanCorrectLength),
              series: .value("Series", "Correct")
            )
            .foregroundStyle(DesignTokens.Colors.verifiedTeal)
            .lineStyle(StrokeStyle(lineWidth: 2))
          }
          if item.meanIncorrectLength > 0 {
            LineMark(
              x: .value("Step", item.step),
              y: .value("Tokens", item.meanIncorrectLength),
              series: .value("Series", "Wrong")
            )
            .foregroundStyle(DesignTokens.Colors.negativeCrimson)
            .lineStyle(StrokeStyle(lineWidth: 2))
          }
        }
      }
      .chartXAxisLabel("Step")
      .chartYAxisLabel("Tokens")
      .frame(height: 220)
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
