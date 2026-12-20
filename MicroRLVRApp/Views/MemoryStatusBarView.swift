import MicroRLVRCore
import SwiftUI

struct MemoryStatusBarView: View {
  let snapshot: MemorySnapshot
  let chipName: String?

  var body: some View {
    HStack(spacing: DesignTokens.Spacing.lg) {
      StatusPressureIndicator(level: snapshot.pressureLevel)

      Divider()
        .frame(height: 12)
        .overlay(DesignTokens.Colors.hairline)

      if let chipName, !chipName.isEmpty {
        Text(chipName)
          .font(DesignTokens.Typography.monoLabel)
          .foregroundStyle(DesignTokens.Colors.textPrimary)
          .lineLimit(1)
      }

      MemoryReadoutItem(
        label: "APP",
        value: MemorySnapshot.formatMiB(snapshot.processFootprintBytes)
      )

      MemoryReadoutItem(
        label: "WIRED",
        value: MemorySnapshot.formatGiB(snapshot.systemWiredBytes)
      )

      MemoryReadoutItem(
        label: "METAL",
        value: MemorySnapshot.formatMiB(snapshot.metalAllocatedBytes)
      )

      Spacer(minLength: DesignTokens.Spacing.sm)

      MemoryBudgetGauge(
        footprintBytes: max(snapshot.processFootprintBytes, snapshot.metalAllocatedBytes),
        workingSetBytes: snapshot.metalRecommendedWorkingSetBytes,
        budgetBytes: MemorySnapshot.targetTrainingBudgetBytes,
        pressureLevel: snapshot.pressureLevel
      )

      Text("\(MemorySnapshot.formatGiB(snapshot.physicalMemoryBytes, decimals: 0)) UNIFIED")
        .font(DesignTokens.Typography.monoLabel)
        .monoNumeric()
        .foregroundStyle(DesignTokens.Colors.textSecondary)
        .lineLimit(1)
    }
    .padding(.horizontal, DesignTokens.Spacing.md)
    .frame(height: 28)
    .background(DesignTokens.Colors.instrumentSurface)
    .overlay(alignment: .top) {
      Rectangle()
        .fill(DesignTokens.Colors.hairline)
        .frame(height: 1)
    }
    .accessibilityElement(children: .combine)
    .accessibilityLabel("Unified Memory status")
  }
}

private struct StatusPressureIndicator: View {
  let level: MemorySnapshot.PressureLevel

  private var dotColor: Color {
    switch level {
    case .nominal: DesignTokens.Colors.verifiedTeal
    case .elevated: DesignTokens.Colors.positiveAmber
    case .critical: DesignTokens.Colors.negativeCrimson
    }
  }

  private var textColor: Color {
    switch level {
    case .nominal: DesignTokens.Colors.verifiedTeal
    case .elevated: DesignTokens.Colors.positiveAmber
    case .critical: DesignTokens.Colors.crimsonText
    }
  }

  var body: some View {
    HStack(spacing: 6) {
      Circle()
        .fill(dotColor)
        .frame(width: 6, height: 6)
        .accessibilityHidden(true)
      Text(level.label.uppercased())
        .font(DesignTokens.Typography.monoLabel)
        .foregroundStyle(textColor)
    }
  }
}

private struct MemoryReadoutItem: View {
  let label: String
  let value: String

  var body: some View {
    HStack(spacing: 4) {
      Text(label)
        .font(DesignTokens.Typography.monoLabel)
        .foregroundStyle(DesignTokens.Colors.textTertiary)
      Text(value)
        .font(DesignTokens.Typography.monoLabel)
        .monoNumeric()
        .foregroundStyle(DesignTokens.Colors.textPrimary)
    }
    .lineLimit(1)
  }
}

private struct MemoryBudgetGauge: View {
  let footprintBytes: UInt64
  let workingSetBytes: UInt64
  let budgetBytes: UInt64
  let pressureLevel: MemorySnapshot.PressureLevel

  private var fillColor: Color {
    switch pressureLevel {
    case .nominal: DesignTokens.Colors.verifiedTeal
    case .elevated: DesignTokens.Colors.positiveAmber
    case .critical: DesignTokens.Colors.negativeCrimson
    }
  }

  var body: some View {
    let ceiling = max(workingSetBytes, budgetBytes, 1)
    let fillFraction = min(1.0, max(0.015, Double(footprintBytes) / Double(ceiling)))
    let budgetFraction = min(1.0, Double(budgetBytes) / Double(ceiling))

    HStack(spacing: 6) {
      GeometryReader { proxy in
        ZStack(alignment: .leading) {
          RoundedRectangle(cornerRadius: 2, style: .continuous)
            .fill(DesignTokens.Colors.controlWell)
          RoundedRectangle(cornerRadius: 2, style: .continuous)
            .fill(fillColor)
            .frame(width: max(2, proxy.size.width * fillFraction))
          Rectangle()
            .fill(DesignTokens.Colors.positiveAmber)
            .frame(width: 1, height: 10)
            .offset(x: proxy.size.width * budgetFraction - 0.5)
        }
      }
      .frame(width: 96, height: 6)
      .accessibilityHidden(true)

      Text("WS \(MemorySnapshot.formatGiB(workingSetBytes, decimals: 1))")
        .font(DesignTokens.Typography.monoLabel)
        .monoNumeric()
        .foregroundStyle(DesignTokens.Colors.textTertiary)
        .lineLimit(1)
    }
  }
}
