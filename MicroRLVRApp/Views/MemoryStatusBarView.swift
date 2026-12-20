import MicroRLVRCore
import SwiftUI

struct MemoryStatusBarView: View {
  let monitor: MachMemoryMonitor
  let chipName: String?

  var body: some View {
    let snapshot = monitor.latest

    HStack(spacing: DesignTokens.Spacing.lg) {
      StatusPressureIndicator(level: snapshot.pressureLevel)

      Divider()
        .frame(height: 12)

      if let chipName, !chipName.isEmpty {
        Text(chipName)
          .font(DesignTokens.Typography.caption)
          .fontWeight(.medium)
          .foregroundStyle(DesignTokens.Colors.textPrimary)
          .lineLimit(1)
      }

      MemoryReadoutItem(
        label: "App",
        value: MemorySnapshot.formatMiB(snapshot.processFootprintBytes)
      )

      MemoryReadoutItem(
        label: "Wired",
        value: MemorySnapshot.formatGiB(snapshot.systemWiredBytes)
      )

      MemoryReadoutItem(
        label: "Metal",
        value: MemorySnapshot.formatMiB(snapshot.metalAllocatedBytes)
      )

      Spacer(minLength: DesignTokens.Spacing.sm)

      MemoryBudgetGauge(
        footprintBytes: max(snapshot.processFootprintBytes, snapshot.metalAllocatedBytes),
        workingSetBytes: snapshot.metalRecommendedWorkingSetBytes,
        budgetBytes: MemorySnapshot.targetTrainingBudgetBytes,
        pressureLevel: snapshot.pressureLevel
      )

      HStack(spacing: 4) {
        Text(MemorySnapshot.formatGiB(snapshot.physicalMemoryBytes, decimals: 0))
          .font(DesignTokens.Typography.monoLabel)
          .monoNumeric()
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Text("Unified")
          .font(DesignTokens.Typography.caption)
          .foregroundStyle(DesignTokens.Colors.textSecondary)
      }
      .lineLimit(1)
    }
    .padding(.horizontal, DesignTokens.Spacing.lg)
    .frame(height: 30)
    .background(.bar)
    .overlay(alignment: .top) {
      Divider()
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
      Text(level.label)
        .font(DesignTokens.Typography.caption)
        .fontWeight(.medium)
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
        .font(DesignTokens.Typography.caption)
        .foregroundStyle(DesignTokens.Colors.textSecondary)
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
    let fillFraction = min(1.0, max(0.02, Double(footprintBytes) / Double(ceiling)))
    let budgetFraction = min(1.0, Double(budgetBytes) / Double(ceiling))

    HStack(spacing: 6) {
      GeometryReader { proxy in
        ZStack(alignment: .leading) {
          Capsule()
            .fill(DesignTokens.Colors.controlWell)
          Capsule()
            .fill(fillColor)
            .frame(width: max(3, proxy.size.width * fillFraction))
          Rectangle()
            .fill(DesignTokens.Colors.positiveAmber)
            .frame(width: 1, height: 10)
            .offset(x: proxy.size.width * budgetFraction - 0.5)
        }
      }
      .frame(width: 96, height: 6)
      .accessibilityHidden(true)

      HStack(spacing: 3) {
        Text("Working Set")
          .font(DesignTokens.Typography.caption)
          .foregroundStyle(DesignTokens.Colors.textTertiary)
        Text(MemorySnapshot.formatGiB(workingSetBytes, decimals: 1))
          .font(DesignTokens.Typography.monoLabel)
          .monoNumeric()
          .foregroundStyle(DesignTokens.Colors.textSecondary)
      }
      .lineLimit(1)
    }
  }
}
