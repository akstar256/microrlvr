import MicroRLVRCore
import SwiftUI

struct OnboardingProbeView: View {
  let report: PythonEnvironmentReport?
  let isProbing: Bool
  let metalMaxBufferBytes: UInt64
  let onRunProbe: () -> Void
  let onChoosePython: () -> Void
  let onResetPython: () -> Void

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 20) {
        ProbeHeaderSection(
          report: report,
          isProbing: isProbing
        )

        if let report {
          HardwareCardSection(
            hardware: report.hardware,
            metalDeviceName: report.metalDeviceName,
            metalWorkingSetBytes: report.metalRecommendedWorkingSetBytes,
            metalMaxBufferBytes: metalMaxBufferBytes
          )

          HStack(alignment: .top, spacing: DesignTokens.Spacing.lg) {
            RuntimePackagesSection(
              uvPath: report.uvPath,
              pythonPath: report.pythonPath,
              pythonExists: report.pythonExists,
              pythonVersion: report.pythonVersion,
              packages: report.packages,
              onChoosePython: onChoosePython,
              onResetPython: onResetPython
            )
            .frame(maxWidth: .infinity, alignment: .leading)

            CachedModelsSection(
              models: report.cachedModels,
              hubPath: PythonEnvProbe.defaultHuggingFaceHubURL().path(percentEncoded: false)
            )
            .frame(width: 288, alignment: .leading)
          }

          DiagnosticsSection(
            issues: report.issues,
            isReady: report.isReadyForTraining,
            timestamp: report.timestamp
          )
        } else {
          ProbeLoadingCard(isProbing: isProbing, onRunProbe: onRunProbe)
        }
      }
      .padding(DesignTokens.Spacing.xl)
      .frame(maxWidth: .infinity, alignment: .leading)
    }
    .background(DesignTokens.Colors.canvasVoid)
  }
}

private struct ProbeHeaderSection: View {
  let report: PythonEnvironmentReport?
  let isProbing: Bool

  private var statusTitle: String {
    if isProbing { return "Scanning Environment…" }
    guard let report else { return "Awaiting Probe" }
    if report.isReadyForTraining && report.issues.isEmpty { return "Environment Ready" }
    if report.isReadyForTraining { return "Ready with Warnings" }
    return "Action Required"
  }

  private var statusSymbol: String {
    if isProbing { return "arrow.clockwise" }
    guard let report else { return "circle.dashed" }
    if report.isReadyForTraining && report.issues.isEmpty { return "checkmark.shield" }
    if report.isReadyForTraining { return "exclamationmark.triangle" }
    return "xmark.octagon"
  }

  private var statusGraphicColor: Color {
    if isProbing { return DesignTokens.Colors.positiveAmber }
    guard let report else { return DesignTokens.Colors.neutralSlate }
    if report.isReadyForTraining && report.issues.isEmpty { return DesignTokens.Colors.verifiedTeal }
    if report.isReadyForTraining { return DesignTokens.Colors.positiveAmber }
    return DesignTokens.Colors.negativeCrimson
  }

  private var statusTextColor: Color {
    if isProbing { return DesignTokens.Colors.positiveAmber }
    guard let report else { return DesignTokens.Colors.slateText }
    if report.isReadyForTraining && report.issues.isEmpty { return DesignTokens.Colors.verifiedTeal }
    if report.isReadyForTraining { return DesignTokens.Colors.positiveAmber }
    return DesignTokens.Colors.crimsonText
  }

  var body: some View {
    HStack(alignment: .center, spacing: DesignTokens.Spacing.md) {
      VStack(alignment: .leading, spacing: 3) {
        Text("Environment Probe")
          .font(.title2.weight(.semibold))
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Text("Verifies Apple Silicon Unified Memory, Metal limits, the local Python/MLX runtime, and cached base models.")
          .font(.subheadline)
          .foregroundStyle(DesignTokens.Colors.textSecondary)
      }

      Spacer(minLength: DesignTokens.Spacing.md)

      HStack(spacing: 6) {
        if isProbing {
          ProgressView()
            .controlSize(.small)
        } else {
          Image(systemName: statusSymbol)
            .font(.subheadline.weight(.medium))
            .foregroundStyle(statusGraphicColor)
            .accessibilityHidden(true)
        }
        Text(statusTitle)
          .font(.subheadline.weight(.medium))
          .foregroundStyle(statusTextColor)
      }
      .padding(.horizontal, 12)
      .padding(.vertical, 6)
      .background(DesignTokens.Colors.instrumentSurface, in: Capsule())
      .overlay {
        Capsule()
          .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
      }
    }
  }
}

private struct HardwareCardSection: View {
  let hardware: AppleSiliconHardwareInfo
  let metalDeviceName: String?
  let metalWorkingSetBytes: UInt64
  let metalMaxBufferBytes: UInt64

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      Text("Hardware & Metal")
        .font(.headline)
        .foregroundStyle(DesignTokens.Colors.textPrimary)

      HStack(spacing: 0) {
        HardwareMetricCell(
          label: "Processor",
          value: hardware.chipName,
          caption: "\(hardware.logicalCoreCount) logical cores · \(hardware.isAppleSilicon ? "ARM64" : "Non-ARM")",
          accent: hardware.isAppleSilicon ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.crimsonText
        )
        Divider()
          .padding(.vertical, 12)
        HardwareMetricCell(
          label: "Unified Memory",
          value: MemorySnapshot.formatGiB(hardware.physicalMemoryBytes, decimals: 1),
          caption: "Target ceiling ≤ 12.0 GiB",
          accent: DesignTokens.Colors.textPrimary
        )
        Divider()
          .padding(.vertical, 12)
        HardwareMetricCell(
          label: "Metal Device",
          value: metalDeviceName ?? "Unavailable",
          caption: "Working set \(MemorySnapshot.formatGiB(metalWorkingSetBytes, decimals: 2))",
          accent: metalDeviceName != nil ? DesignTokens.Colors.textPrimary : DesignTokens.Colors.crimsonText
        )
        Divider()
          .padding(.vertical, 12)
        HardwareMetricCell(
          label: "Max Buffer",
          value: MemorySnapshot.formatGiB(metalMaxBufferBytes, decimals: 2),
          caption: hardware.osVersionString,
          accent: DesignTokens.Colors.textPrimary
        )
      }
      .frame(maxWidth: .infinity)
      .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: 12, style: .continuous)
          .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
      }
    }
  }
}

private struct HardwareMetricCell: View {
  let label: String
  let value: String
  let caption: String
  let accent: Color

  var body: some View {
    VStack(alignment: .leading, spacing: 4) {
      Text(label)
        .font(.subheadline)
        .foregroundStyle(DesignTokens.Colors.textSecondary)
      Text(value)
        .font(DesignTokens.Typography.monoReadout)
        .monoNumeric()
        .foregroundStyle(accent)
        .lineLimit(1)
        .truncationMode(.tail)
      Text(caption)
        .font(.caption)
        .monoNumeric()
        .foregroundStyle(DesignTokens.Colors.textTertiary)
        .lineLimit(1)
    }
    .padding(.horizontal, DesignTokens.Spacing.lg)
    .padding(.vertical, 14)
    .frame(maxWidth: .infinity, alignment: .leading)
  }
}

private struct RuntimePackagesSection: View {
  let uvPath: String?
  let pythonPath: String
  let pythonExists: Bool
  let pythonVersion: String?
  let packages: [PythonPackageStatus]
  let onChoosePython: () -> Void
  let onResetPython: () -> Void

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      HStack {
        Text("Python & MLX Runtime")
          .font(.headline)
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Spacer()
        HStack(spacing: DesignTokens.Spacing.sm) {
          Button("Choose Python…", systemImage: "folder", action: onChoosePython)
            .buttonStyle(.bordered)
            .controlSize(.small)
          if pythonPath != ProbeSettings.defaultPythonPath {
            Button("Reset Default", systemImage: "arrow.counterclockwise", action: onResetPython)
              .buttonStyle(.bordered)
              .controlSize(.small)
          }
        }
      }

      VStack(alignment: .leading, spacing: 0) {
        RuntimePathRow(
          label: "uv",
          value: uvPath ?? "Not found in standard paths or PATH",
          isOK: uvPath != nil,
          isOptional: true
        )
        Divider()
          .padding(.leading, DesignTokens.Spacing.lg)
        RuntimePathRow(
          label: "Python",
          value: pythonVersion.map { "v\($0) · \(pythonPath)" } ?? pythonPath,
          isOK: pythonExists,
          isOptional: false
        )

        Divider()

        // Native SwiftUI VStack + fixed-column HStack rows eliminate NSTableView hitches and GridRow per-cell background gaps.
        VStack(alignment: .leading, spacing: 0) {
          HStack(spacing: 16) {
            Text("Package")
              .font(.caption.weight(.semibold))
              .foregroundStyle(DesignTokens.Colors.textSecondary)
              .frame(maxWidth: .infinity, alignment: .leading)
            Text("Status")
              .font(.caption.weight(.semibold))
              .foregroundStyle(DesignTokens.Colors.textSecondary)
              .frame(width: 120, alignment: .leading)
            Text("Version")
              .font(.caption.weight(.semibold))
              .foregroundStyle(DesignTokens.Colors.textSecondary)
              .frame(width: 96, alignment: .trailing)
          }
          .padding(.horizontal, DesignTokens.Spacing.lg)
          .padding(.vertical, 8)
          .background(DesignTokens.Colors.panelGraphite, in: Rectangle())

          Divider()

          ForEach(Array(packages.enumerated()), id: \.element.id) { index, pkg in
            HStack(spacing: 16) {
              HStack(spacing: 6) {
                Text(pkg.name)
                  .font(DesignTokens.Typography.monoBody)
                  .foregroundStyle(DesignTokens.Colors.textPrimary)
                if !pkg.isRequired {
                  Text("Optional")
                    .font(.caption2)
                    .foregroundStyle(DesignTokens.Colors.textTertiary)
                }
              }
              .frame(maxWidth: .infinity, alignment: .leading)

              HStack(spacing: 6) {
                Image(systemName: pkg.isSatisfied ? "checkmark.circle.fill" : (pkg.isRequired ? "xmark.circle.fill" : "minus.circle"))
                  .font(.caption)
                  .foregroundStyle(
                    pkg.isSatisfied
                      ? DesignTokens.Colors.verifiedTeal
                      : (pkg.isRequired ? DesignTokens.Colors.negativeCrimson : DesignTokens.Colors.neutralSlate)
                  )
                  .accessibilityHidden(true)
                Text(pkg.isSatisfied ? "Installed" : (pkg.isRequired ? "Missing" : "Not Installed"))
                  .font(.subheadline)
                  .foregroundStyle(
                    pkg.isSatisfied
                      ? DesignTokens.Colors.textSecondary
                      : (pkg.isRequired ? DesignTokens.Colors.crimsonText : DesignTokens.Colors.slateText)
                  )
              }
              .frame(width: 120, alignment: .leading)

              Text(pkg.installedVersion ?? "—")
                .font(DesignTokens.Typography.monoLabel)
                .monoNumeric()
                .foregroundStyle(DesignTokens.Colors.textSecondary)
                .frame(width: 96, alignment: .trailing)
            }
            .padding(.horizontal, DesignTokens.Spacing.lg)
            .padding(.vertical, 8)
            .background(index.isMultiple(of: 2) ? Color.clear : DesignTokens.Colors.panelGraphite.opacity(0.45), in: Rectangle())

            if index < packages.count - 1 {
              Divider()
                .padding(.leading, DesignTokens.Spacing.lg)
            }
          }
        }
      }
      .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
      .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: 12, style: .continuous)
          .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
      }
    }
  }
}

private struct RuntimePathRow: View {
  let label: String
  let value: String
  let isOK: Bool
  let isOptional: Bool

  var body: some View {
    HStack(spacing: DesignTokens.Spacing.md) {
      Image(systemName: isOK ? "checkmark.circle" : (isOptional ? "exclamationmark.triangle" : "xmark.circle"))
        .font(.subheadline)
        .foregroundStyle(
          isOK
            ? DesignTokens.Colors.verifiedTeal
            : (isOptional ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.negativeCrimson)
        )
        .frame(width: 16)
        .accessibilityHidden(true)

      Text(label)
        .font(.subheadline.weight(.medium))
        .foregroundStyle(DesignTokens.Colors.textSecondary)
        .frame(width: 56, alignment: .leading)

      Text(value)
        .font(DesignTokens.Typography.monoBody)
        .foregroundStyle(isOK ? DesignTokens.Colors.textPrimary : (isOptional ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.crimsonText))
        .lineLimit(1)
        .truncationMode(.middle)
        .textSelection(.enabled)

      Spacer(minLength: 0)
    }
    .padding(.horizontal, DesignTokens.Spacing.lg)
    .padding(.vertical, 10)
  }
}

private struct CachedModelsSection: View {
  let models: [CachedModelInfo]
  let hubPath: String

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      Text("Cached Base Models")
        .font(.headline)
        .foregroundStyle(DesignTokens.Colors.textPrimary)

      VStack(alignment: .leading, spacing: 0) {
        if models.isEmpty {
          ContentUnavailableView {
            Label("No Cached Models", systemImage: "externaldrive.badge.xmark")
          } description: {
            Text("Scanned \(hubPath). Download Qwen/Qwen2.5-1.5B-Instruct before starting training.")
          }
          .padding(.vertical, DesignTokens.Spacing.lg)
          .frame(maxWidth: .infinity)
        } else {
          ForEach(Array(models.enumerated()), id: \.element.id) { index, model in
            CachedModelRow(model: model)
            if index < models.count - 1 {
              Divider()
                .padding(.leading, DesignTokens.Spacing.lg)
            }
          }
        }
      }
      .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: 12, style: .continuous)
          .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
      }
    }
  }
}

private struct CachedModelRow: View {
  let model: CachedModelInfo

  var body: some View {
    VStack(alignment: .leading, spacing: 3) {
      HStack(alignment: .firstTextBaseline, spacing: DesignTokens.Spacing.sm) {
        Text(model.modelID)
          .font(DesignTokens.Typography.monoBody)
          .foregroundStyle(model.isStarterDefault ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.textPrimary)
          .lineLimit(1)
          .truncationMode(.middle)
          .help(model.modelID)
        Spacer(minLength: 0)
        Text(MemorySnapshot.formatGiB(model.sizeBytes, decimals: 2))
          .font(DesignTokens.Typography.monoLabel)
          .monoNumeric()
          .foregroundStyle(DesignTokens.Colors.textSecondary)
      }

      Text(model.isStarterDefault ? "Starter Default" : "Cached")
        .font(.caption)
        .foregroundStyle(model.isStarterDefault ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.textTertiary)
    }
    .padding(.horizontal, DesignTokens.Spacing.lg)
    .padding(.vertical, 10)
    .accessibilityElement(children: .combine)
  }
}

private struct DiagnosticsSection: View {
  let issues: [ProbeIssue]
  let isReady: Bool
  let timestamp: Date

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      HStack(alignment: .firstTextBaseline) {
        Text(issues.isEmpty ? "Diagnostics" : "Detected Issues (\(issues.count))")
          .font(.headline)
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Spacer()
        HStack(spacing: 4) {
          Text("Checked")
            .font(.caption)
            .foregroundStyle(DesignTokens.Colors.textTertiary)
          Text(timestamp, format: .dateTime.hour().minute().second())
            .font(DesignTokens.Typography.monoLabel)
            .monoNumeric()
            .foregroundStyle(DesignTokens.Colors.textTertiary)
        }
      }

      if issues.isEmpty {
        HStack(spacing: DesignTokens.Spacing.sm) {
          Image(systemName: "checkmark.circle.fill")
            .foregroundStyle(DesignTokens.Colors.verifiedTeal)
            .accessibilityHidden(true)
          Text("Hardware, Python/MLX runtime, and cached model checks passed. Ready for on-device MLX training.")
            .font(.subheadline)
            .foregroundStyle(DesignTokens.Colors.textSecondary)
          Spacer()
        }
        .padding(DesignTokens.Spacing.lg)
        .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay {
          RoundedRectangle(cornerRadius: 12, style: .continuous)
            .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
        }
      } else {
        VStack(spacing: 0) {
          ForEach(Array(issues.enumerated()), id: \.element.id) { index, issue in
            HStack(alignment: .top, spacing: DesignTokens.Spacing.sm) {
              Image(systemName: issue.severity == .error ? "xmark.octagon.fill" : "exclamationmark.triangle.fill")
                .foregroundStyle(
                  issue.severity == .error
                    ? DesignTokens.Colors.negativeCrimson
                    : DesignTokens.Colors.positiveAmber
                )
                .font(.subheadline)
                .padding(.top, 1)
                .accessibilityHidden(true)

              VStack(alignment: .leading, spacing: 2) {
                Text(issue.title)
                  .font(.subheadline.weight(.semibold))
                  .foregroundStyle(
                    issue.severity == .error
                      ? DesignTokens.Colors.crimsonText
                      : DesignTokens.Colors.positiveAmber
                  )
                Text(issue.detail)
                  .font(DesignTokens.Typography.monoBody)
                  .foregroundStyle(DesignTokens.Colors.textSecondary)
                  .textSelection(.enabled)
              }
              Spacer()
            }
            .padding(DesignTokens.Spacing.lg)
            if index < issues.count - 1 {
              Divider()
                .padding(.leading, DesignTokens.Spacing.lg)
            }
          }
        }
        .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay {
          RoundedRectangle(cornerRadius: 12, style: .continuous)
            .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
        }
      }

      if !isReady {
        Text("Resolve required errors or choose a valid Python interpreter in Settings before starting training.")
          .font(.caption)
          .foregroundStyle(DesignTokens.Colors.textTertiary)
      }
    }
  }
}

private struct ProbeLoadingCard: View {
  let isProbing: Bool
  let onRunProbe: () -> Void

  var body: some View {
    VStack(spacing: DesignTokens.Spacing.md) {
      if isProbing {
        ProgressView()
          .controlSize(.regular)
        Text("Inspecting Apple Silicon, Metal working set, Python/MLX runtime, and cached models…")
          .font(.subheadline)
          .foregroundStyle(DesignTokens.Colors.textSecondary)
      } else {
        ContentUnavailableView {
          Label("No Probe Recorded", systemImage: "waveform.path.ecg")
        } description: {
          Text("Run the environment probe to verify local hardware and MLX dependencies.")
        } actions: {
          Button("Run Probe", action: onRunProbe)
            .buttonStyle(.borderedProminent)
        }
      }
    }
    .frame(maxWidth: .infinity)
    .padding(.vertical, 56)
    .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    .overlay {
      RoundedRectangle(cornerRadius: 12, style: .continuous)
        .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
    }
  }
}
