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
      VStack(alignment: .leading, spacing: DesignTokens.Spacing.lg) {
        ProbeHeaderSection(
          report: report,
          isProbing: isProbing,
          onRunProbe: onRunProbe
        )

        if let report {
          HardwareStripSection(
            hardware: report.hardware,
            metalDeviceName: report.metalDeviceName,
            metalWorkingSetBytes: report.metalRecommendedWorkingSetBytes,
            metalMaxBufferBytes: metalMaxBufferBytes
          )

          HStack(alignment: .top, spacing: DesignTokens.Spacing.md) {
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
              hubPath: PythonEnvProbe.defaultHuggingFaceHubURL().path()
            )
            .frame(width: 310, alignment: .leading)
          }

          ProbeIssuesSection(
            issues: report.issues,
            isReady: report.isReadyForTraining,
            timestamp: report.timestamp
          )
        } else {
          ProbeLoadingPanel(isProbing: isProbing, onRunProbe: onRunProbe)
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
  let onRunProbe: () -> Void

  private var statusLabel: String {
    if isProbing { return "PROBING" }
    guard let report else { return "IDLE" }
    if report.isReadyForTraining && report.issues.isEmpty { return "READY" }
    if report.isReadyForTraining { return "READY (WARNINGS)" }
    return "ACTION REQUIRED"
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
    HStack(alignment: .firstTextBaseline, spacing: DesignTokens.Spacing.md) {
      VStack(alignment: .leading, spacing: 4) {
        Text("Environment Probe")
          .font(.system(size: 20, weight: .semibold))
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Text("Pre-flight verification for Apple Silicon Unified Memory, Metal, uv/MLX runtime, and cached base weights.")
          .font(DesignTokens.Typography.body)
          .foregroundStyle(DesignTokens.Colors.textSecondary)
      }

      Spacer(minLength: DesignTokens.Spacing.md)

      HStack(spacing: DesignTokens.Spacing.sm) {
        HStack(spacing: 6) {
          if isProbing {
            ProgressView()
              .controlSize(.small)
          } else {
            Image(systemName: statusSymbol)
              .font(.system(size: 12, weight: .semibold))
              .foregroundStyle(statusGraphicColor)
              .accessibilityHidden(true)
          }
          Text(statusLabel)
            .font(DesignTokens.Typography.monoLabel)
            .foregroundStyle(statusTextColor)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: DesignTokens.Radii.sm, style: .continuous))
        .instrumentHairlineBorder(cornerRadius: DesignTokens.Radii.sm)

        Button("Re-Probe", systemImage: "arrow.clockwise", action: onRunProbe)
          .buttonStyle(.bordered)
          .controlSize(.regular)
          .disabled(isProbing)
      }
    }
  }
}

private struct HardwareStripSection: View {
  let hardware: AppleSiliconHardwareInfo
  let metalDeviceName: String?
  let metalWorkingSetBytes: UInt64
  let metalMaxBufferBytes: UInt64

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      SectionEyebrow(title: "HARDWARE & METAL")

      HStack(spacing: 0) {
        HardwareMetricCell(
          label: "PROCESSOR",
          value: hardware.chipName,
          caption: "\(hardware.logicalCoreCount) logical cores · \(hardware.isAppleSilicon ? "ARM64" : "Non-ARM")",
          accent: hardware.isAppleSilicon ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.crimsonText
        )
        VerticalHairline()
        HardwareMetricCell(
          label: "UNIFIED MEMORY",
          value: MemorySnapshot.formatGiB(hardware.physicalMemoryBytes, decimals: 1),
          caption: "Target training ceiling <= 12.0 GiB",
          accent: DesignTokens.Colors.textPrimary
        )
        VerticalHairline()
        HardwareMetricCell(
          label: "METAL DEVICE",
          value: metalDeviceName ?? "Unavailable",
          caption: "Working set \(MemorySnapshot.formatGiB(metalWorkingSetBytes, decimals: 2))",
          accent: metalDeviceName != nil ? DesignTokens.Colors.textPrimary : DesignTokens.Colors.crimsonText
        )
        VerticalHairline()
        HardwareMetricCell(
          label: "MAX BUFFER",
          value: MemorySnapshot.formatGiB(metalMaxBufferBytes, decimals: 2),
          caption: hardware.osVersionString,
          accent: DesignTokens.Colors.textPrimary
        )
      }
      .frame(maxWidth: .infinity)
      .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: DesignTokens.Radii.md, style: .continuous))
      .instrumentHairlineBorder()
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
        .font(DesignTokens.Typography.monoLabel)
        .foregroundStyle(DesignTokens.Colors.textTertiary)
      Text(value)
        .font(DesignTokens.Typography.monoReadout)
        .monoNumeric()
        .foregroundStyle(accent)
        .lineLimit(1)
        .truncationMode(.tail)
      Text(caption)
        .font(DesignTokens.Typography.caption)
        .monoNumeric()
        .foregroundStyle(DesignTokens.Colors.textSecondary)
        .lineLimit(1)
    }
    .padding(DesignTokens.Spacing.md)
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
      SectionEyebrow(title: "PYTHON & MLX ENVIRONMENT")

      VStack(alignment: .leading, spacing: 0) {
        EnvironmentKeyValueRow(
          label: "uv",
          value: uvPath ?? "Not found in standard paths or PATH",
          isOK: uvPath != nil,
          isOptional: true
        )
        HorizontalHairline()
        EnvironmentKeyValueRow(
          label: "Python",
          value: pythonVersion.map { "v\($0) · \(pythonPath)" } ?? pythonPath,
          isOK: pythonExists,
          isOptional: false
        )

        HorizontalHairline()

        HStack(spacing: DesignTokens.Spacing.sm) {
          Button("Choose Python…", systemImage: "folder", action: onChoosePython)
            .buttonStyle(.bordered)
            .controlSize(.small)
          if pythonPath != ProbeSettings.defaultPythonPath {
            Button("Reset Default", systemImage: "arrow.counterclockwise", action: onResetPython)
              .buttonStyle(.bordered)
              .controlSize(.small)
          }
          Spacer()
          Text("App Sandbox: Disabled (local subprocess)")
            .font(DesignTokens.Typography.monoLabel)
            .foregroundStyle(DesignTokens.Colors.textTertiary)
        }
        .padding(.horizontal, DesignTokens.Spacing.md)
        .padding(.vertical, DesignTokens.Spacing.sm)
        .background(DesignTokens.Colors.panelGraphite)

        HorizontalHairline()

        ForEach(Array(packages.enumerated()), id: \.element.id) { index, pkg in
          PackageStatusRow(package: pkg)
          if index < packages.count - 1 {
            HorizontalHairline()
          }
        }
      }
      .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: DesignTokens.Radii.md, style: .continuous))
      .instrumentHairlineBorder()
    }
  }
}

private struct EnvironmentKeyValueRow: View {
  let label: String
  let value: String
  let isOK: Bool
  let isOptional: Bool

  var body: some View {
    HStack(spacing: DesignTokens.Spacing.md) {
      Image(systemName: isOK ? "checkmark.circle" : (isOptional ? "exclamationmark.triangle" : "xmark.circle"))
        .font(.system(size: 13))
        .foregroundStyle(
          isOK
            ? DesignTokens.Colors.verifiedTeal
            : (isOptional ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.negativeCrimson)
        )
        .frame(width: 16)
        .accessibilityHidden(true)

      Text(label)
        .font(DesignTokens.Typography.body)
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
    .padding(.horizontal, DesignTokens.Spacing.md)
    .padding(.vertical, 10)
  }
}

private struct PackageStatusRow: View {
  let package: PythonPackageStatus

  var body: some View {
    HStack(spacing: DesignTokens.Spacing.md) {
      Image(systemName: package.isSatisfied ? "checkmark" : (package.isRequired ? "xmark" : "minus"))
        .font(.system(size: 11, weight: .semibold))
        .foregroundStyle(
          package.isSatisfied
            ? DesignTokens.Colors.verifiedTeal
            : (package.isRequired ? DesignTokens.Colors.negativeCrimson : DesignTokens.Colors.neutralSlate)
        )
        .frame(width: 16)
        .accessibilityHidden(true)

      Text(package.name)
        .font(DesignTokens.Typography.monoBody)
        .foregroundStyle(DesignTokens.Colors.textPrimary)

      if !package.isRequired {
        Text("optional")
          .font(DesignTokens.Typography.monoLabel)
          .foregroundStyle(DesignTokens.Colors.textTertiary)
      }

      Spacer()

      Text(package.installedVersion ?? "Missing")
        .font(DesignTokens.Typography.monoLabel)
        .monoNumeric()
        .foregroundStyle(
          package.isSatisfied
            ? DesignTokens.Colors.textSecondary
            : (package.isRequired ? DesignTokens.Colors.crimsonText : DesignTokens.Colors.slateText)
        )
    }
    .padding(.horizontal, DesignTokens.Spacing.md)
    .padding(.vertical, 8)
  }
}

private struct CachedModelsSection: View {
  let models: [CachedModelInfo]
  let hubPath: String

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      SectionEyebrow(title: "CACHED BASE MODELS")

      VStack(alignment: .leading, spacing: 0) {
        if models.isEmpty {
          VStack(alignment: .leading, spacing: DesignTokens.Spacing.xs) {
            Image(systemName: "externaldrive.badge.xmark")
              .font(.system(size: 18))
              .foregroundStyle(DesignTokens.Colors.positiveAmber)
              .accessibilityHidden(true)
            Text("No models found in cache")
              .font(DesignTokens.Typography.panelTitle)
              .foregroundStyle(DesignTokens.Colors.textPrimary)
            Text("Scanned \(hubPath). Download Qwen/Qwen2.5-1.5B-Instruct before Phase 2 smoke runs.")
              .font(DesignTokens.Typography.caption)
              .foregroundStyle(DesignTokens.Colors.textSecondary)
              .textSelection(.enabled)
          }
          .padding(DesignTokens.Spacing.md)
          .frame(maxWidth: .infinity, alignment: .leading)
        } else {
          ForEach(Array(models.enumerated()), id: \.element.id) { index, model in
            CachedModelRow(model: model)
            if index < models.count - 1 {
              HorizontalHairline()
            }
          }
        }
      }
      .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: DesignTokens.Radii.md, style: .continuous))
      .instrumentHairlineBorder()
    }
  }
}

private struct CachedModelRow: View {
  let model: CachedModelInfo

  var body: some View {
    VStack(alignment: .leading, spacing: 4) {
      HStack(alignment: .firstTextBaseline, spacing: DesignTokens.Spacing.sm) {
        Text(model.modelID)
          .font(DesignTokens.Typography.monoBody)
          .foregroundStyle(model.isStarterDefault ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.textPrimary)
          .lineLimit(1)
          .truncationMode(.middle)
        Spacer(minLength: 0)
        Text(MemorySnapshot.formatGiB(model.sizeBytes, decimals: 2))
          .font(DesignTokens.Typography.monoLabel)
          .monoNumeric()
          .foregroundStyle(DesignTokens.Colors.textSecondary)
      }

      HStack(spacing: DesignTokens.Spacing.sm) {
        if model.isStarterDefault {
          Text("STARTER DEFAULT")
            .font(DesignTokens.Typography.monoLabel)
            .foregroundStyle(DesignTokens.Colors.positiveAmber)
        } else {
          Text("CACHED")
            .font(DesignTokens.Typography.monoLabel)
            .foregroundStyle(DesignTokens.Colors.textTertiary)
        }
        Spacer()
      }
    }
    .padding(.horizontal, DesignTokens.Spacing.md)
    .padding(.vertical, 10)
    .accessibilityElement(children: .combine)
  }
}

private struct ProbeIssuesSection: View {
  let issues: [ProbeIssue]
  let isReady: Bool
  let timestamp: Date

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      HStack {
        SectionEyebrow(title: issues.isEmpty ? "DIAGNOSTIC STATUS" : "DETECTED ISSUES (\(issues.count))")
        Spacer()
        Text("Last probed \(timestamp, format: .dateTime.hour().minute().second())")
          .font(DesignTokens.Typography.monoLabel)
          .monoNumeric()
          .foregroundStyle(DesignTokens.Colors.textTertiary)
      }

      if issues.isEmpty {
        HStack(spacing: DesignTokens.Spacing.sm) {
          Image(systemName: "checkmark.circle")
            .foregroundStyle(DesignTokens.Colors.verifiedTeal)
            .accessibilityHidden(true)
          Text("All Phase 0 hardware, runtime, and model checks passed. Zero training metrics loaded prior to Phase 1/2 engine execution.")
            .font(DesignTokens.Typography.body)
            .foregroundStyle(DesignTokens.Colors.textSecondary)
          Spacer()
        }
        .padding(DesignTokens.Spacing.md)
        .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: DesignTokens.Radii.md, style: .continuous))
        .instrumentHairlineBorder()
      } else {
        VStack(spacing: 0) {
          ForEach(Array(issues.enumerated()), id: \.element.id) { index, issue in
            HStack(alignment: .top, spacing: DesignTokens.Spacing.sm) {
              Image(systemName: issue.severity == .error ? "xmark.octagon" : "exclamationmark.triangle")
                .foregroundStyle(
                  issue.severity == .error
                    ? DesignTokens.Colors.negativeCrimson
                    : DesignTokens.Colors.positiveAmber
                )
                .font(.system(size: 13))
                .padding(.top, 1)
                .accessibilityHidden(true)

              VStack(alignment: .leading, spacing: 2) {
                Text(issue.title)
                  .font(DesignTokens.Typography.panelTitle)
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
            .padding(DesignTokens.Spacing.md)
            if index < issues.count - 1 {
              HorizontalHairline()
            }
          }
        }
        .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: DesignTokens.Radii.md, style: .continuous))
        .instrumentHairlineBorder()
      }

      if !isReady {
        Text("Resolve required errors above or select a valid Python interpreter via Settings before advancing to Phase 1/2.")
          .font(DesignTokens.Typography.caption)
          .foregroundStyle(DesignTokens.Colors.textTertiary)
      }
    }
  }
}

private struct ProbeLoadingPanel: View {
  let isProbing: Bool
  let onRunProbe: () -> Void

  var body: some View {
    VStack(spacing: DesignTokens.Spacing.md) {
      if isProbing {
        ProgressView()
          .controlSize(.regular)
        Text("Inspecting Apple Silicon, Metal working set, Python/MLX stack, and Hugging Face cache…")
          .font(DesignTokens.Typography.body)
          .foregroundStyle(DesignTokens.Colors.textSecondary)
      } else {
        Image(systemName: "waveform.path.ecg")
          .font(.system(size: 28))
          .foregroundStyle(DesignTokens.Colors.slateText)
          .accessibilityHidden(true)
        Text("No probe recorded yet")
          .font(DesignTokens.Typography.panelTitle)
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Button("Run Environment Probe", systemImage: "play.fill", action: onRunProbe)
          .buttonStyle(.borderedProminent)
      }
    }
    .frame(maxWidth: .infinity)
    .padding(.vertical, 64)
    .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: DesignTokens.Radii.md, style: .continuous))
    .instrumentHairlineBorder()
  }
}

struct SectionEyebrow: View {
  let title: String

  var body: some View {
    Text(title)
      .font(DesignTokens.Typography.monoLabel)
      .tracking(0.8)
      .foregroundStyle(DesignTokens.Colors.textTertiary)
  }
}

struct HorizontalHairline: View {
  var body: some View {
    Rectangle()
      .fill(DesignTokens.Colors.hairline)
      .frame(height: 1)
  }
}

struct VerticalHairline: View {
  var body: some View {
    Rectangle()
      .fill(DesignTokens.Colors.hairline)
      .frame(width: 1)
  }
}
