import AppKit
import MicroRLVRCore
import MicroRLVRMetal
import SwiftUI

enum Phase0CanvasMode: String, CaseIterable, Identifiable {
  case environmentProbe
  case designTokens

  var id: String { rawValue }

  var title: String {
    switch self {
    case .environmentProbe: "Environment Probe"
    case .designTokens: "Design Tokens"
    }
  }

  var systemImage: String {
    switch self {
    case .environmentProbe: "cpu"
    case .designTokens: "circle.lefthalf.filled"
    }
  }
}

struct LabChromeView: View {
  @Bindable var document: MicroRLVRExperimentDocument
  @Environment(\.undoManager) private var undoManager
  @AppStorage(ProbeSettings.pythonPathKey) private var configuredPythonPath = ProbeSettings.defaultPythonPath
  @AppStorage(ProbeSettings.starterModelIDKey) private var configuredStarterModelID = ProbeSettings.defaultStarterModelID

  @State private var memoryMonitor = MachMemoryMonitor()
  @State private var canvasMode: Phase0CanvasMode = .environmentProbe
  @State private var columnVisibility: NavigationSplitViewVisibility = .all
  @State private var probeReport: PythonEnvironmentReport?
  @State private var isProbing = false
  @State private var metalSummary = MetalCapabilities.probe()

  var body: some View {
    VStack(spacing: 0) {
      NavigationSplitView(columnVisibility: $columnVisibility) {
        LabSidebarView(
          document: document,
          canvasMode: $canvasMode,
          report: probeReport
        )
        .navigationSplitViewColumnWidth(min: 248, ideal: 272, max: 320)
        .background(GraphiteMaterialView(material: .sidebar, blendingMode: .behindWindow))
      } detail: {
        Group {
          switch canvasMode {
          case .environmentProbe:
            OnboardingProbeView(
              report: probeReport,
              isProbing: isProbing,
              metalMaxBufferBytes: metalSummary.maxBufferLengthBytes,
              onRunProbe: {
                Task { await runProbe() }
              },
              onChoosePython: choosePythonInterpreter,
              onResetPython: resetPythonInterpreter
            )
          case .designTokens:
            DesignSystemAuditView()
          }
        }
        .animation(DesignTokens.Motion.crispSpring, value: canvasMode)
      }
      .navigationSplitViewStyle(.balanced)
      .toolbar {
        ToolbarItem(placement: .navigation) {
          Text("Phase 0")
            .font(DesignTokens.Typography.monoLabel)
            .foregroundStyle(DesignTokens.Colors.positiveAmber)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(DesignTokens.Colors.controlWell, in: RoundedRectangle(cornerRadius: DesignTokens.Radii.sm, style: .continuous))
            .instrumentHairlineBorder(cornerRadius: DesignTokens.Radii.sm)
        }

        ToolbarItemGroup(placement: .primaryAction) {
          Button("Re-Probe", systemImage: "arrow.clockwise") {
            Task { await runProbe() }
          }
          .disabled(isProbing)
          .accessibilityLabel("Re-probe Python and Metal environment")
        }
      }

      MemoryStatusBarView(
        snapshot: memoryMonitor.latest,
        chipName: probeReport?.hardware.chipName
      )
    }
    .frame(minWidth: 980, minHeight: 620)
    .preferredColorScheme(.dark)
    .task {
      memoryMonitor.startPolling()
      await runProbe()
    }
    .onDisappear {
      memoryMonitor.stopPolling()
    }
    .onChange(of: configuredPythonPath) { _, _ in
      Task { await runProbe() }
    }
    .onChange(of: configuredStarterModelID) { _, newModelID in
      let oldModelID = document.recipe.modelID
      if oldModelID != newModelID && document.telemetry.isEmpty {
        document.recipe.modelID = newModelID
      }
      Task { await runProbe() }
    }
    .onChange(of: document.manifest.name) { oldValue, newValue in
      guard oldValue != newValue else { return }
      undoManager?.registerUndo(withTarget: document) { target in
        target.manifest.name = oldValue
      }
    }
    .onChange(of: document.recipe.algorithm) { oldValue, newValue in
      guard oldValue != newValue else { return }
      undoManager?.registerUndo(withTarget: document) { target in
        target.recipe.algorithm = oldValue
      }
    }
    .onReceive(NotificationCenter.default.publisher(for: .microRLVRRunProbe)) { _ in
      Task { await runProbe() }
    }
  }

  private func runProbe() async {
    guard !isProbing else { return }
    isProbing = true
    metalSummary = MetalCapabilities.probe()
    let probe = PythonEnvProbe(
      pythonPath: configuredPythonPath,
      starterModelID: configuredStarterModelID
    )
    let report = await probe.runProbe()
    withAnimation(DesignTokens.Motion.crispSpring) {
      probeReport = report
      isProbing = false
    }
    memoryMonitor.refresh()
  }

  private func choosePythonInterpreter() {
    let panel = NSOpenPanel()
    panel.title = "Select Python Executable"
    panel.canChooseFiles = true
    panel.canChooseDirectories = false
    panel.allowsMultipleSelection = false
    panel.showsHiddenFiles = true
    let parentURL = URL(filePath: configuredPythonPath).deletingLastPathComponent()
    if FileManager.default.fileExists(atPath: parentURL.path()) {
      panel.directoryURL = parentURL
    }
    if panel.runModal() == .OK, let url = panel.url {
      configuredPythonPath = url.path()
    }
  }

  private func resetPythonInterpreter() {
    configuredPythonPath = ProbeSettings.defaultPythonPath
  }
}

private struct LabSidebarView: View {
  @Bindable var document: MicroRLVRExperimentDocument
  @Binding var canvasMode: Phase0CanvasMode
  let report: PythonEnvironmentReport?

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: DesignTokens.Spacing.lg) {
        VStack(alignment: .leading, spacing: DesignTokens.Spacing.xs) {
          SectionEyebrow(title: "EXPERIMENT PACKAGE")
          TextField("Experiment name", text: $document.manifest.name)
            .font(DesignTokens.Typography.panelTitle)
            .textFieldStyle(.plain)
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .background(DesignTokens.Colors.controlWell, in: RoundedRectangle(cornerRadius: DesignTokens.Radii.sm, style: .continuous))
            .instrumentHairlineBorder(cornerRadius: DesignTokens.Radii.sm)

          HStack {
            Text(".microrlvr")
              .font(DesignTokens.Typography.monoLabel)
              .foregroundStyle(DesignTokens.Colors.textSecondary)
            Spacer()
            Text("schema v\(document.manifest.schemaVersion)")
              .font(DesignTokens.Typography.monoLabel)
              .foregroundStyle(DesignTokens.Colors.textTertiary)
          }
        }

        HorizontalHairline()

        VStack(alignment: .leading, spacing: DesignTokens.Spacing.xs) {
          SectionEyebrow(title: "WORKSPACE")
          ForEach(Phase0CanvasMode.allCases) { mode in
            SidebarNavRow(
              mode: mode,
              isSelected: canvasMode == mode,
              badge: mode == .environmentProbe ? probeBadge : nil,
              badgeColor: mode == .environmentProbe ? probeBadgeColor : DesignTokens.Colors.slateText
            ) {
              canvasMode = mode
            }
          }
        }

        HorizontalHairline()

        VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
          SectionEyebrow(title: "RECIPE SKELETON")

          VStack(alignment: .leading, spacing: 4) {
            Text("Algorithm")
              .font(DesignTokens.Typography.caption)
              .foregroundStyle(DesignTokens.Colors.textSecondary)
            Picker("Algorithm", selection: $document.recipe.algorithm) {
              ForEach(AlgorithmVariant.allCases) { variant in
                Text(variant.displayName).tag(variant)
              }
            }
            .pickerStyle(.menu)
            .labelsHidden()
          }

          VStack(alignment: .leading, spacing: 2) {
            Text("Base Model")
              .font(DesignTokens.Typography.caption)
              .foregroundStyle(DesignTokens.Colors.textSecondary)
            Text(document.recipe.modelID)
              .font(DesignTokens.Typography.monoLabel)
              .foregroundStyle(DesignTokens.Colors.textPrimary)
              .lineLimit(1)
              .truncationMode(.middle)
          }

          HStack {
            Text("Group G / Max L")
              .font(DesignTokens.Typography.caption)
              .foregroundStyle(DesignTokens.Colors.textSecondary)
            Spacer()
            Text("\(document.recipe.groupSize) / \(document.recipe.maxCompletionTokens)")
              .font(DesignTokens.Typography.monoLabel)
              .monoNumeric()
              .foregroundStyle(DesignTokens.Colors.textPrimary)
          }

          VStack(alignment: .leading, spacing: 4) {
            Text("Verifier Domains (Phase 1)")
              .font(DesignTokens.Typography.caption)
              .foregroundStyle(DesignTokens.Colors.textSecondary)
            ForEach(document.recipe.verifierOrder) { domain in
              HStack(spacing: 6) {
                Image(systemName: domain.systemImage)
                  .font(.system(size: 11))
                  .foregroundStyle(DesignTokens.Colors.slateText)
                  .frame(width: 14)
                  .accessibilityHidden(true)
                Text(domain.displayName)
                  .font(DesignTokens.Typography.caption)
                  .foregroundStyle(DesignTokens.Colors.textSecondary)
                Spacer()
              }
            }
          }
        }
      }
      .padding(DesignTokens.Spacing.md)
      .frame(maxWidth: .infinity, alignment: .leading)
    }
    .scrollContentBackground(.hidden)
  }

  private var probeBadge: String? {
    guard let report else { return nil }
    return report.isReadyForTraining ? "OK" : "!"
  }

  private var probeBadgeColor: Color {
    guard let report else { return DesignTokens.Colors.slateText }
    return report.isReadyForTraining ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.crimsonText
  }
}

private struct SidebarNavRow: View {
  let mode: Phase0CanvasMode
  let isSelected: Bool
  let badge: String?
  let badgeColor: Color
  let action: () -> Void

  var body: some View {
    Button(action: action) {
      HStack(spacing: 8) {
        Image(systemName: mode.systemImage)
          .font(.system(size: 12, weight: .medium))
          .foregroundStyle(isSelected ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.textSecondary)
          .frame(width: 16)
          .accessibilityHidden(true)
        Text(mode.title)
          .font(DesignTokens.Typography.body)
          .foregroundStyle(isSelected ? DesignTokens.Colors.textPrimary : DesignTokens.Colors.textSecondary)
        Spacer()
        if let badge {
          Text(badge)
            .font(DesignTokens.Typography.monoLabel)
            .foregroundStyle(badgeColor)
        }
      }
      .padding(.horizontal, 8)
      .padding(.vertical, 6)
      .frame(maxWidth: .infinity, alignment: .leading)
      .background(
        isSelected ? DesignTokens.Colors.controlWell : Color.clear,
        in: RoundedRectangle(cornerRadius: DesignTokens.Radii.sm, style: .continuous)
      )
      .contentShape(Rectangle())
    }
    .buttonStyle(.plain)
  }
}

public extension Notification.Name {
  static let microRLVRRunProbe = Notification.Name("microrlvr.runProbe")
}
