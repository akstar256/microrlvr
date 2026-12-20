import AppKit
import MicroRLVRCore
import MicroRLVRMetal
import SwiftUI

enum WorkspaceSection: String, CaseIterable, Identifiable {
  case environment

  var id: String { rawValue }

  var title: String {
    switch self {
    case .environment: "Environment"
    }
  }

  var systemImage: String {
    switch self {
    case .environment: "cpu"
    }
  }
}

private struct UpcomingSectionItem: Identifiable {
  let id: String
  let title: String
  let systemImage: String
  let milestone: String
}

private let upcomingSections: [UpcomingSectionItem] = [
  UpcomingSectionItem(id: "field", title: "Rollout Field", systemImage: "waveform.path.ecg", milestone: "Phase 4"),
  UpcomingSectionItem(id: "dynamics", title: "Training Dynamics", systemImage: "chart.xyaxis.line", milestone: "Phase 4"),
  UpcomingSectionItem(id: "tokens", title: "Token Microscope", systemImage: "text.alignleft", milestone: "Phase 4"),
  UpcomingSectionItem(id: "arena", title: "Ablation Arena", systemImage: "square.split.2x1", milestone: "Phase 5"),
]

struct LabChromeView: View {
  @Bindable var document: MicroRLVRExperimentDocument
  @Environment(\.undoManager) private var undoManager
  @AppStorage(ProbeSettings.pythonPathKey) private var configuredPythonPath = ProbeSettings.defaultPythonPath
  @AppStorage(ProbeSettings.starterModelIDKey) private var configuredStarterModelID = ProbeSettings.defaultStarterModelID

  @State private var memoryMonitor = MachMemoryMonitor()
  @State private var selectedSection: WorkspaceSection? = .environment
  @State private var columnVisibility: NavigationSplitViewVisibility = .all
  @State private var isInspectorPresented = true
  @State private var probeReport: PythonEnvironmentReport?
  @State private var isProbing = false
  @State private var metalSummary = MetalCapabilities.probe()

  var body: some View {
    NavigationSplitView(columnVisibility: $columnVisibility) {
      LabSidebarView(
        selectedSection: $selectedSection,
        report: probeReport
      )
      .navigationSplitViewColumnWidth(min: 200, ideal: 224, max: 268)
    } detail: {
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
      .safeAreaInset(edge: .bottom, spacing: 0) {
        MemoryStatusBarView(
          snapshot: memoryMonitor.latest,
          chipName: probeReport?.hardware.chipName
        )
      }
      .inspector(isPresented: $isInspectorPresented) {
        RecipeInspectorView(document: document)
          .inspectorColumnWidth(min: 260, ideal: 280, max: 300)
      }
    }
    .navigationSplitViewStyle(.balanced)
    .navigationTitle(document.manifest.name)
    .navigationSubtitle(document.recipe.modelID)
    .toolbar {
      ToolbarItem(placement: .principal) {
        Picker("Workspace Mode", selection: $selectedSection) {
          ForEach(WorkspaceSection.allCases) { section in
            Text(section.title).tag(Optional(section))
          }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        .accessibilityLabel("Workspace mode")
      }

      ToolbarItemGroup(placement: .primaryAction) {
        Button("Re-Probe", systemImage: "arrow.clockwise") {
          Task { await runProbe() }
        }
        .disabled(isProbing)
        .help("Re-probe Python and Metal environment")
        .accessibilityLabel("Re-probe Python and Metal environment")

        Button("Inspector", systemImage: "sidebar.trailing") {
          isInspectorPresented.toggle()
        }
        .help("Show or hide recipe inspector")
        .accessibilityLabel("Show or hide recipe inspector")
      }
    }
    .frame(minWidth: 1020, minHeight: 640)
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
  @Binding var selectedSection: WorkspaceSection?
  let report: PythonEnvironmentReport?

  private var issueCount: Int {
    report?.issues.count ?? 0
  }

  var body: some View {
    List(selection: $selectedSection) {
      Section("Workspace") {
        ForEach(WorkspaceSection.allCases) { section in
          Label(section.title, systemImage: section.systemImage)
            .tag(Optional(section))
            .badge(issueCount)
        }
      }

      Section("Microscope") {
        ForEach(upcomingSections) { item in
          Label {
            HStack {
              Text(item.title)
              Spacer()
              Text(item.milestone)
                .font(.caption2)
                .foregroundStyle(.tertiary)
            }
          } icon: {
            Image(systemName: item.systemImage)
          }
          .foregroundStyle(.secondary)
          .disabled(true)
        }
      }
    }
    .listStyle(.sidebar)
  }
}

private struct RecipeInspectorView: View {
  @Bindable var document: MicroRLVRExperimentDocument

  var body: some View {
    Form {
      Section("Experiment") {
        TextField("Name", text: $document.manifest.name)
        LabeledContent("Package") {
          Text(".microrlvr")
            .font(DesignTokens.Typography.monoBody)
            .foregroundStyle(DesignTokens.Colors.textSecondary)
        }
        LabeledContent("Schema") {
          Text("v\(document.manifest.schemaVersion)")
            .font(DesignTokens.Typography.monoBody)
            .monoNumeric()
            .foregroundStyle(DesignTokens.Colors.textSecondary)
        }
      }

      Section("Recipe") {
        Picker("Algorithm", selection: $document.recipe.algorithm) {
          ForEach(AlgorithmVariant.allCases) { variant in
            Text(variant.displayName).tag(variant)
          }
        }
        .pickerStyle(.menu)

        LabeledContent("Base Model") {
          Text(document.recipe.modelID)
            .font(DesignTokens.Typography.monoLabel)
            .foregroundStyle(DesignTokens.Colors.textPrimary)
            .lineLimit(1)
            .truncationMode(.middle)
            .help(document.recipe.modelID)
        }

        LabeledContent("Group Size") {
          Text("\(document.recipe.groupSize)")
            .font(DesignTokens.Typography.monoBody)
            .monoNumeric()
        }

        LabeledContent("Max Length") {
          Text("\(document.recipe.maxCompletionTokens) tok")
            .font(DesignTokens.Typography.monoBody)
            .monoNumeric()
        }

        LabeledContent("Learning Rate") {
          Text(String(format: "%.1e", document.recipe.learningRate))
            .font(DesignTokens.Typography.monoBody)
            .monoNumeric()
        }

        LabeledContent("KL Beta") {
          Text(String(format: "%.3f", document.recipe.klCoefficient))
            .font(DesignTokens.Typography.monoBody)
            .monoNumeric()
        }

        LabeledContent("LoRA Rank") {
          Text("r=\(document.recipe.loraRank) · a=\(Int(document.recipe.loraAlpha))")
            .font(DesignTokens.Typography.monoBody)
            .monoNumeric()
        }
      }

      Section("Verifier Domains") {
        ForEach(document.recipe.verifierOrder) { domain in
          LabeledContent {
            Text("Phase 1")
              .font(DesignTokens.Typography.caption)
              .foregroundStyle(DesignTokens.Colors.textTertiary)
          } label: {
            Label(domain.displayName, systemImage: domain.systemImage)
          }
        }
      }
    }
    .formStyle(.grouped)
  }
}

public extension Notification.Name {
  static let microRLVRRunProbe = Notification.Name("microrlvr.runProbe")
}
