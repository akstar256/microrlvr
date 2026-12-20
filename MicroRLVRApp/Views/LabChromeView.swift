import AppKit
import MicroRLVRCore
import MicroRLVRMetal
import SwiftUI

public enum WorkspaceSection: String, CaseIterable, Identifiable, Sendable {
  case environment
  case rolloutField
  case trainingDynamics
  case tokenMicroscope

  public var id: String { rawValue }

  public var title: String {
    switch self {
    case .environment: "Environment"
    case .rolloutField: "Rollouts"
    case .trainingDynamics: "Dynamics"
    case .tokenMicroscope: "Tokens"
    }
  }

  public var sidebarTitle: String {
    switch self {
    case .environment: "Environment"
    case .rolloutField: "Rollout Field"
    case .trainingDynamics: "Training Dynamics"
    case .tokenMicroscope: "Token Microscope"
    }
  }

  public var systemImage: String {
    switch self {
    case .environment: "cpu"
    case .rolloutField: "waveform.path.ecg"
    case .trainingDynamics: "chart.xyaxis.line"
    case .tokenMicroscope: "text.alignleft"
    }
  }
}

struct LabChromeView: View {
  @Bindable var document: MicroRLVRExperimentDocument
  @Environment(\.undoManager) private var undoManager
  @AppStorage(ProbeSettings.pythonPathKey) private var configuredPythonPath = ProbeSettings.defaultPythonPath
  @AppStorage(ProbeSettings.starterModelIDKey) private var configuredStarterModelID = ProbeSettings.defaultStarterModelID

  @Namespace private var rolloutTransition
  @State private var memoryMonitor = MachMemoryMonitor()
  @State private var sessionStore = RLVRSessionStore()
  @State private var orchestrator: RLVRProcessOrchestrator?
  @State private var selectedSection: WorkspaceSection? = .environment
  @State private var columnVisibility: NavigationSplitViewVisibility = .all
  @State private var isInspectorPresented = true
  @State private var probeReport: PythonEnvironmentReport?
  @State private var isProbing = false
  @State private var metalSummary = MetalCapabilities.probe()
  @State private var launchErrorMessage: String?

  private var activeSection: WorkspaceSection {
    selectedSection ?? .environment
  }

  var body: some View {
    NavigationSplitView(columnVisibility: $columnVisibility) {
      LabSidebarView(
        selectedSection: $selectedSection,
        report: probeReport,
        alertCount: sessionStore.alerts.count
      )
      .navigationSplitViewColumnWidth(min: 204, ideal: 228, max: 272)
    } detail: {
      Group {
        switch activeSection {
        case .environment:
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
        case .rolloutField:
          RolloutFieldView(
            store: sessionStore,
            maxCompletionTokens: document.recipe.maxCompletionTokens,
            namespace: rolloutTransition,
            onInspectRollout: { sample in
              withAnimation(DesignTokens.Motion.crispSpring) {
                sessionStore.selectedRolloutID = sample.id
                selectedSection = .tokenMicroscope
              }
            },
            onStartTraining: {
              Task { await startTraining() }
            }
          )
        case .trainingDynamics:
          TrainingDynamicsView(
            store: sessionStore,
            klCeiling: max(0.08, document.recipe.klCoefficient * 3.0),
            onStartTraining: {
              Task { await startTraining() }
            }
          )
        case .tokenMicroscope:
          TokenMicroscopeView(
            store: sessionStore,
            namespace: rolloutTransition,
            onStartTraining: {
              Task { await startTraining() }
            }
          )
        }
      }
      .animation(DesignTokens.Motion.crispSpring, value: activeSection)
      .safeAreaInset(edge: .bottom, spacing: 0) {
        MemoryStatusBarView(
          snapshot: memoryMonitor.latest,
          chipName: probeReport?.hardware.chipName
        )
      }
      .inspector(isPresented: $isInspectorPresented) {
        RecipeInspectorView(
          document: document,
          cachedModels: probeReport?.cachedModels ?? [],
          isLocked: sessionStore.runState.isActive
        )
        .inspectorColumnWidth(min: 260, ideal: 280, max: 300)
      }
    }
    .navigationSplitViewStyle(.balanced)
    .navigationTitle(document.manifest.name)
    .navigationSubtitle("\(document.recipe.modelID) · \(sessionStore.runState.label)")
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
        if sessionStore.runState.isActive {
          Button(
            sessionStore.runState == .paused ? "Resume" : "Pause",
            systemImage: sessionStore.runState == .paused ? "play.fill" : "pause.fill"
          ) {
            Task { await togglePause() }
          }
          .help(sessionStore.runState == .paused ? "Resume training" : "Pause training")
          .accessibilityLabel(sessionStore.runState == .paused ? "Resume training" : "Pause training")

          Button("Stop", systemImage: "stop.fill") {
            Task { await stopTraining() }
          }
          .help("Stop training and save checkpoint")
          .accessibilityLabel("Stop training and save checkpoint")
        } else {
          Button("Start", systemImage: "play.fill") {
            Task { await startTraining() }
          }
          .help("Start MLX RLVR training run")
          .accessibilityLabel("Start MLX RLVR training run")
        }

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
    .alert("Unable to Start Training", isPresented: Binding(
      get: { launchErrorMessage != nil },
      set: { if !$0 { launchErrorMessage = nil } }
    )) {
      Button("OK", role: .cancel) { launchErrorMessage = nil }
    } message: {
      Text(launchErrorMessage ?? "")
    }
    .frame(minWidth: 1080, minHeight: 680)
    .preferredColorScheme(.dark)
    .task {
      sessionStore.attach(document: document)
      if orchestrator == nil {
        orchestrator = RLVRProcessOrchestrator(sessionStore: sessionStore)
      }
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
      if oldModelID != newModelID && document.telemetry.isEmpty && !sessionStore.runState.isActive {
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
    .onChange(of: document.recipe) { oldValue, newValue in
      guard oldValue != newValue else { return }
      undoManager?.registerUndo(withTarget: document) { target in
        target.recipe = oldValue
      }
    }
    .onReceive(NotificationCenter.default.publisher(for: .microRLVRRunProbe)) { _ in
      Task { await runProbe() }
    }
    .onReceive(NotificationCenter.default.publisher(for: .microRLVRToggleTraining)) { _ in
      Task {
        if sessionStore.runState.isActive {
          await stopTraining()
        } else {
          await startTraining()
        }
      }
    }
    .onReceive(NotificationCenter.default.publisher(for: .microRLVRTogglePause)) { _ in
      Task { await togglePause() }
    }
    .onReceive(NotificationCenter.default.publisher(for: .microRLVRSelectMode)) { note in
      if let mode = note.object as? WorkspaceSection {
        withAnimation(DesignTokens.Motion.crispSpring) {
          selectedSection = mode
        }
      }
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

  private func startTraining() async {
    if orchestrator == nil {
      orchestrator = RLVRProcessOrchestrator(sessionStore: sessionStore)
    }
    guard let orchestrator else { return }
    guard let engineSrc = ProbeSettings.resolveEngineSrcPath() else {
      launchErrorMessage = "Could not locate rlvr_engine/src. Configure it under Settings → Engine Source Override."
      return
    }
    guard FileManager.default.isExecutableFile(atPath: configuredPythonPath) else {
      launchErrorMessage = "Python interpreter not found at \(configuredPythonPath)."
      return
    }

    let outputDir = FileManager.default.temporaryDirectory
      .appending(path: "microrlvr-runs/\(document.manifest.experimentID.uuidString)")
    do {
      try await orchestrator.start(
        recipe: document.recipe,
        documentURL: nil,
        pythonPath: configuredPythonPath,
        engineSrcPath: engineSrc,
        datasetPath: document.recipe.datasetPath,
        outputDir: outputDir
      )
      withAnimation(DesignTokens.Motion.crispSpring) {
        selectedSection = .rolloutField
      }
    } catch {
      launchErrorMessage = error.localizedDescription
    }
  }

  private func togglePause() async {
    guard let orchestrator else { return }
    if sessionStore.runState == .paused {
      await orchestrator.resume()
    } else if sessionStore.runState == .running {
      await orchestrator.pause()
    }
  }

  private func stopTraining() async {
    guard let orchestrator else { return }
    await orchestrator.stop(gracePeriod: .seconds(3))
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
  let alertCount: Int

  private var issueCount: Int {
    report?.issues.count ?? 0
  }

  var body: some View {
    List(selection: $selectedSection) {
      Section("Workspace") {
        Label("Environment", systemImage: WorkspaceSection.environment.systemImage)
          .tag(Optional(WorkspaceSection.environment))
          .badge(issueCount)
      }

      Section("Microscope") {
        Label("Rollout Field", systemImage: WorkspaceSection.rolloutField.systemImage)
          .tag(Optional(WorkspaceSection.rolloutField))
          .badge(alertCount)
        Label("Training Dynamics", systemImage: WorkspaceSection.trainingDynamics.systemImage)
          .tag(Optional(WorkspaceSection.trainingDynamics))
        Label("Token Microscope", systemImage: WorkspaceSection.tokenMicroscope.systemImage)
          .tag(Optional(WorkspaceSection.tokenMicroscope))
        Label {
          HStack {
            Text("Ablation Arena")
            Spacer()
            Text("Phase 5")
              .font(.caption2)
              .foregroundStyle(.tertiary)
          }
        } icon: {
          Image(systemName: "square.split.2x1")
        }
        .foregroundStyle(.secondary)
        .disabled(true)
      }
    }
    .listStyle(.sidebar)
  }
}

public extension Notification.Name {
  static let microRLVRRunProbe = Notification.Name("microrlvr.runProbe")
  static let microRLVRToggleTraining = Notification.Name("microrlvr.toggleTraining")
  static let microRLVRTogglePause = Notification.Name("microrlvr.togglePause")
  static let microRLVRSelectMode = Notification.Name("microrlvr.selectMode")
}
