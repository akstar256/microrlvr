import AppKit
import MicroRLVRCore
import MicroRLVRMetal
import SwiftUI

public enum WorkspaceSection: String, CaseIterable, Identifiable, Hashable, Sendable {
  case environment
  case rolloutField
  case trainingDynamics
  case tokenMicroscope
  case ablationArena

  public var id: String { rawValue }

  public var title: String {
    switch self {
    case .environment: "Environment"
    case .rolloutField: "Rollouts"
    case .trainingDynamics: "Dynamics"
    case .tokenMicroscope: "Tokens"
    case .ablationArena: "Arena"
    }
  }

  public var sidebarTitle: String {
    switch self {
    case .environment: "Environment"
    case .rolloutField: "Rollout Field"
    case .trainingDynamics: "Training Dynamics"
    case .tokenMicroscope: "Token Microscope"
    case .ablationArena: "Ablation Arena"
    }
  }

  public var systemImage: String {
    switch self {
    case .environment: "cpu"
    case .rolloutField: "waveform.path.ecg"
    case .trainingDynamics: "chart.xyaxis.line"
    case .tokenMicroscope: "text.alignleft"
    case .ablationArena: "square.split.2x1"
    }
  }
}

@MainActor
final class WindowCommandHandler {
  var toggleTraining: () -> Void = {}
  var togglePause: () -> Void = {}
  var selectMode: (WorkspaceSection) -> Void = { _ in }
  var runProbe: () -> Void = {}
  var exportReport: () -> Void = {}
  var showWelcomeTour: () -> Void = {}
}

extension FocusedValues {
  @Entry var microRLVRCommands: WindowCommandHandler?
}

struct LabChromeView: View {
  @Bindable var document: MicroRLVRExperimentDocument
  @Environment(\.undoManager) private var undoManager
  @AppStorage(ProbeSettings.pythonPathKey) private var configuredPythonPath = ProbeSettings.defaultPythonPath
  @AppStorage(ProbeSettings.starterModelIDKey) private var configuredStarterModelID = ProbeSettings.defaultStarterModelID
  @AppStorage("microrlvr.hasCompletedOnboarding") private var hasCompletedOnboarding = false

  @Namespace private var rolloutTransition
  @State private var memoryMonitor = MachMemoryMonitor()
  @State private var sessionStore = RLVRSessionStore()
  @State private var orchestrator: RLVRProcessOrchestrator?
  @State private var selectedSection: WorkspaceSection = .environment
  @State private var columnVisibility: NavigationSplitViewVisibility = .all
  @State private var isInspectorPresented = true
  @State private var isOnboardingPresented = false
  @State private var probeReport: PythonEnvironmentReport?
  @State private var isProbing = false
  @State private var metalSummary = MetalCapabilities.probe()
  @State private var recoverySheetContext: RecoverySheetContext?
  @State private var lastDismissedPressureLevel: MemorySnapshot.PressureLevel = .nominal
  @State private var commandHandler = WindowCommandHandler()

  private var subtitleText: String {
    if sessionStore.runState.isActive, let status = sessionStore.statusMessage, !status.isEmpty {
      return "\(document.recipe.modelID) · \(status)"
    }
    return "\(document.recipe.modelID) · \(sessionStore.runState.label)"
  }

  var body: some View {
    NavigationSplitView(columnVisibility: $columnVisibility) {
      LabSidebarView(
        selectedSection: $selectedSection,
        issueCount: probeReport?.issues.count ?? 0,
        alertCount: sessionStore.alerts.count,
        savedRunsCount: document.savedRuns.count
      )
      .navigationSplitViewColumnWidth(min: 204, ideal: 228, max: 272)
    } detail: {
      Group {
        switch selectedSection {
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
        case .ablationArena:
          AblationArenaView(
            document: document,
            store: sessionStore,
            configuredPythonPath: configuredPythonPath,
            onPinCurrentRun: pinCurrentRun,
            onExportReport: exportBenchmarkReport
          )
        }
      }
      .safeAreaInset(edge: .bottom, spacing: 0) {
        MemoryStatusBarView(
          monitor: memoryMonitor,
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
    .navigationSubtitle(subtitleText)
    .focusedSceneValue(\.microRLVRCommands, commandHandler)
    .toolbar {
      ToolbarItem(placement: .principal) {
        Picker("Workspace Mode", selection: $selectedSection) {
          ForEach(WorkspaceSection.allCases) { section in
            Text(section.title).tag(section)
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
    .sheet(isPresented: $isOnboardingPresented) {
      OnboardingTourView(
        probeReport: probeReport,
        metalSummary: metalSummary,
        isProbing: isProbing,
        currentRecipe: document.recipe,
        onRunProbe: {
          Task { await runProbe() }
        },
        onChoosePython: choosePythonInterpreter,
        onApplyPreset: { preset in
          preset.apply(
            to: &document.recipe,
            cachedModels: probeReport?.cachedModels ?? [],
            defaultModelID: configuredStarterModelID
          )
        },
        onComplete: {
          hasCompletedOnboarding = true
          isOnboardingPresented = false
        }
      )
    }
    .sheet(item: $recoverySheetContext) { context in
      RecoverySheetView(
        context: context,
        onLowerGroupSize: {
          document.recipe.groupSize = max(2, document.recipe.groupSize / 2)
          recoverySheetContext = nil
        },
        onHalveMaxTokens: {
          document.recipe.maxCompletionTokens = max(128, document.recipe.maxCompletionTokens / 2)
          recoverySheetContext = nil
        },
        onReduceLoRALayers: {
          document.recipe.loraNumLayers = max(2, document.recipe.loraNumLayers / 2)
          recoverySheetContext = nil
        },
        onDismiss: {
          lastDismissedPressureLevel = memoryMonitor.pressureLevel
          recoverySheetContext = nil
        }
      )
    }
    .frame(minWidth: 1120, minHeight: 700)
    .preferredColorScheme(.dark)
    .task {
      sessionStore.attach(document: document)
      if orchestrator == nil {
        orchestrator = RLVRProcessOrchestrator(sessionStore: sessionStore)
      }
      wireCommandHandler()
      memoryMonitor.startPolling()
      if !hasCompletedOnboarding {
        isOnboardingPresented = true
      }
      await runProbe()
    }
    .onDisappear {
      memoryMonitor.stopPolling()
      if sessionStore.runState.isActive, let activeOrchestrator = orchestrator {
        Task {
          await activeOrchestrator.stop(gracePeriod: .seconds(2))
        }
      }
    }
    .onChange(of: sessionStore.runState) { _, newState in
      if case .failed(let message) = newState {
        recoverySheetContext = RecoverySheetContext(
          isOOM: message.localizedCaseInsensitiveContains("memory") || message.localizedCaseInsensitiveContains("oom"),
          title: "Training Process Failed",
          message: message
        )
      }
    }
    .onChange(of: memoryMonitor.pressureLevel) { _, newLevel in
      if newLevel == .critical && lastDismissedPressureLevel != .critical && recoverySheetContext == nil {
        recoverySheetContext = RecoverySheetContext(
          isOOM: true,
          title: "Critical Unified Memory Pressure",
          message: "Active memory is approaching the Metal working set limit. Lower Group Size, Max Tokens, or LoRA Layers to stay under 12 GiB."
        )
      } else if newLevel != .critical {
        lastDismissedPressureLevel = newLevel
      }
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
    .onChange(of: document.savedRuns) { oldValue, newValue in
      guard oldValue != newValue else { return }
      undoManager?.registerUndo(withTarget: document) { target in
        target.savedRuns = oldValue
      }
    }
  }

  private func wireCommandHandler() {
    commandHandler.toggleTraining = {
      Task {
        if sessionStore.runState.isActive {
          await stopTraining()
        } else {
          await startTraining()
        }
      }
    }
    commandHandler.togglePause = {
      Task { await togglePause() }
    }
    commandHandler.selectMode = { mode in
      selectedSection = mode
    }
    commandHandler.runProbe = {
      Task { await runProbe() }
    }
    commandHandler.exportReport = {
      exportBenchmarkReport()
    }
    commandHandler.showWelcomeTour = {
      isOnboardingPresented = true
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

  private func checkpointDirectory() throws -> URL {
    let fm = FileManager.default
    let appSupport = try fm.url(
      for: .applicationSupportDirectory,
      in: .userDomainMask,
      appropriateFor: nil,
      create: true
    )
    let dir = appSupport
      .appending(path: "MicroRLVR/Checkpoints/\(document.manifest.experimentID.uuidString)", directoryHint: .isDirectory)
    try fm.createDirectory(at: dir, withIntermediateDirectories: true)
    return dir
  }

  private func startTraining() async {
    if orchestrator == nil {
      orchestrator = RLVRProcessOrchestrator(sessionStore: sessionStore)
    }
    guard let orchestrator else { return }
    guard let engineSrc = ProbeSettings.resolveEngineSrcPath() else {
      recoverySheetContext = RecoverySheetContext(
        isOOM: false,
        title: "Engine Source Not Found",
        message: "Could not locate rlvr_engine/src. Configure it under Settings → Engine Source Override."
      )
      return
    }
    guard FileManager.default.isExecutableFile(atPath: configuredPythonPath) else {
      recoverySheetContext = RecoverySheetContext(
        isOOM: false,
        title: "Python Environment Missing",
        message: "Python interpreter not found at \(configuredPythonPath)."
      )
      return
    }

    do {
      let outputDir = try checkpointDirectory()
      try await orchestrator.start(
        recipe: document.recipe,
        documentURL: nil,
        pythonPath: configuredPythonPath,
        engineSrcPath: engineSrc,
        datasetPath: document.recipe.datasetPath,
        outputDir: outputDir
      )
      selectedSection = .rolloutField
    } catch {
      recoverySheetContext = RecoverySheetContext(
        isOOM: false,
        title: "Unable to Start Training",
        message: error.localizedDescription
      )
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

  private func pinCurrentRun() {
    guard !sessionStore.telemetry.isEmpty else { return }
    let index = document.savedRuns.count + 1
    let run = AblationRun(
      name: "\(document.recipe.algorithm.shortLabel) #\(index)",
      algorithm: document.recipe.algorithm,
      modelID: document.recipe.modelID,
      domain: document.recipe.activeDomain,
      recipe: document.recipe,
      telemetry: sessionStore.telemetry,
      alerts: sessionStore.alerts,
      checkpointPath: sessionStore.lastCheckpointPath
    )
    document.savedRuns.append(run)
  }

  private func exportBenchmarkReport() {
    let panel = NSOpenPanel()
    panel.title = "Export Benchmark Report Folder"
    panel.prompt = "Export"
    panel.canChooseFiles = false
    panel.canChooseDirectories = true
    panel.canCreateDirectories = true
    guard panel.runModal() == .OK, let folderURL = panel.url else { return }

    do {
      let bundle = try BenchmarkReportExporter.generate(
        experimentName: document.manifest.name,
        recipe: document.recipe,
        runs: document.savedRuns,
        activeTelemetry: sessionStore.telemetry,
        activeAlerts: sessionStore.alerts
      )
      try bundle.write(to: folderURL)
    } catch {
      recoverySheetContext = RecoverySheetContext(
        isOOM: false,
        title: "Report Export Failed",
        message: error.localizedDescription
      )
    }
  }

  private func choosePythonInterpreter() {
    let panel = NSOpenPanel()
    panel.title = "Select Python Executable"
    panel.canChooseFiles = true
    panel.canChooseDirectories = false
    panel.allowsMultipleSelection = false
    panel.showsHiddenFiles = true
    let parentURL = URL(filePath: configuredPythonPath).deletingLastPathComponent()
    if FileManager.default.fileExists(atPath: parentURL.path(percentEncoded: false)) {
      panel.directoryURL = parentURL
    }
    if panel.runModal() == .OK, let url = panel.url {
      configuredPythonPath = url.path(percentEncoded: false)
    }
  }

  private func resetPythonInterpreter() {
    configuredPythonPath = ProbeSettings.defaultPythonPath
  }
}

private struct RecoverySheetContext: Identifiable {
  let id = UUID()
  let isOOM: Bool
  let title: String
  let message: String
}

private struct RecoverySheetView: View {
  let context: RecoverySheetContext
  let onLowerGroupSize: () -> Void
  let onHalveMaxTokens: () -> Void
  let onReduceLoRALayers: () -> Void
  let onDismiss: () -> Void

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.lg) {
      HStack(spacing: DesignTokens.Spacing.sm) {
        Image(systemName: context.isOOM ? "memorychip" : "exclamationmark.triangle.fill")
          .font(.title2)
          .foregroundStyle(context.isOOM ? DesignTokens.Colors.negativeCrimson : DesignTokens.Colors.positiveAmber)
          .accessibilityHidden(true)
        Text(context.title)
          .font(.title3.weight(.semibold))
          .foregroundStyle(DesignTokens.Colors.textPrimary)
      }

      Text(context.message)
        .font(.body)
        .foregroundStyle(DesignTokens.Colors.textSecondary)
        .textSelection(.enabled)

      VStack(alignment: .leading, spacing: DesignTokens.Spacing.xs) {
        Text("Quick Recovery Actions")
          .font(.headline)
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        HStack(spacing: DesignTokens.Spacing.sm) {
          Button("Halve Group Size (G)", action: onLowerGroupSize)
            .buttonStyle(.bordered)
          Button("Halve Max Tokens (L)", action: onHalveMaxTokens)
            .buttonStyle(.bordered)
          Button("Reduce LoRA Layers", action: onReduceLoRALayers)
            .buttonStyle(.bordered)
        }
      }

      HStack {
        Spacer()
        Button("Dismiss", action: onDismiss)
          .buttonStyle(.borderedProminent)
          .keyboardShortcut(.defaultAction)
      }
    }
    .padding(DesignTokens.Spacing.xl)
    .frame(width: 480)
    .background(DesignTokens.Colors.instrumentSurface)
    .preferredColorScheme(.dark)
  }
}

private struct LabSidebarView: View {
  @Binding var selectedSection: WorkspaceSection
  let issueCount: Int
  let alertCount: Int
  let savedRunsCount: Int

  private let workspaceSections: [WorkspaceSection] = [.environment]
  private let microscopeSections: [WorkspaceSection] = [
    .rolloutField,
    .trainingDynamics,
    .tokenMicroscope,
    .ablationArena,
  ]

  private var selectionAdapter: Binding<WorkspaceSection?> {
    Binding<WorkspaceSection?>(
      get: { selectedSection },
      set: { if let value = $0 { selectedSection = value } }
    )
  }

  private func badgeCount(for section: WorkspaceSection) -> Int {
    switch section {
    case .environment: issueCount
    case .rolloutField: alertCount
    case .trainingDynamics, .tokenMicroscope: 0
    case .ablationArena: savedRunsCount
    }
  }

  var body: some View {
    List(selection: selectionAdapter) {
      Section("Workspace") {
        ForEach(workspaceSections, id: \.self) { section in
          Label(section.sidebarTitle, systemImage: section.systemImage)
            .badge(badgeCount(for: section))
            .tag(section)
        }
      }

      Section("Microscope") {
        ForEach(microscopeSections, id: \.self) { section in
          Label(section.sidebarTitle, systemImage: section.systemImage)
            .badge(badgeCount(for: section))
            .tag(section)
        }
      }
    }
    .listStyle(.sidebar)
  }
}
