import MicroRLVRCore
import SwiftUI

@main
struct AppDefinition: App {
  #if DEBUG
  @Environment(\.openWindow) private var openWindow
  #endif

  var body: some Scene {
    DocumentGroup { document in
      LabChromeView(document: document)
    } makeDocument: { _, _ in
      MicroRLVRExperimentDocument(
        snapshot: ExperimentPackageSnapshot(
          manifest: ExperimentManifest(name: "Untitled Experiment"),
          recipe: RLVRRecipe(modelID: ProbeSettings.configuredStarterModelID)
        )
      )
    }
    .defaultSize(width: 1380, height: 860)
    .windowToolbarStyle(.unified)
    .commands {
      CommandGroup(after: .importExport) {
        Button("Export Benchmark Report…") {
          NotificationCenter.default.post(name: .microRLVRExportReport, object: nil)
        }
        .keyboardShortcut("e", modifiers: .command)
      }

      CommandMenu("Training") {
        Button("Start / Stop Training") {
          NotificationCenter.default.post(name: .microRLVRToggleTraining, object: nil)
        }
        .keyboardShortcut("r", modifiers: .command)

        Button("Pause / Resume Training") {
          NotificationCenter.default.post(name: .microRLVRTogglePause, object: nil)
        }
        .keyboardShortcut("p", modifiers: [.command, .option])

        Divider()

        Button("Environment") {
          NotificationCenter.default.post(name: .microRLVRSelectMode, object: WorkspaceSection.environment)
        }
        .keyboardShortcut("1", modifiers: .command)

        Button("Rollout Field") {
          NotificationCenter.default.post(name: .microRLVRSelectMode, object: WorkspaceSection.rolloutField)
        }
        .keyboardShortcut("2", modifiers: .command)

        Button("Training Dynamics") {
          NotificationCenter.default.post(name: .microRLVRSelectMode, object: WorkspaceSection.trainingDynamics)
        }
        .keyboardShortcut("3", modifiers: .command)

        Button("Token Microscope") {
          NotificationCenter.default.post(name: .microRLVRSelectMode, object: WorkspaceSection.tokenMicroscope)
        }
        .keyboardShortcut("4", modifiers: .command)

        Button("Ablation Arena") {
          NotificationCenter.default.post(name: .microRLVRSelectMode, object: WorkspaceSection.ablationArena)
        }
        .keyboardShortcut("5", modifiers: .command)
      }

      CommandMenu("Environment") {
        Button("Re-Probe Environment") {
          NotificationCenter.default.post(name: .microRLVRRunProbe, object: nil)
        }
        .keyboardShortcut("p", modifiers: [.command, .shift])
      }

      #if DEBUG
      CommandMenu("Developer") {
        Button("Design System Audit") {
          openWindow(id: DesignSystemAuditWindow.id)
        }
        .keyboardShortcut("d", modifiers: [.command, .option])
      }
      #endif
    }

    Settings {
      SettingsView()
    }

    #if DEBUG
    Window("Design System Audit", id: DesignSystemAuditWindow.id) {
      DesignSystemAuditView()
        .preferredColorScheme(.dark)
    }
    .defaultSize(width: 820, height: 700)
    #endif
  }
}

enum DesignSystemAuditWindow {
  static let id = "design-system-audit"
}
