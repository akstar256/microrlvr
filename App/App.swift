import MicroRLVRCore
import SwiftUI

@main
struct AppDefinition: App {
  #if DEBUG
  @Environment(\.openWindow) private var openWindow
  #endif
  @FocusedValue(\.microRLVRCommands) private var activeCommands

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
          activeCommands?.exportReport()
        }
        .keyboardShortcut("e", modifiers: .command)
        .disabled(activeCommands == nil)
      }

      CommandMenu("Training") {
        Button("Start / Stop Training") {
          activeCommands?.toggleTraining()
        }
        .keyboardShortcut("r", modifiers: .command)
        .disabled(activeCommands == nil)

        Button("Pause / Resume Training") {
          activeCommands?.togglePause()
        }
        .keyboardShortcut("p", modifiers: [.command, .option])
        .disabled(activeCommands == nil)

        Divider()

        Button("Environment") {
          activeCommands?.selectMode(.environment)
        }
        .keyboardShortcut("1", modifiers: .command)
        .disabled(activeCommands == nil)

        Button("Rollout Field") {
          activeCommands?.selectMode(.rolloutField)
        }
        .keyboardShortcut("2", modifiers: .command)
        .disabled(activeCommands == nil)

        Button("Training Dynamics") {
          activeCommands?.selectMode(.trainingDynamics)
        }
        .keyboardShortcut("3", modifiers: .command)
        .disabled(activeCommands == nil)

        Button("Token Microscope") {
          activeCommands?.selectMode(.tokenMicroscope)
        }
        .keyboardShortcut("4", modifiers: .command)
        .disabled(activeCommands == nil)

        Button("Ablation Arena") {
          activeCommands?.selectMode(.ablationArena)
        }
        .keyboardShortcut("5", modifiers: .command)
        .disabled(activeCommands == nil)
      }

      CommandMenu("Environment") {
        Button("Re-Probe Environment") {
          activeCommands?.runProbe()
        }
        .keyboardShortcut("p", modifiers: [.command, .shift])
        .disabled(activeCommands == nil)
      }

      #if DEBUG
      CommandMenu("Developer") {
        Button("Design System Audit") {
          openWindow(id: DesignSystemAuditWindow.id)
        }
        .keyboardShortcut("d", modifiers: [.command, .option])
      }
      #endif

      CommandGroup(replacing: .help) {
        Button("Show Welcome Tour…") {
          activeCommands?.showWelcomeTour()
        }
        .disabled(activeCommands == nil)
      }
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
