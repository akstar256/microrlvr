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
    .defaultSize(width: 1320, height: 820)
    .windowToolbarStyle(.unified)
    .commands {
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
