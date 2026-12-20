import MicroRLVRCore
import SwiftUI

@main
struct AppDefinition: App {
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
    .defaultSize(width: 1280, height: 800)
    .commands {
      CommandMenu("Environment") {
        Button("Re-Probe Environment") {
          NotificationCenter.default.post(name: .microRLVRRunProbe, object: nil)
        }
        .keyboardShortcut("p", modifiers: [.command, .shift])
      }
    }

    Settings {
      SettingsView()
    }
  }
}
