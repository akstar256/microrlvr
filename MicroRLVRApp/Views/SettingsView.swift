import AppKit
import MicroRLVRCore
import SwiftUI

struct SettingsView: View {
  @AppStorage(ProbeSettings.pythonPathKey) private var pythonPath = ProbeSettings.defaultPythonPath
  @AppStorage(ProbeSettings.starterModelIDKey) private var starterModelID = ProbeSettings.defaultStarterModelID

  var body: some View {
    Form {
      Section("Python & MLX Runtime") {
        LabeledContent("Interpreter Path") {
          TextField("Python path", text: $pythonPath)
            .font(DesignTokens.Typography.monoBody)
            .textFieldStyle(.roundedBorder)
            .labelsHidden()
        }

        HStack(spacing: DesignTokens.Spacing.sm) {
          Button("Choose Interpreter…", systemImage: "folder") {
            chooseInterpreter()
          }
          Button("Reset Default", systemImage: "arrow.counterclockwise") {
            pythonPath = ProbeSettings.defaultPythonPath
          }
          .disabled(pythonPath == ProbeSettings.defaultPythonPath)
        }

        Text("Points MicroRLVR to the pre-installed uv virtual environment containing mlx, mlx-lm, safetensors, sympy, and numpy.")
          .font(DesignTokens.Typography.caption)
          .foregroundStyle(DesignTokens.Colors.textTertiary)
      }

      Section("Starter Model") {
        LabeledContent("Default Model ID") {
          TextField("Hugging Face model ID", text: $starterModelID)
            .font(DesignTokens.Typography.monoBody)
            .textFieldStyle(.roundedBorder)
            .labelsHidden()
        }

        Text("Models are resolved directly from ~/.cache/huggingface/hub without duplicating base weights into memory.")
          .font(DesignTokens.Typography.caption)
          .foregroundStyle(DesignTokens.Colors.textTertiary)
      }
    }
    .formStyle(.grouped)
    .scrollContentBackground(.hidden)
    .background(DesignTokens.Colors.instrumentSurface)
    .frame(width: 520)
    .padding(.vertical, DesignTokens.Spacing.sm)
    .preferredColorScheme(.dark)
  }

  private func chooseInterpreter() {
    let panel = NSOpenPanel()
    panel.title = "Select Python Executable"
    panel.canChooseFiles = true
    panel.canChooseDirectories = false
    panel.allowsMultipleSelection = false
    panel.showsHiddenFiles = true
    let parentURL = URL(filePath: pythonPath).deletingLastPathComponent()
    if FileManager.default.fileExists(atPath: parentURL.path()) {
      panel.directoryURL = parentURL
    }
    if panel.runModal() == .OK, let url = panel.url {
      pythonPath = url.path()
    }
  }
}
