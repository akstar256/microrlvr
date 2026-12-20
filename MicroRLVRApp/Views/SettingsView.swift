import AppKit
import MicroRLVRCore
import SwiftUI

struct SettingsView: View {
  @AppStorage(ProbeSettings.pythonPathKey) private var pythonPath = ProbeSettings.defaultPythonPath
  @AppStorage(ProbeSettings.starterModelIDKey) private var starterModelID = ProbeSettings.defaultStarterModelID
  @AppStorage(ProbeSettings.engineSrcPathKey) private var engineSrcPath = ""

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

      Section("Engine Source Override") {
        LabeledContent("rlvr_engine/src") {
          TextField("Auto-detected", text: $engineSrcPath)
            .font(DesignTokens.Typography.monoBody)
            .textFieldStyle(.roundedBorder)
            .labelsHidden()
        }

        HStack(spacing: DesignTokens.Spacing.sm) {
          Button("Choose Folder…", systemImage: "folder") {
            chooseEngineSrc()
          }
          Button("Use Auto-Detect", systemImage: "arrow.counterclockwise") {
            engineSrcPath = ""
          }
          .disabled(engineSrcPath.isEmpty)
        }

        Text("Leave blank to auto-detect rlvr_engine/src from the app bundle or project workspace.")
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
    .frame(width: 540)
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
    if FileManager.default.fileExists(atPath: parentURL.path(percentEncoded: false)) {
      panel.directoryURL = parentURL
    }
    if panel.runModal() == .OK, let url = panel.url {
      pythonPath = url.path(percentEncoded: false)
    }
  }

  private func chooseEngineSrc() {
    let panel = NSOpenPanel()
    panel.title = "Select rlvr_engine/src Folder"
    panel.canChooseFiles = false
    panel.canChooseDirectories = true
    panel.allowsMultipleSelection = false
    if panel.runModal() == .OK, let url = panel.url {
      engineSrcPath = url.path(percentEncoded: false)
    }
  }
}
