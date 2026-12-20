import Foundation

public enum ProbeSettings {
  public static var defaultPythonPath: String {
    FileManager.default.homeDirectoryForCurrentUser
      .appending(path: "MicroRLVREnv/.venv/bin/python")
      .path(percentEncoded: false)
  }

  public static let defaultStarterModelID = RLVRRecipe.defaultStarterModelID

  public static let pythonPathKey = "microrlvr.pythonInterpreterPath"
  public static let starterModelIDKey = "microrlvr.defaultStarterModelID"
  public static let engineSrcPathKey = "microrlvr.engineSrcPath"

  public static var configuredPythonPath: String {
    let stored = UserDefaults.standard.string(forKey: pythonPathKey)?.trimmingCharacters(in: .whitespacesAndNewlines)
    if let stored, !stored.isEmpty {
      return stored
    }
    return defaultPythonPath
  }

  public static var configuredStarterModelID: String {
    let stored = UserDefaults.standard.string(forKey: starterModelIDKey)?.trimmingCharacters(in: .whitespacesAndNewlines)
    if let stored, !stored.isEmpty {
      return stored
    }
    return defaultStarterModelID
  }

  public static var configuredEngineSrcPath: String? {
    let stored = UserDefaults.standard.string(forKey: engineSrcPathKey)?.trimmingCharacters(in: .whitespacesAndNewlines)
    if let stored, !stored.isEmpty {
      return stored
    }
    return nil
  }

  /// Auto-resolves `rlvr_engine/src` from Settings override, app bundle resources, or ancestor directories.
  public static func resolveEngineSrcPath() -> String? {
    let fm = FileManager.default
    func isValidEngineRoot(_ candidate: URL) -> Bool {
      fm.fileExists(atPath: candidate.appending(path: "rlvr_engine/trainer.py").path(percentEncoded: false))
    }

    if let override = configuredEngineSrcPath {
      let url = URL(filePath: override)
      if isValidEngineRoot(url) {
        return url.path(percentEncoded: false)
      }
    }

    if let resourceURL = Bundle.main.resourceURL {
      let bundled = resourceURL.appending(path: "rlvr_engine/src")
      if isValidEngineRoot(bundled) {
        return bundled.path(percentEncoded: false)
      }
    }

    if let envOverride = ProcessInfo.processInfo.environment["MICRORLVR_ENGINE_SRC"] {
      let url = URL(filePath: envOverride)
      if isValidEngineRoot(url) {
        return url.path(percentEncoded: false)
      }
    }

    let searchSeeds = [
      URL(filePath: fm.currentDirectoryPath),
      Bundle.main.bundleURL,
      URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent(),
    ]
    for seed in searchSeeds {
      var cursor = seed.standardizedFileURL
      for _ in 0..<8 {
        let candidate = cursor.appending(path: "rlvr_engine/src")
        if isValidEngineRoot(candidate) {
          return candidate.path(percentEncoded: false)
        }
        let parent = cursor.deletingLastPathComponent()
        if parent.path(percentEncoded: false) == cursor.path(percentEncoded: false) { break }
        cursor = parent
      }
    }
    return nil
  }
}
