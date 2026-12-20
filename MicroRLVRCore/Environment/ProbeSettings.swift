import Foundation

public enum ProbeSettings {
  public static let defaultPythonPath = "/Users/ameykaulavkar/MicroRLVREnv/.venv/bin/python"
  public static let defaultStarterModelID = RLVRRecipe.defaultStarterModelID

  public static let pythonPathKey = "microrlvr.pythonInterpreterPath"
  public static let starterModelIDKey = "microrlvr.defaultStarterModelID"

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
}
