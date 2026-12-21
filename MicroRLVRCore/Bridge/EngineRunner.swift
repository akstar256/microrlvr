import Foundation

public struct ExportManifestResult: Decodable, Equatable, Sendable {
  public let sourceModel: String
  public let adapterPath: String
  public let outputDir: String?
  public let merged: Bool
  public let fusedLoRALayers: Int?
  public let format: String

  enum CodingKeys: String, CodingKey {
    case sourceModel = "source_model"
    case adapterPath = "adapter_path"
    case outputDir = "output_dir"
    case merged
    case fusedLoRALayers = "fused_lora_layers"
    case format
  }
}

public enum EngineCommandError: LocalizedError, Sendable {
  case missingEnvironment(String)
  case commandFailed(Int32, String)
  case decodeFailed(String)

  public var errorDescription: String? {
    switch self {
    case .missingEnvironment(let detail): detail
    case .commandFailed(let code, let stderr):
      stderr.isEmpty ? "Engine exited with status \(code)." : "Engine exited (\(code)): \(stderr)"
    case .decodeFailed(let detail): "Failed to decode engine output: \(detail)"
    }
  }
}

public enum EngineRunner {
  public static func resolveAdapterDirectory(_ path: String) -> String {
    var isDirectory: ObjCBool = false
    let resolved: String
    if FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory), isDirectory.boolValue {
      resolved = path
    } else {
      resolved = URL(filePath: path).deletingLastPathComponent().path(percentEncoded: false)
    }
    var trimmed = resolved
    while trimmed.count > 1 && trimmed.hasSuffix("/") {
      trimmed.removeLast()
    }
    return trimmed
  }

  public static func runEval(
    modelID: String,
    domain: VerifierDomain,
    adapterPath: String?,
    compareBase: Bool = true,
    datasetPath: String? = nil,
    nSamples: Int = 4,
    maxTokens: Int = 256,
    pythonPath: String = ProbeSettings.configuredPythonPath,
    engineSrcPath: String? = ProbeSettings.resolveEngineSrcPath()
  ) async throws -> EvalComparisonReport {
    var args = [
      "-m", "rlvr_engine.cli", "eval",
      "--model", modelID,
      "--domain", domain.rawValue,
      "--split", "eval",
      "--k", "1,4",
      "--n-samples", "\(nSamples)",
      "--max-tokens", "\(maxTokens)",
      "--json",
    ]
    if let adapterPath, !adapterPath.isEmpty {
      let adapterDir = resolveAdapterDirectory(adapterPath)
      args.append(contentsOf: ["--adapter", adapterDir])
      if compareBase {
        args.append("--compare-base")
      }
    }
    if let datasetPath, !datasetPath.isEmpty {
      args.append(contentsOf: ["--dataset", datasetPath])
    }

    let output = try await runPythonJSON(
      arguments: args,
      pythonPath: pythonPath,
      engineSrcPath: engineSrcPath
    )
    do {
      return try JSONDecoder().decode(EvalComparisonReport.self, from: output)
    } catch {
      throw EngineCommandError.decodeFailed(error.localizedDescription)
    }
  }

  public static func runExport(
    modelID: String,
    adapterPath: String,
    outputDir: URL,
    mergeWeights: Bool = true,
    pythonPath: String = ProbeSettings.configuredPythonPath,
    engineSrcPath: String? = ProbeSettings.resolveEngineSrcPath()
  ) async throws -> ExportManifestResult {
    let adapterDir = resolveAdapterDirectory(adapterPath)

    var args = [
      "-m", "rlvr_engine.cli", "export",
      "--model", modelID,
      "--adapter", adapterDir,
      "--output", outputDir.path(percentEncoded: false),
      "--json",
    ]
    if mergeWeights {
      args.append("--merge-weights")
    }

    let output = try await runPythonJSON(
      arguments: args,
      pythonPath: pythonPath,
      engineSrcPath: engineSrcPath
    )
    do {
      return try JSONDecoder().decode(ExportManifestResult.self, from: output)
    } catch {
      throw EngineCommandError.decodeFailed(error.localizedDescription)
    }
  }

  private static func runPythonJSON(
    arguments: [String],
    pythonPath: String,
    engineSrcPath: String?
  ) async throws -> Data {
    guard FileManager.default.isExecutableFile(atPath: pythonPath) else {
      throw EngineCommandError.missingEnvironment("Python interpreter not found at \(pythonPath).")
    }
    guard let engineSrcPath else {
      throw EngineCommandError.missingEnvironment("Could not locate rlvr_engine/src. Configure it in Settings.")
    }

    let task = Task.detached(priority: .userInitiated) { () -> Result<Data, EngineCommandError> in
      let proc = Process()
      proc.executableURL = URL(filePath: pythonPath)
      proc.arguments = arguments

      var env = ProcessInfo.processInfo.environment
      env["PYTHONUNBUFFERED"] = "1"
      env["PYTHONDONTWRITEBYTECODE"] = "1"
      if let existing = env["PYTHONPATH"], !existing.isEmpty {
        env["PYTHONPATH"] = "\(engineSrcPath):\(existing)"
      } else {
        env["PYTHONPATH"] = engineSrcPath
      }
      proc.environment = env

      let drained: DrainedProcessResult
      do {
        drained = try ProcessPipeDrainer.runAndDrain(proc)
      } catch {
        return .failure(.missingEnvironment(error.localizedDescription))
      }

      let outData = drained.stdout
      let errData = drained.stderr

      guard drained.terminationStatus == 0 else {
        let errText = String(data: errData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return .failure(.commandFailed(drained.terminationStatus, errText))
      }

      // Trim any leading progress lines printed by huggingface_hub/mlx before the JSON object.
      if let text = String(data: outData, encoding: .utf8),
         let braceIndex = text.firstIndex(of: "{") {
        return .success(Data(text[braceIndex...].utf8))
      }
      return .success(outData)
    }

    switch await task.value {
    case .success(let data): return data
    case .failure(let error): throw error
    }
  }
}
