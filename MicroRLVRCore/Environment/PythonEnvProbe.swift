import Foundation
import Metal

public struct AppleSiliconHardwareInfo: Equatable, Sendable {
  public let chipName: String
  public let physicalMemoryBytes: UInt64
  public let logicalCoreCount: Int
  public let isAppleSilicon: Bool
  public let osVersionString: String

  public init(
    chipName: String,
    physicalMemoryBytes: UInt64,
    logicalCoreCount: Int,
    isAppleSilicon: Bool,
    osVersionString: String
  ) {
    self.chipName = chipName
    self.physicalMemoryBytes = physicalMemoryBytes
    self.logicalCoreCount = logicalCoreCount
    self.isAppleSilicon = isAppleSilicon
    self.osVersionString = osVersionString
  }

  public var physicalMemoryGiB: Double {
    Double(physicalMemoryBytes) / 1_073_741_824.0
  }
}

public struct PythonPackageStatus: Equatable, Identifiable, Sendable {
  public var id: String { name }

  public let name: String
  public let installedVersion: String?
  public let isRequired: Bool

  public var isSatisfied: Bool {
    installedVersion != nil
  }

  public init(name: String, installedVersion: String?, isRequired: Bool) {
    self.name = name
    self.installedVersion = installedVersion
    self.isRequired = isRequired
  }
}

public struct CachedModelInfo: Equatable, Identifiable, Sendable {
  public var id: String { modelID }

  public let modelID: String
  public let localPath: String
  public let sizeBytes: UInt64
  public let isStarterDefault: Bool

  public init(modelID: String, localPath: String, sizeBytes: UInt64, isStarterDefault: Bool) {
    self.modelID = modelID
    self.localPath = localPath
    self.sizeBytes = sizeBytes
    self.isStarterDefault = isStarterDefault
  }

  public var sizeGiB: Double {
    Double(sizeBytes) / 1_073_741_824.0
  }
}

public struct ProbeIssue: Equatable, Identifiable, Sendable {
  public enum Severity: String, Sendable {
    case warning
    case error
  }

  public let id: String
  public let severity: Severity
  public let title: String
  public let detail: String

  public init(id: String, severity: Severity, title: String, detail: String) {
    self.id = id
    self.severity = severity
    self.title = title
    self.detail = detail
  }
}

public struct PythonEnvironmentReport: Equatable, Sendable {
  public let timestamp: Date
  public let hardware: AppleSiliconHardwareInfo
  public let uvPath: String?
  public let pythonPath: String
  public let pythonExists: Bool
  public let pythonVersion: String?
  public let packages: [PythonPackageStatus]
  public let cachedModels: [CachedModelInfo]
  public let metalDeviceName: String?
  public let metalRecommendedWorkingSetBytes: UInt64
  public let issues: [ProbeIssue]

  public var hasRequiredPackages: Bool {
    packages.filter(\.isRequired).allSatisfy(\.isSatisfied)
  }

  public var hasStarterModel: Bool {
    cachedModels.contains { $0.isStarterDefault }
  }

  public var isReadyForTraining: Bool {
    hardware.isAppleSilicon && pythonExists && hasRequiredPackages && !cachedModels.isEmpty
  }

  public init(
    timestamp: Date,
    hardware: AppleSiliconHardwareInfo,
    uvPath: String?,
    pythonPath: String,
    pythonExists: Bool,
    pythonVersion: String?,
    packages: [PythonPackageStatus],
    cachedModels: [CachedModelInfo],
    metalDeviceName: String?,
    metalRecommendedWorkingSetBytes: UInt64,
    issues: [ProbeIssue]
  ) {
    self.timestamp = timestamp
    self.hardware = hardware
    self.uvPath = uvPath
    self.pythonPath = pythonPath
    self.pythonExists = pythonExists
    self.pythonVersion = pythonVersion
    self.packages = packages
    self.cachedModels = cachedModels
    self.metalDeviceName = metalDeviceName
    self.metalRecommendedWorkingSetBytes = metalRecommendedWorkingSetBytes
    self.issues = issues
  }
}

public struct PythonEnvProbe: Sendable {
  public static let trackedPackages: [(name: String, isRequired: Bool)] = [
    ("mlx", true),
    ("mlx-lm", true),
    ("mlx-metal", true),
    ("safetensors", true),
    ("sympy", true),
    ("numpy", true),
    ("pytest", false),
  ]

  public let pythonPath: String
  public let starterModelID: String
  public let huggingFaceHubURL: URL
  public let uvCandidatePaths: [String]
  public let minimumModelBytes: UInt64
  public let requireSafetensors: Bool

  public init(
    pythonPath: String = ProbeSettings.defaultPythonPath,
    starterModelID: String = RLVRRecipe.defaultStarterModelID,
    huggingFaceHubURL: URL = PythonEnvProbe.defaultHuggingFaceHubURL(),
    uvCandidatePaths: [String] = PythonEnvProbe.defaultUVCandidatePaths(),
    minimumModelBytes: UInt64 = 10 * 1_048_576,
    requireSafetensors: Bool = true
  ) {
    self.pythonPath = pythonPath
    self.starterModelID = starterModelID
    self.huggingFaceHubURL = huggingFaceHubURL
    self.uvCandidatePaths = uvCandidatePaths
    self.minimumModelBytes = minimumModelBytes
    self.requireSafetensors = requireSafetensors
  }

  public static func defaultHuggingFaceHubURL() -> URL {
    FileManager.default.homeDirectoryForCurrentUser.appending(path: ".cache/huggingface/hub")
  }

  public static func defaultUVCandidatePaths() -> [String] {
    let home = FileManager.default.homeDirectoryForCurrentUser.path()
    var candidates = [
      "\(home).local/bin/uv",
      "/opt/homebrew/bin/uv",
      "/usr/local/bin/uv",
    ]
    if let envPath = ProcessInfo.processInfo.environment["PATH"] {
      for dir in envPath.split(separator: ":") {
        let candidate = "\(dir)/uv"
        if !candidates.contains(candidate) {
          candidates.append(candidate)
        }
      }
    }
    return candidates
  }

  public func probeHardware() -> AppleSiliconHardwareInfo {
    let chipName = Self.sysctlString("machdep.cpu.brand_string") ?? "Unknown CPU"
    let memBytes = Self.sysctlUInt64("hw.memsize") ?? ProcessInfo.processInfo.physicalMemory
    let cores = ProcessInfo.processInfo.activeProcessorCount
    #if arch(arm64)
    let isARM = true
    #else
    let isARM = false
    #endif
    let isApple = isARM || chipName.localizedCaseInsensitiveContains("Apple")
    let osVersion = ProcessInfo.processInfo.operatingSystemVersionString
    return AppleSiliconHardwareInfo(
      chipName: chipName,
      physicalMemoryBytes: memBytes,
      logicalCoreCount: cores,
      isAppleSilicon: isApple,
      osVersionString: osVersion
    )
  }

  public func findUV() -> String? {
    let fm = FileManager.default
    for path in uvCandidatePaths {
      let normalized = path.replacingOccurrences(of: "//", with: "/")
      if fm.isExecutableFile(atPath: normalized) {
        return normalized
      }
    }
    return nil
  }

  public func scanCachedModels() -> [CachedModelInfo] {
    let fm = FileManager.default
    guard let entries = try? fm.contentsOfDirectory(
      at: huggingFaceHubURL,
      includingPropertiesForKeys: [.isDirectoryKey],
      options: [.skipsHiddenFiles]
    ) else {
      return []
    }

    var models: [CachedModelInfo] = []
    for entry in entries {
      let name = entry.lastPathComponent
      guard name.hasPrefix("models--") else { continue }
      let suffix = String(name.dropFirst("models--".count))
      let components = suffix.components(separatedBy: "--")
      guard components.count >= 2 else { continue }
      let modelID = "\(components[0])/\(components.dropFirst().joined(separator: "--"))"
      let snapshotsDir = entry.appending(path: "snapshots")
      let (sizeBytes, hasSafetensors) = Self.directoryWeightStats(at: snapshotsDir)
      guard sizeBytes >= minimumModelBytes && (!requireSafetensors || hasSafetensors) else { continue }
      guard sizeBytes > 0 else { continue }
      models.append(
        CachedModelInfo(
          modelID: modelID,
          localPath: entry.path(),
          sizeBytes: sizeBytes,
          isStarterDefault: modelID == starterModelID
        )
      )
    }

    return models.sorted { lhs, rhs in
      if lhs.isStarterDefault != rhs.isStarterDefault {
        return lhs.isStarterDefault && !rhs.isStarterDefault
      }
      return lhs.modelID < rhs.modelID
    }
  }

  public func runProbe() async -> PythonEnvironmentReport {
    let task = Task.detached(priority: .userInitiated) { [self] in
      let hardware = probeHardware()
      let uvPath = findUV()
      let cachedModels = scanCachedModels()
      let metalDevice = MTLCreateSystemDefaultDevice()
      let metalName = metalDevice?.name
      let metalWorkingSet = metalDevice.map { UInt64($0.recommendedMaxWorkingSetSize) } ?? 0

      var issues: [ProbeIssue] = []
      if !hardware.isAppleSilicon {
        issues.append(
          ProbeIssue(
            id: "not-apple-silicon",
            severity: .error,
            title: "Apple Silicon required",
            detail: "Detected \(hardware.chipName). MLX GPU training requires M-series Apple Silicon."
          )
        )
      }
      if uvPath == nil {
        issues.append(
          ProbeIssue(
            id: "uv-missing",
            severity: .warning,
            title: "uv binary not found",
            detail: "Install uv or add it to PATH to manage the rlvr_engine Python environment."
          )
        )
      }

      let fm = FileManager.default
      let pythonExists = fm.isExecutableFile(atPath: pythonPath)
      var pythonVersion: String?
      var packages: [PythonPackageStatus] = Self.trackedPackages.map {
        PythonPackageStatus(name: $0.name, installedVersion: nil, isRequired: $0.isRequired)
      }

      if !pythonExists {
        let readableNote = fm.fileExists(atPath: pythonPath)
          ? "File exists but is not executable."
          : "No Python executable found at the configured path."
        issues.append(
          ProbeIssue(
            id: "python-missing",
            severity: .error,
            title: "Python environment missing",
            detail: "\(pythonPath) — \(readableNote)"
          )
        )
      } else {
        switch Self.inspectPython(at: pythonPath) {
        case .success(let inspection):
          pythonVersion = inspection.pythonVersion
          packages = Self.trackedPackages.map { entry in
            PythonPackageStatus(
              name: entry.name,
              installedVersion: inspection.versions[entry.name] ?? nil,
              isRequired: entry.isRequired
            )
          }
          for pkg in packages where pkg.isRequired && !pkg.isSatisfied {
            issues.append(
              ProbeIssue(
                id: "pkg-missing-\(pkg.name)",
                severity: .error,
                title: "Missing package: \(pkg.name)",
                detail: "Required by rlvr_engine for on-device MLX training and verification."
              )
            )
          }
          for pkg in packages where !pkg.isRequired && !pkg.isSatisfied {
            issues.append(
              ProbeIssue(
                id: "pkg-optional-\(pkg.name)",
                severity: .warning,
                title: "Optional package missing: \(pkg.name)",
                detail: "Install \(pkg.name) to run Python unit and math verification tests."
              )
            )
          }
        case .failure(let error):
          issues.append(
            ProbeIssue(
              id: "python-probe-failed",
              severity: .error,
              title: "Python inspection failed",
              detail: error.localizedDescription
            )
          )
        }
      }

      if cachedModels.isEmpty {
        issues.append(
          ProbeIssue(
            id: "models-missing",
            severity: .warning,
            title: "No cached Hugging Face models",
            detail: "Checked \(huggingFaceHubURL.path()). Download \(starterModelID) before running Phase 2+."
          )
        )
      } else if !cachedModels.contains(where: \.isStarterDefault) {
        issues.append(
          ProbeIssue(
            id: "starter-model-missing",
            severity: .warning,
            title: "Default model not cached",
            detail: "\(starterModelID) was not found in ~/.cache/huggingface/hub. Another cached model can be selected in Settings."
          )
        )
      }

      return PythonEnvironmentReport(
        timestamp: Date(),
        hardware: hardware,
        uvPath: uvPath,
        pythonPath: pythonPath,
        pythonExists: pythonExists,
        pythonVersion: pythonVersion,
        packages: packages,
        cachedModels: cachedModels,
        metalDeviceName: metalName,
        metalRecommendedWorkingSetBytes: metalWorkingSet,
        issues: issues
      )
    }
    return await task.value
  }

  private struct PythonInspectionPayload: Decodable {
    let pythonVersion: String
    let versions: [String: String?]
  }

  private enum ProbeError: LocalizedError {
    case nonZeroExit(Int32, String)
    case malformedOutput(String)
    case launchFailed(String)

    var errorDescription: String? {
      switch self {
      case .nonZeroExit(let code, let stderr):
        stderr.isEmpty ? "Python exited with status \(code)." : "Python exited (\(code)): \(stderr)"
      case .malformedOutput(let raw):
        "Unexpected probe output: \(raw)"
      case .launchFailed(let message):
        message
      }
    }
  }

  private static func inspectPython(at path: String) -> Result<PythonInspectionPayload, ProbeError> {
    let packageList = trackedPackages.map(\.name)
    let quotedPackages = packageList.map { "\"\($0)\"" }.joined(separator: ", ")
    let script = """
    import importlib.metadata as m, json, sys
    pkgs = [\(quotedPackages)]
    versions = {}
    for p in pkgs:
        try:
            versions[p] = m.version(p)
        except Exception:
            versions[p] = None
    print(json.dumps({"pythonVersion": sys.version.split()[0], "versions": versions}))
    """

    let process = Process()
    process.executableURL = URL(filePath: path)
    process.arguments = ["-I", "-c", script]

    let stdoutPipe = Pipe()
    let stderrPipe = Pipe()
    process.standardOutput = stdoutPipe
    process.standardError = stderrPipe

    do {
      try process.run()
    } catch {
      return .failure(.launchFailed(error.localizedDescription))
    }

    let stdoutData = stdoutPipe.fileHandleForReading.readDataToEndOfFile()
    let stderrData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()

    if process.terminationStatus != 0 {
      let errText = String(data: stderrData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
      return .failure(.nonZeroExit(process.terminationStatus, errText))
    }

    guard let payload = try? JSONDecoder().decode(PythonInspectionPayload.self, from: stdoutData) else {
      let raw = String(data: stdoutData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "<empty>"
      return .failure(.malformedOutput(raw))
    }
    return .success(payload)
  }

  private static func sysctlString(_ name: String) -> String? {
    var size = 0
    guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
    var buffer = [CChar](repeating: 0, count: size)
    guard sysctlbyname(name, &buffer, &size, nil, 0) == 0 else { return nil }
    let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
    return String(decoding: bytes, as: UTF8.self)
  }

  private static func sysctlUInt64(_ name: String) -> UInt64? {
    var value: UInt64 = 0
    var size = MemoryLayout<UInt64>.size
    guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
    return value
  }

  private static func directoryWeightStats(at url: URL) -> (bytes: UInt64, hasSafetensors: Bool) {
    let fm = FileManager.default
    guard let enumerator = fm.enumerator(
      at: url,
      includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey],
      options: []
    ) else {
      return (0, false)
    }

    var seenPaths = Set<String>()
    var total: UInt64 = 0
    var foundSafetensors = false
    for case let fileURL as URL in enumerator {
      if fileURL.pathExtension.lowercased() == "safetensors" {
        foundSafetensors = true
      }
      let resolved = fileURL.resolvingSymlinksInPath().standardizedFileURL
      guard seenPaths.insert(resolved.path()).inserted else { continue }
      if resolved.pathExtension.lowercased() == "safetensors" {
        foundSafetensors = true
      }
      guard let values = try? resolved.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
            values.isRegularFile == true,
            let fileSize = values.fileSize,
            fileSize > 0 else {
        continue
      }
      total += UInt64(fileSize)
    }
    return (total, foundSafetensors)
  }
}
