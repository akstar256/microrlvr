import Foundation
import MicroRLVRCore
import Testing

struct PythonEnvProbeTests {
  @Test func `Detects Apple Silicon, Unified Memory, uv, MLX stack, and starter model`() async {
    let probe = PythonEnvProbe()
    let report = await probe.runProbe()

    #expect(report.hardware.isAppleSilicon)
    #expect(report.hardware.physicalMemoryBytes >= 8 * 1_073_741_824)
    #expect(report.hardware.logicalCoreCount > 0)
    #expect(report.uvPath != nil)
    #expect(report.pythonExists)
    #expect(report.pythonVersion != nil)
    #expect(report.hasRequiredPackages)
    #expect(report.metalDeviceName != nil)
    #expect(report.metalRecommendedWorkingSetBytes > 0)
    #expect(report.hasStarterModel)
    #expect(report.isReadyForTraining)
  }

  @Test func `Reports missing Python executable without crashing`() async {
    let missingPath = "/tmp/microrlvr-does-not-exist-\(UUID().uuidString)/python"
    let emptyHubURL = FileManager.default.temporaryDirectory
      .appending(path: "microrlvr-empty-hub-\(UUID().uuidString)")
    let probe = PythonEnvProbe(
      pythonPath: missingPath,
      starterModelID: "Qwen/Qwen2.5-1.5B-Instruct",
      huggingFaceHubURL: emptyHubURL,
      uvCandidatePaths: []
    )
    let report = await probe.runProbe()

    #expect(!report.pythonExists)
    #expect(report.pythonVersion == nil)
    #expect(!report.hasRequiredPackages)
    #expect(!report.isReadyForTraining)
    #expect(report.cachedModels.isEmpty)
    #expect(report.issues.contains { $0.id == "python-missing" && $0.severity == .error })
    #expect(report.issues.contains { $0.id == "uv-missing" && $0.severity == .warning })
    #expect(report.issues.contains { $0.id == "models-missing" && $0.severity == .warning })
  }

  @Test func `Resolves default Python path dynamically from home directory`() {
    let expected = FileManager.default.homeDirectoryForCurrentUser
      .appending(path: "MicroRLVREnv/.venv/bin/python")
      .path(percentEncoded: false)
    #expect(ProbeSettings.defaultPythonPath == expected)
    #expect(ProbeSettings.defaultPythonPath.hasSuffix("/MicroRLVREnv/.venv/bin/python"))
  }

  @Test func `Scans cached Hugging Face models without double-counting symlinked blobs`() throws {
    let fm = FileManager.default
    let root = fm.temporaryDirectory.appending(path: "microrlvr-hf-fixture-\(UUID().uuidString)")
    defer { try? fm.removeItem(at: root) }

    let modelDir = root.appending(path: "models--Qwen--Qwen2.5-1.5B-Instruct")
    let blobsDir = modelDir.appending(path: "blobs")
    let snapshotDir = modelDir.appending(path: "snapshots/rev1")
    try fm.createDirectory(at: blobsDir, withIntermediateDirectories: true)
    try fm.createDirectory(at: snapshotDir, withIntermediateDirectories: true)

    let blobURL = blobsDir.appending(path: "weights.bin")
    let payload = Data(repeating: 0x2A, count: 4096)
    try payload.write(to: blobURL)
    try fm.createSymbolicLink(at: snapshotDir.appending(path: "link1.safetensors"), withDestinationURL: blobURL)
    try fm.createSymbolicLink(at: snapshotDir.appending(path: "link2.safetensors"), withDestinationURL: blobURL)

    let probe = PythonEnvProbe(huggingFaceHubURL: root, minimumModelBytes: 0, requireSafetensors: true)
    let models = probe.scanCachedModels()
    #expect(models.count == 1)
    let model = try #require(models.first)
    #expect(model.modelID == "Qwen/Qwen2.5-1.5B-Instruct")
    #expect(model.isStarterDefault)
    #expect(model.sizeBytes == 4096)
  }

  @Test func `Excludes empty or metadata-only cache stubs under 10 MiB`() throws {
    let fm = FileManager.default
    let root = fm.temporaryDirectory.appending(path: "microrlvr-hf-stub-\(UUID().uuidString)")
    defer { try? fm.removeItem(at: root) }

    let stubDir = root.appending(path: "models--org--empty-stub/snapshots/rev1")
    try fm.createDirectory(at: stubDir, withIntermediateDirectories: true)
    try Data("{}".utf8).write(to: stubDir.appending(path: "config.json"))

    let probe = PythonEnvProbe(huggingFaceHubURL: root)
    #expect(probe.scanCachedModels().isEmpty)
  }
}
