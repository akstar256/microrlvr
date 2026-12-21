import Darwin
import Foundation

public enum OrchestratorError: LocalizedError, Sendable {
  case alreadyRunning
  case executableNotFound(String)
  case launchFailed(String)

  public var errorDescription: String? {
    switch self {
    case .alreadyRunning:
      "A training subprocess is already running."
    case .executableNotFound(let path):
      "Executable not found at \(path)."
    case .launchFailed(let message):
      message
    }
  }
}

public actor RLVRProcessOrchestrator {
  private let sessionStore: RLVRSessionStore
  private var process: Process?
  private var activePID: pid_t?
  private var activeStdoutPipe: Pipe?
  private var activeStderrPipe: Pipe?
  private var activeRecipeFileURL: URL?
  private var activeStdoutContinuation: AsyncStream<Data>.Continuation?
  private var activeStderrContinuation: AsyncStream<Data>.Continuation?
  private var stdoutTask: Task<Void, Never>?
  private var stderrTask: Task<Void, Never>?
  private var exitWaiters: [CheckedContinuation<Int32?, Never>] = []
  private var lastExitStatus: Int32?

  public init(sessionStore: RLVRSessionStore) {
    self.sessionStore = sessionStore
  }

  public var isRunning: Bool {
    process?.isRunning ?? false
  }

  public var processIdentifier: pid_t? {
    activePID
  }

  public func start(
    recipe: RLVRRecipe,
    documentURL: URL? = nil,
    pythonPath: String = ProbeSettings.configuredPythonPath,
    engineSrcPath: String? = nil,
    datasetPath: String? = nil,
    outputDir: URL? = nil
  ) async throws {
    guard !isRunning else {
      throw OrchestratorError.alreadyRunning
    }

    let fm = FileManager.default
    let workingDir = documentURL?.deletingLastPathComponent() ?? fm.temporaryDirectory
    let recipeURL = fm.temporaryDirectory.appending(path: "microrlvr-recipe-\(UUID().uuidString).json")
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let recipeData = try encoder.encode(recipe)
    try recipeData.write(to: recipeURL, options: .atomic)
    activeRecipeFileURL = recipeURL

    var args = ["-u", "-m", "rlvr_engine.cli", "train", "--config", recipeURL.path(percentEncoded: false)]
    if let datasetPath {
      args.append(contentsOf: ["--dataset", datasetPath])
    }
    if let outputDir {
      args.append(contentsOf: ["--output-dir", outputDir.path(percentEncoded: false)])
    } else if let documentURL {
      args.append(contentsOf: ["--output-dir", documentURL.appending(path: "adapters").path(percentEncoded: false)])
    }

    var env = ProcessInfo.processInfo.environment
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if let engineSrcPath {
      if let existing = env["PYTHONPATH"], !existing.isEmpty {
        env["PYTHONPATH"] = "\(engineSrcPath):\(existing)"
      } else {
        env["PYTHONPATH"] = engineSrcPath
      }
    }

    do {
      try await start(
        executableURL: URL(filePath: pythonPath),
        arguments: args,
        environment: env,
        workingDirectoryURL: workingDir
      )
    } catch {
      cleanupRecipeFile()
      throw error
    }
  }

  public func start(
    executableURL: URL,
    arguments: [String],
    environment: [String: String]? = nil,
    workingDirectoryURL: URL? = nil
  ) async throws {
    guard !isRunning else {
      throw OrchestratorError.alreadyRunning
    }
    guard FileManager.default.isExecutableFile(atPath: executableURL.path(percentEncoded: false)) else {
      throw OrchestratorError.executableNotFound(executableURL.path(percentEncoded: false))
    }

    await sessionStore.resetForNewRun()
    lastExitStatus = nil

    let proc = Process()
    proc.executableURL = executableURL
    proc.arguments = arguments
    if let environment {
      proc.environment = environment
    }
    if let workingDirectoryURL {
      proc.currentDirectoryURL = workingDirectoryURL
    }

    let stdoutPipe = Pipe()
    let stderrPipe = Pipe()
    proc.standardOutput = stdoutPipe
    proc.standardError = stderrPipe

    let (stdoutStream, stdoutCont) = AsyncStream<Data>.makeStream()
    let (stderrStream, stderrCont) = AsyncStream<Data>.makeStream()

    stdoutPipe.fileHandleForReading.readabilityHandler = { handle in
      let chunk = handle.availableData
      if chunk.isEmpty {
        handle.readabilityHandler = nil
        stdoutCont.finish()
      } else {
        stdoutCont.yield(chunk)
      }
    }

    stderrPipe.fileHandleForReading.readabilityHandler = { handle in
      let chunk = handle.availableData
      if chunk.isEmpty {
        handle.readabilityHandler = nil
        stderrCont.finish()
      } else {
        stderrCont.yield(chunk)
      }
    }

    proc.terminationHandler = { [weak self] terminated in
      let status = terminated.terminationStatus
      Task {
        await self?.handleTermination(status: status)
      }
    }

    do {
      try proc.run()
    } catch {
      stdoutPipe.fileHandleForReading.readabilityHandler = nil
      stderrPipe.fileHandleForReading.readabilityHandler = nil
      stdoutCont.finish()
      stderrCont.finish()
      cleanupRecipeFile()
      await sessionStore.setRunState(.failed(error.localizedDescription))
      throw OrchestratorError.launchFailed(error.localizedDescription)
    }

    let pid = proc.processIdentifier
    // Attempt to isolate child into its own process group so signals clean up all descendants.
    _ = setpgid(pid, pid)
    self.process = proc
    self.activePID = pid
    self.activeStdoutPipe = stdoutPipe
    self.activeStderrPipe = stderrPipe
    self.activeStdoutContinuation = stdoutCont
    self.activeStderrContinuation = stderrCont
    await sessionStore.setRunState(.running)

    let store = self.sessionStore
    self.stdoutTask = Task.detached(priority: .userInitiated) {
      await Self.consumeStdoutStream(stdoutStream, into: store)
    }
    self.stderrTask = Task.detached(priority: .utility) {
      await Self.consumeStderrStream(stderrStream, into: store)
    }
  }

  public func pause() async {
    guard let pid = activePID, isRunning else { return }
    Self.sendSignal(SIGSTOP, toProcessGroupOrPID: pid)
    await sessionStore.setRunState(.paused)
  }

  public func resume() async {
    guard let pid = activePID, isRunning else { return }
    Self.sendSignal(SIGCONT, toProcessGroupOrPID: pid)
    await sessionStore.setRunState(.running)
  }

  public func stop(gracePeriod: Duration = .seconds(3)) async {
    guard let pid = activePID, let proc = process else {
      forceClosePipes()
      await drainStreamTasks()
      return
    }
    await sessionStore.setRunState(.stopping)

    if proc.isRunning {
      // Ensure a paused process wakes up to handle SIGINT gracefully.
      Self.sendSignal(SIGCONT, toProcessGroupOrPID: pid)
      Self.sendSignal(SIGINT, toProcessGroupOrPID: pid)

      let exitedGracefully = await waitForExit(timeout: gracePeriod)
      if !exitedGracefully && proc.isRunning {
        Self.sendSignal(SIGKILL, toProcessGroupOrPID: pid)
        _ = await waitForExit(timeout: .seconds(2))
        forceClosePipes()
      }
    }

    await drainStreamTasks()
    forceClosePipes()
    let currentState = await MainActor.run(body: { sessionStore.runState })
    if currentState.isActive {
      await sessionStore.setRunState(.stopped)
    }
  }

  public func waitForExit() async -> Int32? {
    await waitForProcessTermination()
    await drainStreamTasks()
    return lastExitStatus
  }

  private func waitForExit(timeout: Duration) async -> Bool {
    guard process?.isRunning == true else { return true }
    let deadline = ContinuousClock.now + timeout
    while process?.isRunning == true {
      if ContinuousClock.now >= deadline {
        return false
      }
      try? await Task.sleep(for: .milliseconds(50))
    }
    return true
  }

  private func waitForProcessTermination() async {
    guard process?.isRunning == true else { return }
    _ = await withCheckedContinuation { (continuation: CheckedContinuation<Int32?, Never>) in
      if process?.isRunning != true {
        continuation.resume(returning: lastExitStatus)
      } else {
        exitWaiters.append(continuation)
      }
    }
  }

  private func handleTermination(status: Int32) {
    lastExitStatus = status
    process = nil
    activePID = nil
    cleanupRecipeFile()
    let waiters = exitWaiters
    exitWaiters.removeAll()
    for waiter in waiters {
      waiter.resume(returning: status)
    }
  }

  private func cleanupRecipeFile() {
    guard let url = activeRecipeFileURL else { return }
    activeRecipeFileURL = nil
    try? FileManager.default.removeItem(at: url)
  }

  private func drainStreamTasks() async {
    let outTask = stdoutTask
    let errTask = stderrTask
    stdoutTask = nil
    stderrTask = nil
    await outTask?.value
    await errTask?.value
  }

  private func forceClosePipes() {
    if let outPipe = activeStdoutPipe {
      outPipe.fileHandleForReading.readabilityHandler = nil
      try? outPipe.fileHandleForReading.close()
      activeStdoutPipe = nil
    }
    if let errPipe = activeStderrPipe {
      errPipe.fileHandleForReading.readabilityHandler = nil
      try? errPipe.fileHandleForReading.close()
      activeStderrPipe = nil
    }
    activeStdoutContinuation?.finish()
    activeStdoutContinuation = nil
    activeStderrContinuation?.finish()
    activeStderrContinuation = nil
  }

  private static func sendSignal(_ sig: Int32, toProcessGroupOrPID pid: pid_t) {
    if kill(-pid, sig) != 0 {
      _ = kill(pid, sig)
    }
  }

  private static func consumeStdoutStream(
    _ stream: AsyncStream<Data>,
    into store: RLVRSessionStore
  ) async {
    var buffer = Data()
    var pendingEvents: [TelemetryEvent] = []
    var pendingDropped = 0
    var lastFlush = ContinuousClock.now
    let newline: UInt8 = 0x0A
    let maxBatchCount = 32
    let flushInterval: Duration = .milliseconds(16)

    for await chunk in stream {
      buffer.append(chunk)
      while let nlIndex = buffer.firstIndex(of: newline) {
        let lineData = buffer.subdata(in: buffer.startIndex..<nlIndex)
        buffer.removeSubrange(buffer.startIndex...nlIndex)
        let trimmed = trimWhitespace(lineData)
        guard !trimmed.isEmpty else { continue }
        if let event = TelemetryNDJSONParser.parseLine(trimmed) {
          pendingEvents.append(event)
        } else {
          pendingDropped += 1
        }
      }

      if pendingEvents.count >= maxBatchCount || (ContinuousClock.now - lastFlush) >= flushInterval {
        if !pendingEvents.isEmpty || pendingDropped > 0 {
          let batch = pendingEvents
          let dropped = pendingDropped
          pendingEvents.removeAll(keepingCapacity: true)
          pendingDropped = 0
          lastFlush = ContinuousClock.now
          await store.applyBatch(events: batch, droppedLines: dropped)
        }
      }
    }

    let remainder = trimWhitespace(buffer)
    if !remainder.isEmpty {
      if let event = TelemetryNDJSONParser.parseLine(remainder) {
        pendingEvents.append(event)
      } else {
        pendingDropped += 1
      }
    }

    if !pendingEvents.isEmpty || pendingDropped > 0 {
      await store.applyBatch(events: pendingEvents, droppedLines: pendingDropped)
    }
  }

  private static func consumeStderrStream(
    _ stream: AsyncStream<Data>,
    into store: RLVRSessionStore
  ) async {
    var buffer = Data()
    let newline: UInt8 = 0x0A
    var lines: [String] = []

    for await chunk in stream {
      buffer.append(chunk)
      while let nlIndex = buffer.firstIndex(of: newline) {
        let lineData = buffer.subdata(in: buffer.startIndex..<nlIndex)
        buffer.removeSubrange(buffer.startIndex...nlIndex)
        if let text = String(data: lineData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines),
           !text.isEmpty {
          lines.append(text)
        }
      }
      if lines.count >= 8 {
        let batch = lines
        lines.removeAll(keepingCapacity: true)
        await store.applyBatch(events: [], stderrLines: batch)
      }
    }

    if let tail = String(data: buffer, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines),
       !tail.isEmpty {
      lines.append(tail)
    }
    if !lines.isEmpty {
      await store.applyBatch(events: [], stderrLines: lines)
    }
  }

  private static func trimWhitespace(_ data: Data) -> Data {
    var start = data.startIndex
    var end = data.endIndex
    while start < end && (data[start] == 0x20 || data[start] == 0x09 || data[start] == 0x0D) {
      start = data.index(after: start)
    }
    while end > start {
      let prev = data.index(before: end)
      if data[prev] == 0x20 || data[prev] == 0x09 || data[prev] == 0x0D {
        end = prev
      } else {
        break
      }
    }
    return data.subdata(in: start..<end)
  }
}
