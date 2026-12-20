import Foundation

public struct DrainedProcessResult: Sendable {
  public let terminationStatus: Int32
  public let stdout: Data
  public let stderr: Data
}

/// Executes a `Process` and drains stdout/stderr concurrently to prevent 64 KiB pipe deadlocks.
public enum ProcessPipeDrainer {
  public static func runAndDrain(_ process: Process) throws -> DrainedProcessResult {
    let stdoutPipe = Pipe()
    let stderrPipe = Pipe()
    process.standardOutput = stdoutPipe
    process.standardError = stderrPipe

    try process.run()

    let group = DispatchGroup()
    final class DataBox: @unchecked Sendable {
      var data = Data()
    }
    let outBox = DataBox()
    let errBox = DataBox()

    group.enter()
    DispatchQueue.global(qos: .userInitiated).async {
      outBox.data = stdoutPipe.fileHandleForReading.readDataToEndOfFile()
      group.leave()
    }

    group.enter()
    DispatchQueue.global(qos: .userInitiated).async {
      errBox.data = stderrPipe.fileHandleForReading.readDataToEndOfFile()
      group.leave()
    }

    group.wait()
    process.waitUntilExit()

    return DrainedProcessResult(
      terminationStatus: process.terminationStatus,
      stdout: outBox.data,
      stderr: errBox.data
    )
  }
}
