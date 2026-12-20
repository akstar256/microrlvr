import Foundation
import Observation

public enum RLVRRunState: Equatable, Sendable {
  case idle
  case starting
  case running
  case paused
  case stopping
  case completed
  case stopped
  case failed(String)

  public var isActive: Bool {
    switch self {
    case .starting, .running, .paused, .stopping: true
    case .idle, .completed, .stopped, .failed: false
    }
  }
}

@MainActor
@Observable
public final class RLVRSessionStore {
  public var runState: RLVRRunState = .idle
  public private(set) var activeRunID: String?
  public private(set) var telemetry: [StepTelemetry] = []
  public private(set) var rollouts: [RolloutSnapshot] = []
  public private(set) var alerts: [DiagnosticAlert] = []
  public private(set) var lastCheckpointPath: String?
  public private(set) var droppedLineCount: Int = 0
  public private(set) var stderrTail: [String] = []

  private weak var document: MicroRLVRExperimentDocument?
  private let analyzer: FailureModeAnalyzer

  public init(analyzer: FailureModeAnalyzer = FailureModeAnalyzer()) {
    self.analyzer = analyzer
  }

  public func attach(document: MicroRLVRExperimentDocument) {
    self.document = document
    self.telemetry = document.telemetry
    self.rollouts = document.rollouts
    self.alerts = document.alerts
  }

  public func resetForNewRun() {
    telemetry = []
    rollouts = []
    alerts = []
    lastCheckpointPath = nil
    droppedLineCount = 0
    stderrTail = []
    activeRunID = nil
    runState = .starting
    syncDocument()
  }

  public func applyBatch(
    events: [TelemetryEvent],
    droppedLines: Int = 0,
    stderrLines: [String] = []
  ) {
    if droppedLines > 0 {
      droppedLineCount += droppedLines
    }
    if !stderrLines.isEmpty {
      stderrTail.append(contentsOf: stderrLines)
      if stderrTail.count > 40 {
        stderrTail.removeFirst(stderrTail.count - 40)
      }
    }

    var sawNewTelemetry = false
    for event in events {
      switch event {
      case .started(let runID, _, _, _, _):
        activeRunID = runID
        runState = .running

      case .step(let stepTelemetry, let stepRollouts):
        telemetry.append(stepTelemetry)
        rollouts.append(contentsOf: stepRollouts)
        sawNewTelemetry = true
        if runState == .starting {
          runState = .running
        }

      case .checkpointSaved(_, _, let adapterFile):
        lastCheckpointPath = adapterFile

      case .completed(_, let checkpointPath):
        if let checkpointPath {
          lastCheckpointPath = checkpointPath
        }
        runState = .completed

      case .stopped(_, _, let checkpointPath):
        if let checkpointPath {
          lastCheckpointPath = checkpointPath
        }
        runState = .stopped

      case .error(let message, let fatal):
        if fatal {
          runState = .failed(message)
        }
      }
    }

    if sawNewTelemetry {
      let computed = analyzer.analyze(telemetry: telemetry, rollouts: rollouts)
      mergeAlerts(computed)
    }

    if sawNewTelemetry || !events.isEmpty {
      syncDocument()
    }
  }

  public func setRunState(_ state: RLVRRunState) {
    runState = state
  }

  private func mergeAlerts(_ fresh: [DiagnosticAlert]) {
    var existing = alerts
    for alert in fresh {
      if let idx = existing.firstIndex(where: { $0.kind == alert.kind }) {
        if existing[idx].step != alert.step || existing[idx].severity != alert.severity || existing[idx].detail != alert.detail {
          existing[idx] = alert
        }
      } else {
        existing.append(alert)
      }
    }
    alerts = existing
  }

  private func syncDocument() {
    guard let document else { return }
    document.telemetry = telemetry
    document.rollouts = rollouts
    document.alerts = alerts
  }
}
