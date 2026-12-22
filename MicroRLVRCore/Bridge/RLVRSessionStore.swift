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

  public var label: String {
    switch self {
    case .idle: "Idle"
    case .starting: "Starting"
    case .running: "Running"
    case .paused: "Paused"
    case .stopping: "Stopping"
    case .completed: "Completed"
    case .stopped: "Stopped"
    case .failed: "Failed"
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
  public private(set) var statusMessage: String?
  public var inspectedStep: Int?
  public var selectedRolloutID: String?

  private weak var document: MicroRLVRExperimentDocument?
  private let analyzer: FailureModeAnalyzer
  private var rolloutsByStep: [Int: [RolloutSnapshot]] = [:]

  public init(analyzer: FailureModeAnalyzer = FailureModeAnalyzer()) {
    self.analyzer = analyzer
  }

  public var latestStepTelemetry: StepTelemetry? {
    telemetry.last
  }

  public var displayedStep: Int? {
    if let inspectedStep, telemetry.contains(where: { $0.step == inspectedStep }) {
      return inspectedStep
    }
    return telemetry.last?.step
  }

  public func rollouts(forStep step: Int?) -> [RolloutSnapshot] {
    guard let step else { return [] }
    return rolloutsByStep[step] ?? []
  }

  public func selectedRollout() -> RolloutSnapshot? {
    if let id = selectedRolloutID,
       let found = rollouts.first(where: { $0.id == id }) {
      return found
    }
    return rollouts(forStep: displayedStep).first ?? rollouts.last
  }

  public func attach(document: MicroRLVRExperimentDocument) {
    self.document = document
    self.telemetry = document.telemetry
    self.rollouts = document.rollouts
    self.alerts = document.alerts
    rebuildIndex()
    if selectedRolloutID == nil {
      selectedRolloutID = rollouts.last?.id
    }
  }

  public func resetForNewRun() {
    telemetry = []
    rollouts = []
    rolloutsByStep = [:]
    alerts = []
    lastCheckpointPath = nil
    droppedLineCount = 0
    stderrTail = []
    statusMessage = "Starting training process…"
    activeRunID = nil
    inspectedStep = nil
    selectedRolloutID = nil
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
      case .status(_, let message):
        statusMessage = message
        if runState == .idle {
          runState = .starting
        }

      case .started(let runID, _, _, _, _):
        activeRunID = runID
        runState = .running

      case .step(let stepTelemetry, let stepRollouts):
        telemetry.append(stepTelemetry)
        rollouts.append(contentsOf: stepRollouts)
        rolloutsByStep[stepTelemetry.step, default: []].append(contentsOf: stepRollouts)
        if selectedRolloutID == nil {
          selectedRolloutID = stepRollouts.first?.id
        }
        statusMessage = nil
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
        statusMessage = nil
        runState = .completed

      case .stopped(_, _, let checkpointPath):
        if let checkpointPath {
          lastCheckpointPath = checkpointPath
        }
        statusMessage = nil
        runState = .stopped

      case .error(let message, let fatal):
        if fatal {
          statusMessage = nil
          runState = .failed(message)
        }
      }
    }

    if sawNewTelemetry {
      let computed = analyzer.analyze(
        telemetry: telemetry,
        rollouts: rollouts,
        algorithm: document?.recipe.algorithm ?? .grpo,
        dynamicSampling: document?.recipe.dynamicSampling ?? false,
        tokenLevelLoss: document?.recipe.tokenLevelLoss ?? false
      )
      mergeAlerts(computed)
    }

    if sawNewTelemetry || !events.isEmpty {
      syncDocument()
    }
  }

  public func setRunState(_ state: RLVRRunState) {
    runState = state
  }

  private func rebuildIndex() {
    rolloutsByStep = Dictionary(grouping: rollouts, by: \.step)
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
