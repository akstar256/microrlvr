import Foundation
import Observation
import SwiftUI
import UniformTypeIdentifiers

public extension UTType {
  static let microRLVRExperiment = UTType(exportedAs: "com.microrlvr.experiment")
}

public struct ExperimentPackageSnapshot: Equatable, Sendable {
  public var manifest: ExperimentManifest
  public var recipe: RLVRRecipe
  public var telemetry: [StepTelemetry]
  public var rollouts: [RolloutSnapshot]
  public var alerts: [DiagnosticAlert]
  public var savedRuns: [AblationRun]

  public init(
    manifest: ExperimentManifest = ExperimentManifest(),
    recipe: RLVRRecipe = RLVRRecipe(),
    telemetry: [StepTelemetry] = [],
    rollouts: [RolloutSnapshot] = [],
    alerts: [DiagnosticAlert] = [],
    savedRuns: [AblationRun] = []
  ) {
    self.manifest = manifest
    self.recipe = recipe
    self.telemetry = telemetry
    self.rollouts = rollouts
    self.alerts = alerts
    self.savedRuns = savedRuns
  }
}

public enum ExperimentPackageCoder {
  public static let manifestFilename = "manifest.json"
  public static let recipeFilename = "recipe.json"
  public static let telemetryFilename = "telemetry.ndjson"
  public static let rolloutsFilename = "rollouts.json"
  public static let alertsFilename = "alerts.json"
  public static let ablationRunsFilename = "ablation_runs.json"
  public static let adaptersDirectoryName = "adapters"

  private static func makeEncoder() -> JSONEncoder {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    encoder.dateEncodingStrategy = .iso8601
    return encoder
  }

  private static func makeLineEncoder() -> JSONEncoder {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    encoder.dateEncodingStrategy = .iso8601
    return encoder
  }

  private static func makeDecoder() -> JSONDecoder {
    let decoder = JSONDecoder()
    decoder.dateDecodingStrategy = .iso8601
    return decoder
  }

  public static func encode(snapshot: ExperimentPackageSnapshot) throws -> FileWrapper {
    let directory = FileWrapper(directoryWithFileWrappers: [:])
    let encoder = makeEncoder()
    let lineEncoder = makeLineEncoder()

    let manifestWrapper = FileWrapper(regularFileWithContents: try encoder.encode(snapshot.manifest))
    manifestWrapper.preferredFilename = manifestFilename
    directory.addFileWrapper(manifestWrapper)

    let recipeWrapper = FileWrapper(regularFileWithContents: try encoder.encode(snapshot.recipe))
    recipeWrapper.preferredFilename = recipeFilename
    directory.addFileWrapper(recipeWrapper)

    let ndjsonLines = try snapshot.telemetry.map { record -> String in
      let data = try lineEncoder.encode(record)
      return String(decoding: data, as: UTF8.self)
    }
    let ndjsonBody = ndjsonLines.isEmpty ? "" : ndjsonLines.joined(separator: "\n") + "\n"
    let telemetryWrapper = FileWrapper(regularFileWithContents: Data(ndjsonBody.utf8))
    telemetryWrapper.preferredFilename = telemetryFilename
    directory.addFileWrapper(telemetryWrapper)

    let rolloutsWrapper = FileWrapper(regularFileWithContents: try encoder.encode(snapshot.rollouts))
    rolloutsWrapper.preferredFilename = rolloutsFilename
    directory.addFileWrapper(rolloutsWrapper)

    let alertsWrapper = FileWrapper(regularFileWithContents: try encoder.encode(snapshot.alerts))
    alertsWrapper.preferredFilename = alertsFilename
    directory.addFileWrapper(alertsWrapper)

    let runsWrapper = FileWrapper(regularFileWithContents: try encoder.encode(snapshot.savedRuns))
    runsWrapper.preferredFilename = ablationRunsFilename
    directory.addFileWrapper(runsWrapper)

    let adaptersDir = FileWrapper(directoryWithFileWrappers: [:])
    adaptersDir.preferredFilename = adaptersDirectoryName
    directory.addFileWrapper(adaptersDir)

    return directory
  }

  public static func decode(from directory: FileWrapper) throws -> ExperimentPackageSnapshot {
    guard directory.isDirectory else {
      throw CocoaError(.fileReadCorruptFile, userInfo: [
        NSLocalizedDescriptionKey: "Expected a .microrlvr package directory."
      ])
    }

    let children = directory.fileWrappers ?? [:]
    guard let manifestData = children[manifestFilename]?.regularFileContents else {
      throw CocoaError(.fileReadCorruptFile, userInfo: [
        NSLocalizedDescriptionKey: "Missing \(manifestFilename) in .microrlvr package."
      ])
    }
    guard let recipeData = children[recipeFilename]?.regularFileContents else {
      throw CocoaError(.fileReadCorruptFile, userInfo: [
        NSLocalizedDescriptionKey: "Missing \(recipeFilename) in .microrlvr package."
      ])
    }

    let decoder = makeDecoder()
    let manifest = try decoder.decode(ExperimentManifest.self, from: manifestData)
    let recipe = try decoder.decode(RLVRRecipe.self, from: recipeData)

    var telemetry: [StepTelemetry] = []
    if let telemetryData = children[telemetryFilename]?.regularFileContents {
      let text = String(decoding: telemetryData, as: UTF8.self)
      for line in text.split(whereSeparator: \.isNewline) {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { continue }
        telemetry.append(try decoder.decode(StepTelemetry.self, from: Data(trimmed.utf8)))
      }
    }

    var rollouts: [RolloutSnapshot] = []
    if let rolloutsData = children[rolloutsFilename]?.regularFileContents {
      rollouts = try decoder.decode([RolloutSnapshot].self, from: rolloutsData)
    }

    var alerts: [DiagnosticAlert] = []
    if let alertsData = children[alertsFilename]?.regularFileContents {
      alerts = try decoder.decode([DiagnosticAlert].self, from: alertsData)
    }

    var savedRuns: [AblationRun] = []
    if let runsData = children[ablationRunsFilename]?.regularFileContents {
      savedRuns = try decoder.decode([AblationRun].self, from: runsData)
    }

    return ExperimentPackageSnapshot(
      manifest: manifest,
      recipe: recipe,
      telemetry: telemetry,
      rollouts: rollouts,
      alerts: alerts,
      savedRuns: savedRuns
    )
  }
}

@Observable
public final class MicroRLVRExperimentDocument: Document {
  public static let readableContentTypes: [UTType] = [.microRLVRExperiment]
  public static let writableContentTypes: [UTType] = [.microRLVRExperiment]

  public var manifest: ExperimentManifest
  public var recipe: RLVRRecipe
  public var telemetry: [StepTelemetry]
  public var rollouts: [RolloutSnapshot]
  public var alerts: [DiagnosticAlert]
  public var savedRuns: [AblationRun]

  public init(snapshot: ExperimentPackageSnapshot = ExperimentPackageSnapshot()) {
    self.manifest = snapshot.manifest
    self.recipe = snapshot.recipe
    self.telemetry = snapshot.telemetry
    self.rollouts = snapshot.rollouts
    self.alerts = snapshot.alerts
    self.savedRuns = snapshot.savedRuns
  }

  public func reader(
    configuration: sending ReadConfiguration
  ) -> sending FileWrapperDocumentReader<ExperimentPackageSnapshot> {
    FileWrapperDocumentReader(configuration) { directory in
      try ExperimentPackageCoder.decode(from: directory)
    }
  }

  @MainActor
  public func apply(
    snapshot: sending ExperimentPackageSnapshot,
    previous: sending ExperimentPackageSnapshot?
  ) async throws {
    self.manifest = snapshot.manifest
    self.recipe = snapshot.recipe
    self.telemetry = snapshot.telemetry
    self.rollouts = snapshot.rollouts
    self.alerts = snapshot.alerts
    self.savedRuns = snapshot.savedRuns
  }

  public func writer(
    configuration: sending WriteConfiguration
  ) -> sending FileWrapperDocumentWriter<ExperimentPackageSnapshot> {
    FileWrapperDocumentWriter(configuration) { snapshot, _ in
      try ExperimentPackageCoder.encode(snapshot: snapshot)
    }
  }

  @MainActor
  public func snapshot(contentType: UTType) async throws -> sending ExperimentPackageSnapshot {
    ExperimentPackageSnapshot(
      manifest: manifest,
      recipe: recipe,
      telemetry: telemetry,
      rollouts: rollouts,
      alerts: alerts,
      savedRuns: savedRuns
    )
  }
}
