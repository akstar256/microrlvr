import Foundation

public struct ExperimentManifest: Codable, Equatable, Sendable {
  public static let currentSchemaVersion = 1

  public var schemaVersion: Int
  public var experimentID: UUID
  public var name: String
  public var createdAt: Date
  public var updatedAt: Date
  public var notes: String
  public var adapterPaths: [String]

  public init(
    schemaVersion: Int = ExperimentManifest.currentSchemaVersion,
    experimentID: UUID = UUID(),
    name: String = "Untitled Experiment",
    createdAt: Date = Date(),
    updatedAt: Date = Date(),
    notes: String = "",
    adapterPaths: [String] = []
  ) {
    self.schemaVersion = schemaVersion
    self.experimentID = experimentID
    self.name = name
    self.createdAt = createdAt
    self.updatedAt = updatedAt
    self.notes = notes
    self.adapterPaths = adapterPaths
  }
}
