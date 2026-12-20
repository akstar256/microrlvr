import Foundation

public struct StepTelemetry: Codable, Equatable, Identifiable, Sendable {
  public var id: Int { step }

  public let step: Int
  public let timestampISO8601: String
  public let loss: Double
  public let meanReward: Double
  public let passRate: Double
  public let klDivergence: Double
  public let meanEntropy: Double
  public let clipFraction: Double
  public let meanCorrectLength: Double
  public let meanIncorrectLength: Double
  public let zeroAdvantageSkipped: Int
  public let peakMemoryBytes: UInt64

  public init(
    step: Int,
    timestampISO8601: String,
    loss: Double,
    meanReward: Double,
    passRate: Double,
    klDivergence: Double,
    meanEntropy: Double,
    clipFraction: Double,
    meanCorrectLength: Double,
    meanIncorrectLength: Double,
    zeroAdvantageSkipped: Int,
    peakMemoryBytes: UInt64
  ) {
    self.step = step
    self.timestampISO8601 = timestampISO8601
    self.loss = loss
    self.meanReward = meanReward
    self.passRate = passRate
    self.klDivergence = klDivergence
    self.meanEntropy = meanEntropy
    self.clipFraction = clipFraction
    self.meanCorrectLength = meanCorrectLength
    self.meanIncorrectLength = meanIncorrectLength
    self.zeroAdvantageSkipped = zeroAdvantageSkipped
    self.peakMemoryBytes = peakMemoryBytes
  }
}
