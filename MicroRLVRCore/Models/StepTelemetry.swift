import Foundation

public struct StepTelemetry: Codable, Equatable, Identifiable, Sendable {
  public var id: Int { step }

  public let step: Int
  public let timestampISO8601: String
  public let loss: Double
  public let meanReward: Double
  public let meanFormatReward: Double
  public let passRate: Double
  public let klDivergence: Double
  public let meanEntropy: Double
  public let clipFraction: Double
  public let meanCorrectLength: Double
  public let meanIncorrectLength: Double
  public let zeroAdvantageSkipped: Int
  public let peakMemoryBytes: UInt64
  public let tokensPerSec: Double

  public init(
    step: Int,
    timestampISO8601: String,
    loss: Double,
    meanReward: Double,
    meanFormatReward: Double = 0,
    passRate: Double,
    klDivergence: Double,
    meanEntropy: Double,
    clipFraction: Double,
    meanCorrectLength: Double,
    meanIncorrectLength: Double,
    zeroAdvantageSkipped: Int,
    peakMemoryBytes: UInt64,
    tokensPerSec: Double = 0
  ) {
    self.step = step
    self.timestampISO8601 = timestampISO8601
    self.loss = loss
    self.meanReward = meanReward
    self.meanFormatReward = meanFormatReward
    self.passRate = passRate
    self.klDivergence = klDivergence
    self.meanEntropy = meanEntropy
    self.clipFraction = clipFraction
    self.meanCorrectLength = meanCorrectLength
    self.meanIncorrectLength = meanIncorrectLength
    self.zeroAdvantageSkipped = zeroAdvantageSkipped
    self.peakMemoryBytes = peakMemoryBytes
    self.tokensPerSec = tokensPerSec
  }

  public init(from decoder: Decoder) throws {
    let container = try decoder.container(keyedBy: CodingKeys.self)
    self.step = try container.decode(Int.self, forKey: .step)
    self.timestampISO8601 = try container.decode(String.self, forKey: .timestampISO8601)
    self.loss = try container.decode(Double.self, forKey: .loss)
    self.meanReward = try container.decode(Double.self, forKey: .meanReward)
    self.meanFormatReward = try container.decodeIfPresent(Double.self, forKey: .meanFormatReward) ?? 0
    self.passRate = try container.decode(Double.self, forKey: .passRate)
    self.klDivergence = try container.decode(Double.self, forKey: .klDivergence)
    self.meanEntropy = try container.decode(Double.self, forKey: .meanEntropy)
    self.clipFraction = try container.decode(Double.self, forKey: .clipFraction)
    self.meanCorrectLength = try container.decode(Double.self, forKey: .meanCorrectLength)
    self.meanIncorrectLength = try container.decode(Double.self, forKey: .meanIncorrectLength)
    self.zeroAdvantageSkipped = try container.decode(Int.self, forKey: .zeroAdvantageSkipped)
    self.peakMemoryBytes = try container.decode(UInt64.self, forKey: .peakMemoryBytes)
    self.tokensPerSec = try container.decodeIfPresent(Double.self, forKey: .tokensPerSec) ?? 0
  }
}
