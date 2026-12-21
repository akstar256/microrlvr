import Foundation

public enum RecipeInputValidation {
  public static let maxTokensRange: ClosedRange<Int> = 32...4096
  public static let learningRateRange: ClosedRange<Double> = 1e-7...1e-2
  public static let groupSizeRange: ClosedRange<Int> = 2...32
  public static let loraRankRange: ClosedRange<Int> = 2...128
  public static let loraLayersRange: ClosedRange<Int> = 1...36
  public static let totalStepsRange: ClosedRange<Int> = 1...2000
  public static let klCoefficientRange: ClosedRange<Double> = 0.0...1.0
  public static let defaultKLCoefficient: Double = 0.04
  public static let highMemoryTokenBudgetThreshold: Int = 4096

  public static let maxTokenPresets: [Int] = [128, 256, 512, 1024, 2048, 4096]
  public static let learningRatePresets: [Double] = [1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5]

  public static func clampInt(_ value: Int, to range: ClosedRange<Int>) -> Int {
    min(range.upperBound, max(range.lowerBound, value))
  }

  public static func parseAndClampInt(_ raw: String, in range: ClosedRange<Int>, fallback: Int) -> Int {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
      .replacingOccurrences(of: ",", with: "")
      .replacingOccurrences(of: "_", with: "")
    guard !trimmed.isEmpty, let parsed = Int(trimmed) else {
      return clampInt(fallback, to: range)
    }
    return clampInt(parsed, to: range)
  }

  public static func isValidIntInput(_ raw: String) -> Bool {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
      .replacingOccurrences(of: ",", with: "")
      .replacingOccurrences(of: "_", with: "")
    return !trimmed.isEmpty && Int(trimmed) != nil
  }

  public static func clampMaxTokens(_ value: Int) -> Int {
    clampInt(value, to: maxTokensRange)
  }

  public static func parseAndClampMaxTokens(_ raw: String, fallback: Int) -> Int {
    parseAndClampInt(raw, in: maxTokensRange, fallback: fallback)
  }

  public static func clampGroupSize(_ value: Int) -> Int {
    clampInt(value, to: groupSizeRange)
  }

  public static func clampLoRARank(_ value: Int) -> Int {
    clampInt(value, to: loraRankRange)
  }

  public static func clampLoRALayers(_ value: Int) -> Int {
    clampInt(value, to: loraLayersRange)
  }

  public static func clampTotalSteps(_ value: Int) -> Int {
    clampInt(value, to: totalStepsRange)
  }

  public static func clampLearningRate(_ value: Double) -> Double {
    guard value.isFinite, value > 0 else { return 5e-6 }
    return min(learningRateRange.upperBound, max(learningRateRange.lowerBound, value))
  }

  public static func parseLearningRate(_ raw: String) -> Double? {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
      .replacingOccurrences(of: ",", with: "")
    guard !trimmed.isEmpty, let parsed = Double(trimmed), parsed.isFinite, parsed > 0 else {
      return nil
    }
    return parsed
  }

  public static func parseAndClampLearningRate(_ raw: String, fallback: Double) -> Double {
    guard let parsed = parseLearningRate(raw) else {
      return clampLearningRate(fallback)
    }
    return clampLearningRate(parsed)
  }

  public static func formatLearningRate(_ value: Double) -> String {
    let safe = clampLearningRate(value)
    return String(format: "%.1e", safe).replacingOccurrences(of: "e-0", with: "e-")
  }

  public static func clampKLCoefficient(_ value: Double) -> Double {
    guard value.isFinite else { return defaultKLCoefficient }
    return min(klCoefficientRange.upperBound, max(klCoefficientRange.lowerBound, value))
  }

  public static func parseKLCoefficient(_ raw: String) -> Double? {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
      .replacingOccurrences(of: ",", with: "")
    guard !trimmed.isEmpty, let parsed = Double(trimmed), parsed.isFinite else {
      return nil
    }
    return parsed
  }

  public static func parseAndClampKLCoefficient(_ raw: String, fallback: Double) -> Double {
    guard let parsed = parseKLCoefficient(raw) else {
      return clampKLCoefficient(fallback)
    }
    return clampKLCoefficient(parsed)
  }

  public static func formatKLCoefficient(_ value: Double) -> String {
    String(format: "%.3f", clampKLCoefficient(value))
  }

  public static func tokenBudget(groupSize: Int, maxTokens: Int) -> Int {
    max(0, groupSize) * max(0, maxTokens)
  }

  public static func isHighMemoryBudget(groupSize: Int, maxTokens: Int) -> Bool {
    tokenBudget(groupSize: groupSize, maxTokens: maxTokens) > highMemoryTokenBudgetThreshold
  }
}
