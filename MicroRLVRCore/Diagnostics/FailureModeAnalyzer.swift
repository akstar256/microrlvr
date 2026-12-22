import Foundation

public struct FailureModeAnalyzer: Sendable {
  public struct Thresholds: Equatable, Sendable {
    public var entropyCollapseDropFraction: Double
    public var entropyCriticalDropFraction: Double
    public var entropyStallTolerance: Double
    public var entropyWindowSize: Int

    public var lengthBiasRatioWarning: Double
    public var lengthBiasRatioCritical: Double
    public var lengthBiasWindowSize: Int

    public var zeroAdvantageConsecutiveSteps: Int

    public var formatClimbDelta: Double
    public var passStallDelta: Double
    public var ngramSize: Int
    public var ngramRepetitionThreshold: Double
    public var minTokensForRepetition: Int

    public init(
      entropyCollapseDropFraction: Double = 0.60,
      entropyCriticalDropFraction: Double = 0.75,
      entropyStallTolerance: Double = 0.03,
      entropyWindowSize: Int = 4,
      lengthBiasRatioWarning: Double = 1.4,
      lengthBiasRatioCritical: Double = 2.0,
      lengthBiasWindowSize: Int = 3,
      zeroAdvantageConsecutiveSteps: Int = 3,
      formatClimbDelta: Double = 0.04,
      passStallDelta: Double = 0.015,
      ngramSize: Int = 4,
      ngramRepetitionThreshold: Double = 0.35,
      minTokensForRepetition: Int = 24
    ) {
      self.entropyCollapseDropFraction = entropyCollapseDropFraction
      self.entropyCriticalDropFraction = entropyCriticalDropFraction
      self.entropyStallTolerance = entropyStallTolerance
      self.entropyWindowSize = entropyWindowSize
      self.lengthBiasRatioWarning = lengthBiasRatioWarning
      self.lengthBiasRatioCritical = lengthBiasRatioCritical
      self.lengthBiasWindowSize = lengthBiasWindowSize
      self.zeroAdvantageConsecutiveSteps = zeroAdvantageConsecutiveSteps
      self.formatClimbDelta = formatClimbDelta
      self.passStallDelta = passStallDelta
      self.ngramSize = ngramSize
      self.ngramRepetitionThreshold = ngramRepetitionThreshold
      self.minTokensForRepetition = minTokensForRepetition
    }
  }

  public let thresholds: Thresholds

  public init(thresholds: Thresholds = Thresholds()) {
    self.thresholds = thresholds
  }

  public func analyze(
    telemetry: [StepTelemetry],
    rollouts: [RolloutSnapshot],
    algorithm: AlgorithmVariant = .grpo,
    dynamicSampling: Bool = false,
    tokenLevelLoss: Bool = false
  ) -> [DiagnosticAlert] {
    var alerts: [DiagnosticAlert] = []
    if let entropyAlert = detectEntropyCollapse(telemetry) {
      alerts.append(entropyAlert)
    }
    if let lengthAlert = detectLengthBias(telemetry, algorithm: algorithm, tokenLevelLoss: tokenLevelLoss) {
      alerts.append(lengthAlert)
    }
    if let starvationAlert = detectZeroAdvantageStarvation(telemetry, dynamicSampling: dynamicSampling) {
      alerts.append(starvationAlert)
    }
    if let hackingAlert = detectRewardHacking(telemetry: telemetry, rollouts: rollouts) {
      alerts.append(hackingAlert)
    }
    return alerts
  }

  private func detectEntropyCollapse(_ telemetry: [StepTelemetry]) -> DiagnosticAlert? {
    guard telemetry.count >= thresholds.entropyWindowSize,
          let first = telemetry.first,
          let latest = telemetry.last,
          first.meanEntropy > 0.05 else {
      return nil
    }

    let dropFraction = (first.meanEntropy - latest.meanEntropy) / first.meanEntropy
    guard dropFraction > thresholds.entropyCollapseDropFraction else {
      return nil
    }

    let window = telemetry.suffix(thresholds.entropyWindowSize)
    let passRates = window.map(\.passRate)
    guard let minPass = passRates.min(), let maxPass = passRates.max() else { return nil }
    let passStalled = (maxPass - minPass) <= thresholds.entropyStallTolerance
      || latest.passRate <= (window.first?.passRate ?? latest.passRate) + thresholds.entropyStallTolerance

    guard passStalled else { return nil }

    let severity: DiagnosticAlert.Severity = dropFraction >= thresholds.entropyCriticalDropFraction ? .critical : .warning
    let dropPct = Int((dropFraction * 100.0).rounded())
    return DiagnosticAlert(
      kind: .entropyCollapse,
      severity: severity,
      step: latest.step,
      title: "Entropy collapse detected",
      detail: "Mean token entropy dropped \(dropPct)% from step \(first.step) (\(String(format: "%.3f", first.meanEntropy)) → \(String(format: "%.3f", latest.meanEntropy))) while pass rate stalled at \(String(format: "%.1f", latest.passRate * 100))%."
    )
  }

  private func detectLengthBias(
    _ telemetry: [StepTelemetry],
    algorithm: AlgorithmVariant,
    tokenLevelLoss: Bool
  ) -> DiagnosticAlert? {
    guard let latest = telemetry.last else { return nil }
    let window = telemetry.suffix(thresholds.lengthBiasWindowSize)
    let validPairs = window.filter { $0.meanCorrectLength > 0 && $0.meanIncorrectLength > 0 }
    guard !validPairs.isEmpty else { return nil }

    let avgCorrect = validPairs.map(\.meanCorrectLength).reduce(0, +) / Double(validPairs.count)
    let avgWrong = validPairs.map(\.meanIncorrectLength).reduce(0, +) / Double(validPairs.count)
    guard avgCorrect > 0 else { return nil }

    let ratio = avgWrong / avgCorrect
    let passImproved: Bool
    if let firstInWindow = window.first, window.count >= 2 {
      passImproved = (latest.passRate - firstInWindow.passRate) >= 0.08
    } else {
      passImproved = false
    }

    guard ratio > thresholds.lengthBiasRatioWarning && !passImproved else {
      return nil
    }

    let severity: DiagnosticAlert.Severity = ratio >= thresholds.lengthBiasRatioCritical ? .critical : .warning
    let recommendation: String
    if algorithm == .grpo {
      recommendation = "Consider switching from Vanilla GRPO to Dr. GRPO."
    } else if tokenLevelLoss {
      recommendation = "Consider raising Max Tokens (L) to reduce truncations or lowering Learning Rate."
    } else {
      recommendation = "Consider raising Max Tokens (L) to reduce truncations or enabling Token-Level Loss."
    }
    return DiagnosticAlert(
      kind: .lengthBiasDivergence,
      severity: severity,
      step: latest.step,
      title: "Wrong-answer length inflation",
      detail: "Incorrect rollouts average \(String(format: "%.1f", avgWrong)) tok vs \(String(format: "%.1f", avgCorrect)) tok for correct answers (\(String(format: "%.2f", ratio))×). \(recommendation)"
    )
  }

  private func detectZeroAdvantageStarvation(
    _ telemetry: [StepTelemetry],
    dynamicSampling: Bool
  ) -> DiagnosticAlert? {
    guard let latest = telemetry.last else { return nil }
    var streak = 0
    for item in telemetry.reversed() {
      let endedZeroVariance = item.passRate <= 0.0001 || item.passRate >= 0.9999
      if endedZeroVariance {
        streak += 1
      } else {
        break
      }
    }
    guard streak >= thresholds.zeroAdvantageConsecutiveSteps else { return nil }

    let severity: DiagnosticAlert.Severity = streak >= (thresholds.zeroAdvantageConsecutiveSteps * 2) ? .critical : .warning
    let advice = dynamicSampling
      ? "Consider raising Group Size (G) or adjusting dataset difficulty/temperature to restore mixed reward groups."
      : "Enable DAPO Dynamic Sampling to keep gradients informative."
    return DiagnosticAlert(
      kind: .zeroAdvantageStarvation,
      severity: severity,
      step: latest.step,
      title: "Zero-advantage group starvation",
      detail: "\(streak) consecutive steps ended in zero-variance (0/G or G/G) groups. \(advice)"
    )
  }

  private func detectRewardHacking(
    telemetry: [StepTelemetry],
    rollouts: [RolloutSnapshot]
  ) -> DiagnosticAlert? {
    if telemetry.count >= 4 {
      let mid = telemetry.count / 2
      let early = telemetry.prefix(mid)
      let recent = telemetry.suffix(telemetry.count - mid)
      let earlyFmt = early.map(\.meanFormatReward).reduce(0, +) / Double(early.count)
      let recentFmt = recent.map(\.meanFormatReward).reduce(0, +) / Double(recent.count)
      let earlyPass = early.map(\.passRate).reduce(0, +) / Double(early.count)
      let recentPass = recent.map(\.passRate).reduce(0, +) / Double(recent.count)

      let fmtDelta = recentFmt - earlyFmt
      let passDelta = recentPass - earlyPass
      if fmtDelta >= thresholds.formatClimbDelta && passDelta <= thresholds.passStallDelta,
         let latest = telemetry.last {
        return DiagnosticAlert(
          kind: .rewardHacking,
          severity: .warning,
          step: latest.step,
          title: "Possible format reward hacking",
          detail: "Format reward climbed by +\(String(format: "%.3f", fmtDelta)) while verifier pass rate moved \(String(format: "%+.1f", passDelta * 100))%."
        )
      }
    }

    let recentRollouts = rollouts.suffix(12)
    var worstRatio = 0.0
    var worstSample: RolloutSnapshot?
    for sample in recentRollouts {
      let ratio = Self.ngramRepetitionRatio(
        in: sample.completion,
        n: thresholds.ngramSize,
        minTokens: thresholds.minTokensForRepetition
      )
      if ratio > worstRatio {
        worstRatio = ratio
        worstSample = sample
      }
    }
    if worstRatio >= thresholds.ngramRepetitionThreshold, let sample = worstSample {
      return DiagnosticAlert(
        kind: .rewardHacking,
        severity: worstRatio >= 0.55 ? .critical : .warning,
        step: sample.step,
        title: "Degenerate repetition loop",
        detail: "Completion \(sample.id) exhibits \(Int((worstRatio * 100).rounded()))% repeated \(thresholds.ngramSize)-grams."
      )
    }

    return nil
  }

  public static func ngramRepetitionRatio(in text: String, n: Int = 4, minTokens: Int = 24) -> Double {
    let tokens = text.split(whereSeparator: { $0.isWhitespace }).map(String.init)
    guard tokens.count >= minTokens, n > 0, tokens.count >= n else {
      return 0.0
    }
    let totalNgrams = tokens.count - n + 1
    var unique = Set<String>()
    unique.reserveCapacity(totalNgrams)
    for i in 0..<totalNgrams {
      unique.insert(tokens[i..<(i + n)].joined(separator: " "))
    }
    return Double(totalNgrams - unique.count) / Double(totalNgrams)
  }
}
