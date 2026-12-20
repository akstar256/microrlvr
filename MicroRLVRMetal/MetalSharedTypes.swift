import Foundation
import simd

public struct RLVRFieldUniforms: Equatable, Sendable {
  public var viewportSize: SIMD2<Float>
  public var time: Float
  public var barCount: Float
  public var maxTokenCount: Float
  public var hoveredIndex: Float
  public var selectedIndex: Float
  public var zeroVariance: Float

  public init(
    viewportSize: SIMD2<Float> = .zero,
    time: Float = 0,
    barCount: Float = 0,
    maxTokenCount: Float = 128,
    hoveredIndex: Float = -1,
    selectedIndex: Float = -1,
    zeroVariance: Float = 0
  ) {
    self.viewportSize = viewportSize
    self.time = time
    self.barCount = barCount
    self.maxTokenCount = maxTokenCount
    self.hoveredIndex = hoveredIndex
    self.selectedIndex = selectedIndex
    self.zeroVariance = zeroVariance
  }
}

public struct RLVRFieldBarData: Equatable, Sendable {
  public var advantage: Float
  public var reward: Float
  public var tokenFraction: Float
  public var passed: Float
  public var meanEntropy: Float
  public var maxEntropy: Float
  public var rowIndex: Float
  public var pad: Float

  public init(
    advantage: Float,
    reward: Float,
    tokenFraction: Float,
    passed: Float,
    meanEntropy: Float,
    maxEntropy: Float = 2.5,
    rowIndex: Float,
    pad: Float = 0
  ) {
    self.advantage = advantage
    self.reward = reward
    self.tokenFraction = tokenFraction
    self.passed = passed
    self.meanEntropy = meanEntropy
    self.maxEntropy = maxEntropy
    self.rowIndex = rowIndex
    self.pad = pad
  }
}

public struct KLDriftUniforms: Equatable, Sendable {
  public var viewportSize: SIMD2<Float>
  public var pointCount: Float
  public var maxKL: Float
  public var maxEntropy: Float
  public var hoverX: Float
  public var klCeiling: Float
  public var entropyFloor: Float

  public init(
    viewportSize: SIMD2<Float> = .zero,
    pointCount: Float = 0,
    maxKL: Float = 0.2,
    maxEntropy: Float = 2.0,
    hoverX: Float = -1,
    klCeiling: Float = 0.15,
    entropyFloor: Float = 0.25
  ) {
    self.viewportSize = viewportSize
    self.pointCount = pointCount
    self.maxKL = maxKL
    self.maxEntropy = maxEntropy
    self.hoverX = hoverX
    self.klCeiling = klCeiling
    self.entropyFloor = entropyFloor
  }
}

public struct KLDriftPointData: Equatable, Sendable {
  public var kl: Float
  public var entropy: Float
  public var clipFraction: Float
  public var alertFlags: Float

  public init(kl: Float, entropy: Float, clipFraction: Float, alertFlags: Float) {
    self.kl = kl
    self.entropy = entropy
    self.clipFraction = clipFraction
    self.alertFlags = alertFlags
  }
}

public struct TokenHeatUniforms: Equatable, Sendable {
  public var viewportSize: SIMD2<Float>
  public var tokenCount: Float
  public var hoveredIndex: Float
  public var selectedIndex: Float
  public var maxEntropy: Float
  public var maxAbsAdvantage: Float
  public var pad: Float

  public init(
    viewportSize: SIMD2<Float> = .zero,
    tokenCount: Float = 0,
    hoveredIndex: Float = -1,
    selectedIndex: Float = -1,
    maxEntropy: Float = 2.5,
    maxAbsAdvantage: Float = 1.0,
    pad: Float = 0
  ) {
    self.viewportSize = viewportSize
    self.tokenCount = tokenCount
    self.hoveredIndex = hoveredIndex
    self.selectedIndex = selectedIndex
    self.maxEntropy = maxEntropy
    self.maxAbsAdvantage = maxAbsAdvantage
    self.pad = pad
  }
}

public struct TokenHeatData: Equatable, Sendable {
  public var advantage: Float
  public var entropy: Float
  public var logprob: Float
  public var isTransition: Float

  public init(advantage: Float, entropy: Float, logprob: Float, isTransition: Float) {
    self.advantage = advantage
    self.entropy = entropy
    self.logprob = logprob
    self.isTransition = isTransition
  }
}
