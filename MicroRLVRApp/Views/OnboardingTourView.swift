import MicroRLVRCore
import MicroRLVRMetal
import SwiftUI

struct OnboardingTourView: View {
  let probeReport: PythonEnvironmentReport?
  let metalSummary: MetalDeviceSummary
  let isProbing: Bool
  let currentRecipe: RLVRRecipe
  let onRunProbe: () -> Void
  let onChoosePython: () -> Void
  let onApplyPreset: (OnboardingStarterPreset) -> Void
  let onComplete: () -> Void

  @Environment(\.accessibilityReduceMotion) private var reduceMotion
  @Namespace private var tourNamespace

  @State private var currentPage = 0
  @State private var movingForward = true
  @State private var passCount: Double = 4
  @State private var selectedAlgorithm: AlgorithmVariant = .drGRPO
  @State private var selectedMatrixColumn = 3
  @State private var scrubIndex = 42
  @State private var selectedPresetID: String = OnboardingStarterPreset.fastSmokeTest.id
  @FocusState private var isTourFocused: Bool

  private let pageCount = 4

  private var transitionAnimation: Animation {
    reduceMotion ? .easeInOut(duration: 0.18) : DesignTokens.Motion.crispSpring
  }

  private var pageTransition: AnyTransition {
    if reduceMotion {
      return .opacity
    }
    return .asymmetric(
      insertion: .move(edge: movingForward ? .trailing : .leading).combined(with: .opacity),
      removal: .move(edge: movingForward ? .leading : .trailing).combined(with: .opacity)
    )
  }

  var body: some View {
    VStack(spacing: 0) {
      topBar

      ZStack(alignment: .topLeading) {
        switch currentPage {
        case 0:
          AdvantageFormationPage(passCount: $passCount)
            .id(0)
            .transition(pageTransition)
        case 1:
          AlgorithmBiasMatrixPage(
            selectedAlgorithm: $selectedAlgorithm,
            selectedColumn: $selectedMatrixColumn
          )
          .id(1)
          .transition(pageTransition)
        case 2:
          TokenScrubPage(scrubIndex: $scrubIndex)
            .id(2)
            .transition(pageTransition)
        default:
          LabReadyPage(
            probeReport: probeReport,
            metalSummary: metalSummary,
            isProbing: isProbing,
            selectedPresetID: $selectedPresetID,
            onRunProbe: onRunProbe,
            onChoosePython: onChoosePython
          )
          .id(3)
          .transition(pageTransition)
        }
      }
      .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
      .clipped()
      .padding(.top, 18)
      .padding(.bottom, 24)

      bottomDock
    }
    .padding(.horizontal, 36)
    .padding(.vertical, 28)
    .frame(width: 820, height: 560)
    .background(DesignTokens.Colors.canvasVoid)
    .preferredColorScheme(.dark)
    .focusable()
    .focusEffectDisabled()
    .focused($isTourFocused)
    .onKeyPress(.leftArrow) {
      goBack()
      return .handled
    }
    .onKeyPress(.rightArrow) {
      if currentPage < pageCount - 1 {
        goForward()
      }
      return .handled
    }
    .onKeyPress(.return) {
      handlePrimaryAction()
      return .handled
    }
    .onKeyPress(.escape) {
      onComplete()
      return .handled
    }
    .onAppear {
      isTourFocused = true
      if probeReport == nil && !isProbing {
        onRunProbe()
      }
    }
  }

  private var topBar: some View {
    HStack {
      HStack(spacing: 8) {
        Circle()
          .fill(DesignTokens.Colors.positiveAmber)
          .frame(width: 6, height: 6)
          .accessibilityHidden(true)

        Text(String(format: "MICRORLVR  ·  %02d / %02d", currentPage + 1, pageCount))
          .font(.system(size: 11, weight: .medium, design: .monospaced))
          .tracking(1.2)
          .monoNumeric()
          .foregroundStyle(DesignTokens.Colors.textSecondary)
          .contentTransition(.numericText())
      }

      Spacer()

      Button("Skip", action: onComplete)
        .buttonStyle(.plain)
        .font(.system(size: 12, weight: .medium))
        .foregroundStyle(DesignTokens.Colors.textSecondary)
        .contentShape(Rectangle())
        .keyboardShortcut(.cancelAction)
        .accessibilityLabel("Skip welcome tour")
    }
    .frame(height: 24)
  }

  private var bottomDock: some View {
    HStack(spacing: 16) {
      Button(action: goBack) {
        HStack(spacing: 4) {
          Image(systemName: "chevron.left")
            .font(.system(size: 10, weight: .semibold))
          Text("Back")
            .font(.system(size: 12, weight: .medium))
        }
        .foregroundStyle(currentPage == 0 ? DesignTokens.Colors.textTertiary.opacity(0.45) : DesignTokens.Colors.textSecondary)
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .contentShape(Capsule(style: .continuous))
      }
      .buttonStyle(.plain)
      .disabled(currentPage == 0)
      .accessibilityLabel("Previous page")

      HStack(spacing: 6) {
        ForEach(0..<pageCount, id: \.self) { index in
          Button {
            jumpToPage(index)
          } label: {
            Group {
              if index == currentPage {
                Capsule(style: .continuous)
                  .fill(DesignTokens.Colors.positiveAmber)
                  .frame(width: 18, height: 6)
                  .matchedGeometryEffect(id: "dock-progress-dot", in: tourNamespace)
              } else {
                Circle()
                  .fill(DesignTokens.Colors.neutralSlate.opacity(0.55))
                  .frame(width: 6, height: 6)
              }
            }
            .padding(.vertical, 6)
            .padding(.horizontal, 2)
            .contentShape(Rectangle())
          }
          .buttonStyle(.plain)
          .accessibilityLabel("Go to page \(index + 1)")
          .accessibilityAddTraits(index == currentPage ? .isSelected : [])
        }
      }

      Button(action: handlePrimaryAction) {
        HStack(spacing: 5) {
          Text(currentPage == pageCount - 1 ? "Launch Starter Experiment" : "Continue")
            .font(.system(size: 12, weight: .semibold))
          Image(systemName: currentPage == pageCount - 1 ? "arrow.up.right" : "chevron.right")
            .font(.system(size: 10, weight: .bold))
        }
        .foregroundStyle(DesignTokens.Colors.inkOnSignal)
        .padding(.horizontal, 14)
        .padding(.vertical, 6)
        .background(DesignTokens.Colors.positiveAmber, in: Capsule(style: .continuous))
        .contentShape(Capsule(style: .continuous))
      }
      .buttonStyle(.plain)
      .keyboardShortcut(.defaultAction)
      .accessibilityLabel(currentPage == pageCount - 1 ? "Launch starter experiment" : "Continue to next page")
    }
    .padding(.horizontal, 8)
    .padding(.vertical, 6)
    .background(DesignTokens.Colors.instrumentSurface, in: Capsule(style: .continuous))
    .overlay {
      Capsule(style: .continuous)
        .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
    }
  }

  private func goBack() {
    guard currentPage > 0 else { return }
    movingForward = false
    withAnimation(transitionAnimation) {
      currentPage -= 1
    }
  }

  private func goForward() {
    guard currentPage < pageCount - 1 else { return }
    movingForward = true
    withAnimation(transitionAnimation) {
      currentPage += 1
    }
  }

  private func jumpToPage(_ target: Int) {
    guard target != currentPage, (0..<pageCount).contains(target) else { return }
    movingForward = target > currentPage
    withAnimation(transitionAnimation) {
      currentPage = target
    }
  }

  private func handlePrimaryAction() {
    if currentPage < pageCount - 1 {
      goForward()
    } else {
      if let preset = OnboardingStarterPreset.all.first(where: { $0.id == selectedPresetID }) {
        onApplyPreset(preset)
      }
      onComplete()
    }
  }
}

private let stageSurfaceColor = Color(.sRGB, red: 0.082, green: 0.090, blue: 0.102)

// MARK: - Page 1: Watch Advantages Form Live

private struct AdvantageFormationPage: View {
  @Binding var passCount: Double
  @Environment(\.accessibilityReduceMotion) private var reduceMotion

  private let presets: [(label: String, count: Int)] = [
    ("0/8 All Fail", 0),
    ("2/8 Hard", 2),
    ("4/8 Mixed", 4),
    ("8/8 All Pass", 8),
  ]

  private var passes: Int {
    min(8, max(0, Int(passCount.rounded())))
  }

  private var isZeroVariance: Bool {
    passes == 0 || passes == 8
  }

  private var meanReward: Double {
    Double(passes) / 8.0
  }

  private var hudAdvantageText: String {
    if isZeroVariance { return "0.00" }
    let mag = max(abs(1.0 - meanReward), abs(0.0 - meanReward))
    return String(format: "±%.2f", mag)
  }

  private var springAnim: Animation {
    reduceMotion ? .easeInOut(duration: 0.15) : DesignTokens.Motion.crispSpring
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 18) {
      VStack(alignment: .leading, spacing: 6) {
        Text("Watch Advantages Form Live")
          .font(.system(size: 26, weight: .bold))
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Text("Drag the pass-rate slider to see group advantages and skips respond.")
          .font(.system(size: 13))
          .foregroundStyle(DesignTokens.Colors.textSecondary)
      }

      ZStack(alignment: .topTrailing) {
        RoundedRectangle(cornerRadius: 10, style: .continuous)
          .fill(stageSurfaceColor)
          .overlay {
            RoundedRectangle(cornerRadius: 10, style: .continuous)
              .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
          }

        AdvantageBarsStage(passes: passes, meanReward: meanReward, isZeroVariance: isZeroVariance)
          .padding(.horizontal, 22)
          .padding(.top, 42)
          .padding(.bottom, 18)

        HStack(spacing: 14) {
          hudMetric(label: "PASS RATE", value: "\(passes)/8", valueColor: passes == 0 ? DesignTokens.Colors.crimsonText : DesignTokens.Colors.textPrimary)
          hudMetric(label: "ADVANTAGE", value: hudAdvantageText, valueColor: isZeroVariance ? DesignTokens.Colors.slateText : DesignTokens.Colors.positiveAmber)
          hudMetric(
            label: "STATUS",
            value: isZeroVariance ? "Zero-Var Skip" : "Active",
            valueColor: isZeroVariance ? DesignTokens.Colors.slateText : DesignTokens.Colors.verifiedTeal
          )
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(DesignTokens.Colors.instrumentSurface.opacity(0.92), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
        .padding(.top, 10)
        .padding(.trailing, 12)
      }
      .frame(maxHeight: .infinity)

      HStack(spacing: 16) {
        Slider(value: $passCount, in: 0...8, step: 1) {
          Text("Pass count")
        } minimumValueLabel: {
          Text("0")
            .font(DesignTokens.Typography.monoLabel)
            .monoNumeric()
            .foregroundStyle(DesignTokens.Colors.textTertiary)
        } maximumValueLabel: {
          Text("8")
            .font(DesignTokens.Typography.monoLabel)
            .monoNumeric()
            .foregroundStyle(DesignTokens.Colors.textTertiary)
        }
        .labelsHidden()
        .frame(maxWidth: 260)
        .tint(DesignTokens.Colors.positiveAmber)
        .accessibilityLabel("Verified pass count out of 8")

        Spacer()

        HStack(spacing: 6) {
          ForEach(presets, id: \.count) { preset in
            let isActive = passes == preset.count
            Button {
              withAnimation(springAnim) {
                passCount = Double(preset.count)
              }
            } label: {
              Text(preset.label)
                .font(DesignTokens.Typography.monoLabel)
                .monoNumeric()
                .foregroundStyle(isActive ? DesignTokens.Colors.textPrimary : DesignTokens.Colors.textSecondary)
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(
                  isActive ? DesignTokens.Colors.controlWell : DesignTokens.Colors.instrumentSurface,
                  in: RoundedRectangle(cornerRadius: 6, style: .continuous)
                )
                .contentShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            }
            .buttonStyle(.plain)
          }
        }
      }
    }
    .animation(springAnim, value: passes)
  }

  private func hudMetric(label: String, value: String, valueColor: Color) -> some View {
    HStack(spacing: 5) {
      Text(label)
        .font(.system(size: 9, weight: .medium, design: .monospaced))
        .tracking(0.6)
        .foregroundStyle(DesignTokens.Colors.textTertiary)
      Text(value)
        .font(.system(size: 11, weight: .semibold, design: .monospaced))
        .monoNumeric()
        .foregroundStyle(valueColor)
        .contentTransition(.numericText())
    }
  }
}

private struct AdvantageBarsStage: View {
  let passes: Int
  let meanReward: Double
  let isZeroVariance: Bool

  var body: some View {
    GeometryReader { proxy in
      let w = max(1, proxy.size.width)
      let labelW: CGFloat = 28
      let dotW: CGFloat = 18
      let plotW = max(1, w - labelW - dotW)
      let centerX = labelW + plotW * 0.5
      let maxHalf = plotW * 0.44

      ZStack(alignment: .topLeading) {
        // Subtle vertical reference gridlines.
        ForEach([-1.0, -0.5, 0.0, 0.5, 1.0], id: \.self) { tick in
          Rectangle()
            .fill(tick == 0 ? DesignTokens.Colors.hairlineStrong : DesignTokens.Colors.hairline)
            .frame(width: 1)
            .offset(x: centerX + CGFloat(tick) * maxHalf)
        }

        VStack(spacing: 8) {
          ForEach(0..<8, id: \.self) { index in
            let passed = index < passes
            let advantage = isZeroVariance ? 0.0 : ((passed ? 1.0 : 0.0) - meanReward)
            let barW = isZeroVariance ? 34.0 : max(8.0, CGFloat(abs(advantage)) * maxHalf)
            let barColor = isZeroVariance
              ? DesignTokens.Colors.neutralSlate.opacity(0.45)
              : (advantage >= 0 ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.negativeCrimson)

            HStack(spacing: 0) {
              Text("R\(index + 1)")
                .font(.system(size: 10, weight: .medium, design: .monospaced))
                .monoNumeric()
                .foregroundStyle(DesignTokens.Colors.textTertiary)
                .frame(width: labelW, alignment: .leading)

              ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: 3, style: .continuous)
                  .fill(DesignTokens.Colors.panelGraphite.opacity(0.55))
                  .frame(height: 14)

                RoundedRectangle(cornerRadius: 2.5, style: .continuous)
                  .fill(barColor)
                  .frame(width: barW, height: 10)
                  .offset(
                    x: isZeroVariance
                      ? plotW * 0.5 - barW * 0.5
                      : (advantage >= 0 ? plotW * 0.5 + 1.5 : plotW * 0.5 - 1.5 - barW)
                  )

                if isZeroVariance {
                  Text("Skipped")
                    .font(.system(size: 9, weight: .medium, design: .monospaced))
                    .foregroundStyle(DesignTokens.Colors.slateText)
                    .offset(x: plotW * 0.5 + 26)
                }
              }
              .frame(width: plotW, height: 14)

              Circle()
                .fill(passed ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.neutralSlate.opacity(0.28))
                .frame(width: 6, height: 6)
                .frame(width: dotW, alignment: .trailing)
            }
            .frame(maxHeight: .infinity)
          }
        }
      }
    }
  }
}

// MARK: - Page 2: Fix Length Bias & Clip-Higher

private struct AlgorithmBiasMatrixPage: View {
  @Binding var selectedAlgorithm: AlgorithmVariant
  @Binding var selectedColumn: Int
  @Namespace private var algoNamespace
  @Environment(\.accessibilityReduceMotion) private var reduceMotion

  private struct RolloutSampleSpec {
    let label: String
    let tokens: Int
    let passed: Bool
  }

  private let samples: [RolloutSampleSpec] = [
    RolloutSampleSpec(label: "R1", tokens: 96, passed: true),
    RolloutSampleSpec(label: "R2", tokens: 144, passed: false),
    RolloutSampleSpec(label: "R3", tokens: 208, passed: true),
    RolloutSampleSpec(label: "R4", tokens: 480, passed: false),
    RolloutSampleSpec(label: "R5", tokens: 128, passed: true),
    RolloutSampleSpec(label: "R6", tokens: 352, passed: true),
    RolloutSampleSpec(label: "R7", tokens: 256, passed: false),
    RolloutSampleSpec(label: "R8", tokens: 512, passed: false),
  ]

  private var springAnim: Animation {
    reduceMotion ? .easeInOut(duration: 0.15) : DesignTokens.Motion.crispSpring
  }

  private func relativeWeight(for sample: RolloutSampleSpec) -> Double {
    switch selectedAlgorithm {
    case .grpo:
      // 1/|o_i| per-response norm: short completions dominate per-token weight; long wrong dilute penalty.
      return min(1.0, 128.0 / Double(sample.tokens))
    case .drGRPO:
      // Fixed 1/L_max removes length skew evenly across short and long completions.
      return 0.56
    case .dapo:
      // Token-level averaging + Clip-Higher preserves passing exploration weight; long wrong capped cleanly.
      return sample.passed ? min(0.95, 0.52 + Double(sample.tokens) / 1400.0) : 0.42
    }
  }

  private func note(for sample: RolloutSampleSpec) -> String {
    switch selectedAlgorithm {
    case .grpo:
      return sample.passed ? "1/|o_i| boosts short answers" : "Long wrong diluted per token"
    case .drGRPO:
      return "Fixed 1/L_max removes length bias"
    case .dapo:
      return sample.passed ? "Clip-Higher 0.28 preserves exploration" : "Token-level loss, 0-var groups skipped"
    }
  }

  var body: some View {
    let active = samples[min(samples.count - 1, max(0, selectedColumn))]
    let activeWeight = relativeWeight(for: active)

    VStack(alignment: .leading, spacing: 18) {
      VStack(alignment: .leading, spacing: 6) {
        Text("Fix Length Bias & Clip-Higher")
          .font(.system(size: 26, weight: .bold))
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Text("Switch algorithms to inspect gradient weight across short and long rollouts.")
          .font(.system(size: 13))
          .foregroundStyle(DesignTokens.Colors.textSecondary)
      }

      VStack(spacing: 0) {
        HStack(alignment: .bottom, spacing: 12) {
          ForEach(Array(samples.enumerated()), id: \.offset) { idx, sample in
            let isSelected = idx == selectedColumn
            let weight = relativeWeight(for: sample)
            let activeCells = max(1, Int((weight * 8.0).rounded()))
            let cellTint: Color = {
              if sample.passed {
                return selectedAlgorithm == .dapo ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.verifiedTeal
              }
              return DesignTokens.Colors.negativeCrimson
            }()

            Button {
              withAnimation(springAnim) {
                selectedColumn = idx
              }
            } label: {
              VStack(spacing: 6) {
                VStack(spacing: 4) {
                  ForEach((0..<8).reversed(), id: \.self) { row in
                    let isLit = row < activeCells
                    RoundedRectangle(cornerRadius: 3, style: .continuous)
                      .fill(isLit ? cellTint.opacity(0.32 + Double(row + 1) * 0.08) : DesignTokens.Colors.panelGraphite.opacity(0.5))
                      .frame(height: 18)
                  }
                }

                VStack(spacing: 1) {
                  Text(sample.label)
                    .font(.system(size: 11, weight: isSelected ? .semibold : .medium, design: .monospaced))
                    .foregroundStyle(isSelected ? DesignTokens.Colors.textPrimary : DesignTokens.Colors.textSecondary)
                  Text("\(sample.tokens)")
                    .font(.system(size: 9, design: .monospaced))
                    .monoNumeric()
                    .foregroundStyle(DesignTokens.Colors.textTertiary)
                }

                Rectangle()
                  .fill(isSelected ? DesignTokens.Colors.positiveAmber : Color.clear)
                  .frame(width: 24, height: 2)
              }
              .padding(.horizontal, 6)
              .padding(.top, 10)
              .padding(.bottom, 6)
              .frame(maxWidth: .infinity)
              .background(
                isSelected ? DesignTokens.Colors.controlWell.opacity(0.55) : Color.clear,
                in: RoundedRectangle(cornerRadius: 8, style: .continuous)
              )
              .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            }
            .buttonStyle(.plain)
            .accessibilityLabel("\(sample.label), \(sample.passed ? "Pass" : "Wrong"), \(sample.tokens) tokens")
            .accessibilityAddTraits(isSelected ? .isSelected : [])
          }
        }
        .padding(.horizontal, 18)
        .padding(.top, 16)
        .padding(.bottom, 10)

        Divider()
          .overlay(DesignTokens.Colors.hairline)

        HStack(spacing: 12) {
          Text("\(active.label) · \(active.passed ? "Pass" : "Wrong") (\(active.tokens) tok)")
            .font(DesignTokens.Typography.monoLabel)
            .monoNumeric()
            .foregroundStyle(active.passed ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.crimsonText)
            .contentTransition(.numericText())

          Spacer()

          Text(String(format: "Grad Weight %.2f×", activeWeight))
            .font(DesignTokens.Typography.monoLabel)
            .monoNumeric()
            .foregroundStyle(DesignTokens.Colors.textPrimary)
            .contentTransition(.numericText())

          Text("·")
            .foregroundStyle(DesignTokens.Colors.textTertiary)

          Text(note(for: active))
            .font(.system(size: 11))
            .foregroundStyle(DesignTokens.Colors.textSecondary)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 12)
      }
      .frame(maxHeight: .infinity)
      .background(stageSurfaceColor, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: 10, style: .continuous)
          .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
      }

      HStack(spacing: 4) {
        ForEach(AlgorithmVariant.allCases) { variant in
          let isSelected = selectedAlgorithm == variant
          Button {
            withAnimation(springAnim) {
              selectedAlgorithm = variant
            }
          } label: {
            Text(variant.displayName)
              .font(.system(size: 12, weight: isSelected ? .semibold : .medium))
              .foregroundStyle(isSelected ? DesignTokens.Colors.textPrimary : DesignTokens.Colors.textSecondary)
              .padding(.horizontal, 18)
              .padding(.vertical, 7)
              .background {
                if isSelected {
                  RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(DesignTokens.Colors.controlWell)
                    .matchedGeometryEffect(id: "algo-flat-pill", in: algoNamespace)
                }
              }
              .contentShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
          }
          .buttonStyle(.plain)
          .accessibilityAddTraits(isSelected ? .isSelected : [])
        }
      }
      .padding(3)
      .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: 8, style: .continuous)
          .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
      }
    }
  }
}

// MARK: - Page 3: Inspect Every Token in Memory

private struct TokenScrubPage: View {
  @Binding var scrubIndex: Int

  private struct ScrubToken {
    let text: String
    let entropy: Double
    let logprob: Double
    let advantage: Double
    let kl: Double
    let isTransition: Bool
  }

  private static let traceTokens: [ScrubToken] = {
    let sampleLexicon = [
      "<think>", "Let", "us", "factor", "x^2", "-", "5x", "+", "6", "=", "0", ".",
      "Find", "two", "roots", "whose", "sum", "is", "5", "and", "product", "is", "6", ".",
      "Pairs:", "(1,6)", "(2,3)", "->", "2+3=5", ",", "2*3=6", ".",
      "So", "(x-2)", "(x-3)", "=", "0", "gives", "x=2", "or", "x=3", "</think>",
      "\\boxed{", "2", ",", "3", "}", "\n",
      "Check:", "4", "-", "10", "+", "6", "=", "0", ".", "Exact", "match", "verified", ".", "Done", ".", "EOS",
    ]
    return (0..<sampleLexicon.count).map { i in
      let x = Double(i) / Double(max(1, sampleLexicon.count - 1))
      // Reasoning transition peak around index 41–42 (</think> -> \boxed{).
      let distPeak = (Double(i) - 42.0) / 5.5
      let peak = exp(-(distPeak * distPeak))
      let earlyPeak = exp(-pow((Double(i) - 16.0) / 7.0, 2.0)) * 0.48
      let ent = min(2.4, max(0.14, 0.28 + earlyPeak + peak * 1.56 + 0.08 * sin(Double(i) * 0.9)))
      let lp = max(-4.0, -ent * 0.92 - 0.06)
      let adv = i >= 41 && i <= 46 ? 0.68 : (i >= 14 && i <= 30 ? 0.42 : 0.25 - 0.08 * cos(x * .pi * 2.0))
      let kl = max(0.002, 0.012 + peak * 0.084 + earlyPeak * 0.025)
      let isTrans = i == 0 || i == 41 || i == 42 || i == 46
      return ScrubToken(text: sampleLexicon[i], entropy: ent, logprob: lp, advantage: adv, kl: kl, isTransition: isTrans)
    }
  }()

  private var clampedIndex: Int {
    min(Self.traceTokens.count - 1, max(0, scrubIndex))
  }

  private var activeToken: ScrubToken {
    Self.traceTokens[clampedIndex]
  }

  var body: some View {
    let token = activeToken
    let normX = CGFloat(clampedIndex) / CGFloat(max(1, Self.traceTokens.count - 1))

    VStack(alignment: .leading, spacing: 18) {
      VStack(alignment: .leading, spacing: 6) {
        Text("Inspect Every Token in Memory")
          .font(.system(size: 26, weight: .bold))
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Text("Scrub the entropy ribbon to inspect per-token policy shifts.")
          .font(.system(size: 13))
          .foregroundStyle(DesignTokens.Colors.textSecondary)
      }

      VStack(spacing: 18) {
        GeometryReader { proxy in
          let w = max(1, proxy.size.width)
          let h = max(1, proxy.size.height)
          let padX: CGFloat = 20
          let plotW = max(1, w - padX * 2)
          let scrubX = padX + normX * plotW
          let badgeX = min(max(scrubX, 86), w - 86)

          ZStack(alignment: .topLeading) {
            Canvas(opaque: false, colorMode: .linear, rendersAsynchronously: false) { context, size in
              let chartW = max(1, size.width - padX * 2)
              let topPad: CGFloat = 42
              let bottomPad: CGFloat = 16
              let chartH = max(1, size.height - topPad - bottomPad)
              let maxE: CGFloat = 2.4

              // Faint horizontal gridlines.
              for step in 0...3 {
                let gy = topPad + chartH * (CGFloat(step) / 3.0)
                var gPath = Path()
                gPath.move(to: CGPoint(x: padX, y: gy))
                gPath.addLine(to: CGPoint(x: padX + chartW, y: gy))
                context.stroke(gPath, with: .color(DesignTokens.Palette.hairline.color), lineWidth: 1)
              }

              // Entropy curve path + subtle vertical fill.
              var linePath = Path()
              var fillPath = Path()
              let count = Self.traceTokens.count
              for i in 0..<count {
                let px = padX + (CGFloat(i) / CGFloat(count - 1)) * chartW
                let py = topPad + chartH * (1.0 - CGFloat(Self.traceTokens[i].entropy) / maxE)
                if i == 0 {
                  linePath.move(to: CGPoint(x: px, y: py))
                  fillPath.move(to: CGPoint(x: px, y: topPad + chartH))
                  fillPath.addLine(to: CGPoint(x: px, y: py))
                } else {
                  linePath.addLine(to: CGPoint(x: px, y: py))
                  fillPath.addLine(to: CGPoint(x: px, y: py))
                }
              }
              fillPath.addLine(to: CGPoint(x: padX + chartW, y: topPad + chartH))
              fillPath.closeSubpath()

              context.fill(fillPath, with: .color(DesignTokens.Palette.verifiedTeal.color.opacity(0.10)))
              context.stroke(linePath, with: .color(DesignTokens.Palette.verifiedTeal.color), lineWidth: 2)

              // Highlight reasoning transition peak in Signal Amber.
              var peakPath = Path()
              for i in 37...47 where i < count {
                let px = padX + (CGFloat(i) / CGFloat(count - 1)) * chartW
                let py = topPad + chartH * (1.0 - CGFloat(Self.traceTokens[i].entropy) / maxE)
                if i == 37 {
                  peakPath.move(to: CGPoint(x: px, y: py))
                } else {
                  peakPath.addLine(to: CGPoint(x: px, y: py))
                }
              }
              context.stroke(peakPath, with: .color(DesignTokens.Palette.positiveAmber.color), lineWidth: 2.5)

              // Vertical scrub hairline + active node dot.
              let activeX = padX + (CGFloat(clampedIndex) / CGFloat(count - 1)) * chartW
              let activeY = topPad + chartH * (1.0 - CGFloat(Self.traceTokens[clampedIndex].entropy) / maxE)
              var scrubLine = Path()
              scrubLine.move(to: CGPoint(x: activeX, y: topPad - 8))
              scrubLine.addLine(to: CGPoint(x: activeX, y: topPad + chartH + 4))
              context.stroke(scrubLine, with: .color(DesignTokens.Palette.textPrimary.color.opacity(0.45)), lineWidth: 1)

              let dotColor = Self.traceTokens[clampedIndex].isTransition
                ? DesignTokens.Palette.positiveAmber.color
                : DesignTokens.Palette.verifiedTeal.color
              context.fill(Path(ellipseIn: CGRect(x: activeX - 4, y: activeY - 4, width: 8, height: 8)), with: .color(dotColor))
            }

            HStack(spacing: 6) {
              Text("#\(clampedIndex)")
                .foregroundStyle(DesignTokens.Colors.textTertiary)
              Text("\"\(token.text)\"")
                .foregroundStyle(token.isTransition ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.textPrimary)
              Text(String(format: "H %.2f", token.entropy))
                .foregroundStyle(DesignTokens.Colors.verifiedTeal)
            }
            .font(.system(size: 11, weight: .medium, design: .monospaced))
            .monoNumeric()
            .padding(.horizontal, 9)
            .padding(.vertical, 4)
            .background(DesignTokens.Colors.controlWell, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            .position(x: badgeX, y: 18)
          }
          .contentShape(Rectangle())
          .gesture(
            DragGesture(minimumDistance: 0)
              .onChanged { value in
                updateScrub(x: value.location.x, width: w, padX: padX)
              }
          )
          .onContinuousHover { phase in
            if case .active(let loc) = phase {
              updateScrub(x: loc.x, width: w, padX: padX)
            }
          }
          .frame(height: h)
        }
        .frame(maxHeight: .infinity)

        Divider()
          .overlay(DesignTokens.Colors.hairline)
          .padding(.horizontal, 20)

        VStack(spacing: 10) {
          metricBar(
            label: "Log-Prob",
            value: min(1.0, max(0.0, (token.logprob + 4.0) / 4.0)),
            readout: String(format: "%.2f", token.logprob),
            tint: DesignTokens.Colors.neutralSlate
          )
          metricBar(
            label: "Entropy",
            value: min(1.0, token.entropy / 2.4),
            readout: String(format: "%.2f", token.entropy),
            tint: DesignTokens.Colors.verifiedTeal
          )
          metricBar(
            label: "Advantage (+A)",
            value: min(1.0, max(0.0, token.advantage)),
            readout: String(format: "%+.2f", token.advantage),
            tint: DesignTokens.Colors.positiveAmber
          )
          metricBar(
            label: "KL (k3)",
            value: min(1.0, token.kl / 0.12),
            readout: String(format: "%.3f", token.kl),
            tint: token.kl > 0.06 ? DesignTokens.Colors.negativeCrimson : DesignTokens.Colors.verifiedTeal
          )
        }
        .padding(.horizontal, 20)
        .padding(.bottom, 16)
      }
      .background(stageSurfaceColor, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: 10, style: .continuous)
          .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
      }
    }
  }

  private func updateScrub(x: CGFloat, width: CGFloat, padX: CGFloat) {
    let plotW = max(1, width - padX * 2)
    let ratio = min(1, max(0, (x - padX) / plotW))
    let next = Int((ratio * CGFloat(Self.traceTokens.count - 1)).rounded())
    if next != scrubIndex {
      scrubIndex = next
    }
  }

  private func metricBar(label: String, value: Double, readout: String, tint: Color) -> some View {
    HStack(spacing: 12) {
      Text(label)
        .font(.system(size: 11, weight: .medium))
        .foregroundStyle(DesignTokens.Colors.textSecondary)
        .frame(width: 96, alignment: .leading)

      GeometryReader { proxy in
        ZStack(alignment: .leading) {
          RoundedRectangle(cornerRadius: 3, style: .continuous)
            .fill(DesignTokens.Colors.panelGraphite)
          RoundedRectangle(cornerRadius: 3, style: .continuous)
            .fill(tint)
            .frame(width: max(4, proxy.size.width * value))
        }
      }
      .frame(height: 6)

      Text(readout)
        .font(DesignTokens.Typography.monoLabel)
        .monoNumeric()
        .foregroundStyle(DesignTokens.Colors.textPrimary)
        .frame(width: 54, alignment: .trailing)
        .contentTransition(.numericText())
    }
  }
}

// MARK: - Page 4: Your Lab Is Ready

private struct LabReadyPage: View {
  let probeReport: PythonEnvironmentReport?
  let metalSummary: MetalDeviceSummary
  let isProbing: Bool
  @Binding var selectedPresetID: String
  let onRunProbe: () -> Void
  let onChoosePython: () -> Void

  @Namespace private var presetNamespace
  @Environment(\.accessibilityReduceMotion) private var reduceMotion

  private let shortLabels: [String: String] = [
    OnboardingStarterPreset.fastSmokeTest.id: "Fast Math",
    OnboardingStarterPreset.reasoningModelLab.id: "Reasoning",
    OnboardingStarterPreset.dapoCodeAndSQL.id: "DAPO Code",
  ]

  private var selectedPreset: OnboardingStarterPreset {
    OnboardingStarterPreset.all.first(where: { $0.id == selectedPresetID }) ?? .fastSmokeTest
  }

  private var chipDetail: String {
    guard let report = probeReport else { return isProbing ? "Probing hardware…" : "Not probed" }
    let unified = String(format: "%.1f GiB Unified", report.hardware.physicalMemoryGiB)
    if metalSummary.isAvailable {
      let metal = MemorySnapshot.formatGiB(metalSummary.recommendedMaxWorkingSetBytes, decimals: 2)
      return "\(report.hardware.chipName) · \(unified) · \(metal) Metal"
    }
    return "\(report.hardware.chipName) · \(unified)"
  }

  private var pythonDetail: String {
    guard let report = probeReport else { return isProbing ? "Inspecting runtime…" : "Not probed" }
    guard report.pythonExists else { return "Python executable not found" }
    let ver = report.pythonVersion.map { "v\($0)" } ?? "Unknown"
    let installed = report.packages.filter { $0.isRequired && $0.isSatisfied }.map(\.name)
    let missing = report.packages.filter { $0.isRequired && !$0.isSatisfied }.map(\.name)
    if missing.isEmpty {
      return "\(ver) · \(installed.joined(separator: ", "))"
    }
    return "\(ver) · Missing: \(missing.joined(separator: ", "))"
  }

  private var modelsDetail: String {
    guard let report = probeReport else { return isProbing ? "Scanning Hugging Face cache…" : "Not probed" }
    let count = report.cachedModels.count
    guard count > 0 else { return "No cached models found" }
    let shortNames = report.cachedModels.prefix(2).map { model in
      model.modelID.split(separator: "/").last.map(String.init) ?? model.modelID
    }
    return "\(shortNames.joined(separator: ", ")) (\(count) total)"
  }

  private var presetSummaryLine: String {
    let model = selectedPreset.resolvedModelID(cachedModels: probeReport?.cachedModels ?? [])
    let shortModel = model.split(separator: "/").last.map(String.init) ?? model
    return "\(shortModel) · \(selectedPreset.algorithm.shortLabel) · G=\(selectedPreset.groupSize) · L=\(selectedPreset.maxCompletionTokens) · \(selectedPreset.totalSteps) steps"
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 20) {
      VStack(alignment: .leading, spacing: 6) {
        Text("Your Lab Is Ready")
          .font(.system(size: 26, weight: .bold))
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Text("Apple Silicon, MLX runtime, and cached local models verified.")
          .font(.system(size: 13))
          .foregroundStyle(DesignTokens.Colors.textSecondary)
      }

      VStack(spacing: 0) {
        statusRow(
          title: "Chip & Memory",
          detail: chipDetail,
          badge: statusBadge(ok: (probeReport?.hardware.isAppleSilicon ?? false) && metalSummary.isAvailable)
        )
        rowDivider
        statusRow(
          title: "Python & MLX Runtime",
          detail: pythonDetail,
          badge: statusBadge(ok: (probeReport?.pythonExists ?? false) && (probeReport?.hasRequiredPackages ?? false)),
          action: {
            if let r = probeReport, !r.pythonExists || !r.hasRequiredPackages {
              return AnyView(
                Button("Choose…", action: onChoosePython)
                  .buttonStyle(.bordered)
                  .controlSize(.small)
              )
            }
            return nil
          }()
        )
        rowDivider
        statusRow(
          title: "Cached Local Models",
          detail: modelsDetail,
          badge: statusBadge(ok: !(probeReport?.cachedModels.isEmpty ?? true), warnWhenFalse: true)
        )
        rowDivider
        VStack(alignment: .leading, spacing: 8) {
          HStack(spacing: 12) {
            Text("Starter Preset")
              .font(.system(size: 13, weight: .semibold))
              .foregroundStyle(DesignTokens.Colors.textPrimary)
            Spacer()
            HStack(spacing: 3) {
              ForEach(OnboardingStarterPreset.all) { preset in
                let isSelected = selectedPresetID == preset.id
                Button {
                  withAnimation(reduceMotion ? .easeInOut(duration: 0.15) : DesignTokens.Motion.crispSpring) {
                    selectedPresetID = preset.id
                  }
                } label: {
                  Text(shortLabels[preset.id] ?? preset.title)
                    .font(.system(size: 11.5, weight: isSelected ? .semibold : .medium))
                    .foregroundStyle(isSelected ? DesignTokens.Colors.textPrimary : DesignTokens.Colors.textSecondary)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 5)
                    .background {
                      if isSelected {
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                          .fill(DesignTokens.Colors.controlWell)
                          .matchedGeometryEffect(id: "ready-preset-pill", in: presetNamespace)
                      }
                    }
                    .contentShape(RoundedRectangle(cornerRadius: 5, style: .continuous))
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(isSelected ? .isSelected : [])
              }
            }
            .padding(3)
            .background(DesignTokens.Colors.panelGraphite, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
            .overlay {
              RoundedRectangle(cornerRadius: 7, style: .continuous)
                .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
            }
          }

          Text(presetSummaryLine)
            .font(DesignTokens.Typography.monoLabel)
            .monoNumeric()
            .foregroundStyle(DesignTokens.Colors.textSecondary)
            .lineLimit(1)
            .truncationMode(.middle)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 16)
      }
      .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: 10, style: .continuous)
          .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
      }

      HStack {
        Spacer()
        Button {
          onRunProbe()
        } label: {
          HStack(spacing: 6) {
            if isProbing {
              ProgressView()
                .controlSize(.small)
            } else {
              Image(systemName: "arrow.clockwise")
                .font(.system(size: 11, weight: .medium))
            }
            Text("Re-Probe Environment")
              .font(.system(size: 12, weight: .medium))
          }
          .foregroundStyle(DesignTokens.Colors.textSecondary)
          .padding(.horizontal, 12)
          .padding(.vertical, 6)
          .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(isProbing)
        Spacer()
      }

      Spacer(minLength: 0)
    }
    .task {
      if probeReport == nil && !isProbing {
        onRunProbe()
      }
    }
  }

  private var rowDivider: some View {
    Divider()
      .overlay(DesignTokens.Colors.hairline)
      .padding(.horizontal, 20)
  }

  private func statusBadge(ok: Bool, warnWhenFalse: Bool = false) -> (text: String, symbol: String, color: Color) {
    guard probeReport != nil else {
      return (isProbing ? "Probing" : "Pending", "clock", DesignTokens.Colors.textTertiary)
    }
    if ok {
      return ("Ready", "checkmark", DesignTokens.Colors.verifiedTeal)
    }
    if warnWhenFalse {
      return ("Missing", "exclamationmark.triangle.fill", DesignTokens.Colors.positiveAmber)
    }
    return ("Action Needed", "exclamationmark.triangle.fill", DesignTokens.Colors.positiveAmber)
  }

  private func statusRow(
    title: String,
    detail: String,
    badge: (text: String, symbol: String, color: Color),
    action: AnyView? = nil
  ) -> some View {
    HStack(spacing: 14) {
      VStack(alignment: .leading, spacing: 3) {
        Text(title)
          .font(.system(size: 13, weight: .semibold))
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Text(detail)
          .font(DesignTokens.Typography.monoLabel)
          .monoNumeric()
          .foregroundStyle(DesignTokens.Colors.textSecondary)
          .lineLimit(1)
          .truncationMode(.middle)
      }

      Spacer(minLength: 12)

      if let action {
        action
      }

      HStack(spacing: 5) {
        Image(systemName: badge.symbol)
          .font(.system(size: 10, weight: .bold))
          .accessibilityHidden(true)
        Text(badge.text)
          .font(.system(size: 11, weight: .semibold))
      }
      .foregroundStyle(badge.color)
    }
    .padding(.horizontal, 20)
    .padding(.vertical, 16)
  }
}
