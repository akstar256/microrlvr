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
  @State private var selectedAlgorithm: AlgorithmVariant = .drGRPO
  @State private var selectedPresetID: String = OnboardingStarterPreset.fastSmokeTest.id
  @FocusState private var isTourFocused: Bool

  private let pageTitles = ["Welcome", "Algorithms", "Hardware", "Launch"]
  private let pageCount = 4

  private var transitionAnimation: Animation {
    reduceMotion ? .easeInOut(duration: 0.2) : DesignTokens.Motion.crispSpring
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
      topChrome
      Divider()
        .overlay(DesignTokens.Colors.hairline)

      ZStack {
        switch currentPage {
        case 0:
          OnboardingHeroPage(isActive: currentPage == 0)
            .id(0)
            .transition(pageTransition)
        case 1:
          OnboardingAlgorithmsPage(selectedAlgorithm: $selectedAlgorithm)
            .id(1)
            .transition(pageTransition)
        case 2:
          OnboardingHardwarePage(
            probeReport: probeReport,
            metalSummary: metalSummary,
            isProbing: isProbing,
            onRunProbe: onRunProbe,
            onChoosePython: onChoosePython
          )
          .id(2)
          .transition(pageTransition)
        default:
          OnboardingStarterPresetPage(
            cachedModels: probeReport?.cachedModels ?? [],
            selectedPresetID: $selectedPresetID,
            currentRecipe: currentRecipe
          )
          .id(3)
          .transition(pageTransition)
        }
      }
      .frame(maxWidth: .infinity, maxHeight: .infinity)
      .clipped()
      .background(DesignTokens.Colors.canvasVoid)

      Divider()
        .overlay(DesignTokens.Colors.hairline)
      bottomChrome
    }
    .frame(width: 760, height: 540)
    .background(DesignTokens.Colors.canvasVoid)
    .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
    .overlay {
      RoundedRectangle(cornerRadius: 12, style: .continuous)
        .strokeBorder(DesignTokens.Colors.hairlineStrong, lineWidth: 1)
    }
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

  private var topChrome: some View {
    HStack(spacing: DesignTokens.Spacing.md) {
      HStack(spacing: 8) {
        Image(systemName: "waveform.path.ecg")
          .font(.system(size: 12, weight: .semibold))
          .foregroundStyle(DesignTokens.Colors.positiveAmber)
          .frame(width: 24, height: 24)
          .background(DesignTokens.Colors.panelGraphite, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
          .overlay {
            RoundedRectangle(cornerRadius: 6, style: .continuous)
              .strokeBorder(DesignTokens.Colors.hairlineStrong, lineWidth: 1)
          }
          .accessibilityHidden(true)

        Text("MicroRLVR")
          .font(.system(size: 13, weight: .semibold))
          .foregroundStyle(DesignTokens.Colors.textPrimary)
      }
      .frame(width: 132, alignment: .leading)

      Spacer(minLength: 8)

      HStack(spacing: 4) {
        ForEach(0..<pageCount, id: \.self) { index in
          let isCurrent = index == currentPage
          let isCompleted = index < currentPage
          Button {
            jumpToPage(index)
          } label: {
            HStack(spacing: 5) {
              Circle()
                .fill(
                  isCurrent
                    ? DesignTokens.Colors.positiveAmber
                    : (isCompleted ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.neutralSlate)
                )
                .frame(width: 5, height: 5)
              Text(pageTitles[index])
                .font(.system(size: 11, weight: isCurrent ? .semibold : .medium))
                .foregroundStyle(isCurrent ? DesignTokens.Colors.textPrimary : DesignTokens.Colors.textSecondary)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background {
              if isCurrent {
                Capsule(style: .continuous)
                  .fill(DesignTokens.Colors.controlWell)
                  .overlay {
                    Capsule(style: .continuous)
                      .strokeBorder(DesignTokens.Colors.hairlineStrong, lineWidth: 1)
                  }
                  .matchedGeometryEffect(id: "onboarding-step-pill", in: tourNamespace)
              }
            }
            .contentShape(Capsule(style: .continuous))
          }
          .buttonStyle(.plain)
          .accessibilityLabel("Step \(index + 1): \(pageTitles[index])")
          .accessibilityAddTraits(isCurrent ? .isSelected : [])
        }
      }
      .padding(3)
      .background(DesignTokens.Colors.instrumentSurface, in: Capsule(style: .continuous))
      .overlay {
        Capsule(style: .continuous)
          .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
      }

      Spacer(minLength: 8)

      HStack {
        Spacer()
        Button("Skip", action: onComplete)
          .buttonStyle(.plain)
          .font(.system(size: 12, weight: .medium))
          .foregroundStyle(DesignTokens.Colors.textSecondary)
          .padding(.horizontal, 10)
          .padding(.vertical, 5)
          .contentShape(Rectangle())
          .keyboardShortcut(.cancelAction)
          .accessibilityLabel("Skip welcome tour")
      }
      .frame(width: 132)
    }
    .padding(.horizontal, 20)
    .frame(height: 52)
    .background(DesignTokens.Colors.instrumentSurface)
  }

  private var bottomChrome: some View {
    HStack(spacing: DesignTokens.Spacing.md) {
      HStack(spacing: DesignTokens.Spacing.md) {
        Text("\(currentPage + 1) of \(pageCount)")
          .font(DesignTokens.Typography.monoLabel)
          .monoNumeric()
          .foregroundStyle(DesignTokens.Colors.textTertiary)
          .contentTransition(.numericText())

        if currentPage == pageCount - 1 {
          Button("Keep Current Recipe", action: onComplete)
            .buttonStyle(.plain)
            .font(.system(size: 12, weight: .medium))
            .foregroundStyle(DesignTokens.Colors.textSecondary)
            .contentShape(Rectangle())
        }
      }

      Spacer()

      if currentPage > 0 {
        Button("Back", action: goBack)
          .buttonStyle(.bordered)
          .controlSize(.regular)
          .accessibilityLabel("Previous onboarding page")
      }

      Button(action: handlePrimaryAction) {
        Text(currentPage == pageCount - 1 ? "Start Experimenting" : "Continue")
          .font(.system(size: 12, weight: .semibold))
          .foregroundStyle(DesignTokens.Colors.inkOnSignal)
          .padding(.horizontal, 16)
          .padding(.vertical, 7)
          .background(DesignTokens.Colors.positiveAmber, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
          .contentShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
      }
      .buttonStyle(.plain)
      .keyboardShortcut(.defaultAction)
      .accessibilityLabel(currentPage == pageCount - 1 ? "Start experimenting with selected recipe" : "Continue to next page")
    }
    .padding(.horizontal, 20)
    .frame(height: 60)
    .background(DesignTokens.Colors.instrumentSurface)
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

// MARK: - Page 1: Live Animated Rollout Field Hero

private struct OnboardingHeroPage: View {
  let isActive: Bool
  @Environment(\.accessibilityReduceMotion) private var reduceMotion
  @State private var appeared = false

  private let capabilities: [(title: String, symbol: String, accent: Color)] = [
    ("MLX Zero-Copy LoRA", "memorychip", DesignTokens.Colors.positiveAmber),
    ("120fps Metal Shaders", "gauge.with.needle", DesignTokens.Colors.verifiedTeal),
    ("Deterministic Verifiers", "checkmark.shield", DesignTokens.Colors.textSecondary),
  ]

  var body: some View {
    VStack(spacing: 24) {
      TimelineView(.animation(minimumInterval: nil, paused: !isActive || reduceMotion)) { timeline in
        let t = reduceMotion ? 0.0 : timeline.date.timeIntervalSinceReferenceDate
        RolloutFieldPreviewCanvas(elapsed: t)
      }
      .frame(height: 224)
      .frame(maxWidth: .infinity)
      .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: 10, style: .continuous)
          .strokeBorder(DesignTokens.Colors.hairlineStrong, lineWidth: 1)
      }
      .overlay(alignment: .topLeading) {
        HStack(spacing: 6) {
          Circle()
            .fill(DesignTokens.Colors.verifiedTeal)
            .frame(width: 6, height: 6)
          Text("Illustrative Rollout Field · G = 8")
            .font(DesignTokens.Typography.monoLabel)
            .foregroundStyle(DesignTokens.Colors.textTertiary)
        }
        .padding(.horizontal, 12)
        .padding(.top, 10)
      }
      .overlay(alignment: .topTrailing) {
        HStack(spacing: 12) {
          legendItem(color: DesignTokens.Colors.negativeCrimson, label: "−A")
          legendItem(color: DesignTokens.Colors.positiveAmber, label: "+A")
          legendItem(color: DesignTokens.Colors.verifiedTeal, label: "Pass")
        }
        .padding(.horizontal, 12)
        .padding(.top, 10)
      }
      .opacity(appeared ? 1 : 0)
      .offset(y: appeared || reduceMotion ? 0 : 12)

      VStack(spacing: 10) {
        Text("On-Device RLVR Microscope")
          .font(.system(size: 24, weight: .semibold))
          .foregroundStyle(DesignTokens.Colors.textPrimary)
          .opacity(appeared ? 1 : 0)
          .offset(y: appeared || reduceMotion ? 0 : 10)

        Text("Post-train 1.5B–4B language models using GRPO, Dr. GRPO, and DAPO directly in Apple Silicon Unified Memory—with live token entropy and KL drift inspection.")
          .font(.system(size: 13))
          .foregroundStyle(DesignTokens.Colors.textSecondary)
          .multilineTextAlignment(.center)
          .frame(maxWidth: 560)
          .opacity(appeared ? 1 : 0)
          .offset(y: appeared || reduceMotion ? 0 : 14)

        HStack(spacing: 10) {
          ForEach(Array(capabilities.enumerated()), id: \.offset) { idx, item in
            HStack(spacing: 6) {
              Image(systemName: item.symbol)
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(item.accent)
                .accessibilityHidden(true)
              Text(item.title)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(DesignTokens.Colors.textPrimary)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(DesignTokens.Colors.controlWell, in: Capsule(style: .continuous))
            .overlay {
              Capsule(style: .continuous)
                .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
            }
            .opacity(appeared ? 1 : 0)
            .offset(y: appeared || reduceMotion ? 0 : CGFloat(14 + idx * 4))
          }
        }
        .padding(.top, 4)
      }
    }
    .padding(.horizontal, 36)
    .padding(.vertical, 28)
    .onAppear {
      if reduceMotion {
        appeared = true
      } else {
        withAnimation(DesignTokens.Motion.crispSpring) {
          appeared = true
        }
      }
    }
  }

  private func legendItem(color: Color, label: String) -> some View {
    HStack(spacing: 4) {
      Circle()
        .fill(color)
        .frame(width: 6, height: 6)
      Text(label)
        .font(DesignTokens.Typography.monoLabel)
        .foregroundStyle(DesignTokens.Colors.textTertiary)
    }
  }
}

private struct RolloutFieldPreviewCanvas: View {
  let elapsed: TimeInterval

  private struct LaneSpec {
    let a0: CGFloat
    let a1: CGFloat
    let a2: CGFloat
    let pass0: Bool
    let pass1: Bool
    let pass2: Bool
    let neutral: Bool
    let phase: Double
  }

  private static let laneCount = 8
  private static let segmentsPerLane = 18
  private static let amberBase = DesignTokens.Palette.positiveAmber.color
  private static let crimsonBase = DesignTokens.Palette.negativeCrimson.color
  private static let tealBase = DesignTokens.Palette.verifiedTeal.color
  private static let slateBase = DesignTokens.Palette.neutralSlate.color
  private static let hairlineBase = DesignTokens.Palette.hairline.color
  private static let wellBase = DesignTokens.Palette.controlWell.color

  private static let specs: [LaneSpec] = [
    LaneSpec(a0: 0.78, a1: 0.62, a2: 0.86, pass0: true, pass1: true, pass2: true, neutral: false, phase: 0.1),
    LaneSpec(a0: -0.52, a1: 0.44, a2: -0.30, pass0: false, pass1: true, pass2: false, neutral: false, phase: 0.9),
    LaneSpec(a0: 0.42, a1: -0.68, a2: 0.56, pass0: true, pass1: false, pass2: true, neutral: false, phase: 1.7),
    LaneSpec(a0: -0.84, a1: -0.38, a2: -0.62, pass0: false, pass1: false, pass2: false, neutral: false, phase: 2.3),
    LaneSpec(a0: 0.12, a1: 0.08, a2: 0.06, pass0: false, pass1: false, pass2: false, neutral: true, phase: 3.1),
    LaneSpec(a0: 0.66, a1: 0.82, a2: 0.34, pass0: true, pass1: true, pass2: true, neutral: false, phase: 3.8),
    LaneSpec(a0: -0.36, a1: 0.28, a2: 0.72, pass0: false, pass1: true, pass2: true, neutral: false, phase: 4.5),
    LaneSpec(a0: 0.54, a1: -0.46, a2: -0.74, pass0: true, pass1: false, pass2: false, neutral: false, phase: 5.2),
  ]

  var body: some View {
    Canvas(opaque: false, colorMode: .linear, rendersAsynchronously: true) { context, size in
      let padX: CGFloat = 24
      let topPad: CGFloat = 34
      let bottomPad: CGFloat = 18
      let innerW = max(1, size.width - padX * 2)
      let innerH = max(1, size.height - topPad - bottomPad)
      let centerX = padX + innerW * 0.5
      let maxHalfW = innerW * 0.42
      let gap: CGFloat = 6
      let laneH = max(10, (innerH - gap * CGFloat(Self.laneCount - 1)) / CGFloat(Self.laneCount))

      // Subtle vertical reference ticks.
      for tick in [-1.0, -0.5, 0.5, 1.0] {
        let x = centerX + CGFloat(tick) * maxHalfW
        var path = Path()
        path.move(to: CGPoint(x: x, y: topPad - 2))
        path.addLine(to: CGPoint(x: x, y: size.height - bottomPad + 2))
        context.stroke(path, with: .color(Self.hairlineBase.opacity(0.45)), lineWidth: 1)
      }

      // Zero-advantage center axis.
      var axisPath = Path()
      axisPath.move(to: CGPoint(x: centerX, y: topPad - 6))
      axisPath.addLine(to: CGPoint(x: centerX, y: size.height - bottomPad + 6))
      context.stroke(axisPath, with: .color(DesignTokens.Palette.hairlineStrong.color), lineWidth: 1)

      let cycle = elapsed * 0.34
      let stepIdx = Int(floor(cycle)) % 3
      let localPhase = cycle - floor(cycle)
      let blend = 0.5 - 0.5 * cos(min(1.0, localPhase / 0.55) * .pi)

      for i in 0..<Self.laneCount {
        let spec = Self.specs[i]
        let y = topPad + CGFloat(i) * (laneH + gap)

        let fromA: CGFloat
        let toA: CGFloat
        let passFlag: Bool
        switch stepIdx {
        case 0:
          fromA = spec.a0; toA = spec.a1; passFlag = blend > 0.5 ? spec.pass1 : spec.pass0
        case 1:
          fromA = spec.a1; toA = spec.a2; passFlag = blend > 0.5 ? spec.pass2 : spec.pass1
        default:
          fromA = spec.a2; toA = spec.a0; passFlag = blend > 0.5 ? spec.pass0 : spec.pass2
        }

        let adv = fromA + (toA - fromA) * CGFloat(blend) + CGFloat(sin(elapsed * 1.4 + spec.phase) * 0.025)

        // Track well.
        let trackRect = CGRect(x: padX, y: y, width: innerW, height: laneH)
        context.fill(Path(roundedRect: trackRect, cornerRadius: 3), with: .color(Self.wellBase.opacity(0.48)))

        let barW = max(6, min(maxHalfW, abs(adv) * maxHalfW))
        let isPositive = adv >= 0
        let barX = spec.neutral ? centerX - 18 : (isPositive ? centerX + 2 : centerX - 2 - barW)
        let drawW = spec.neutral ? 36 : barW
        let barRect = CGRect(x: barX, y: y + 2, width: drawW, height: max(4, laneH - 4))
        let fillColor = spec.neutral ? Self.slateBase : (isPositive ? Self.amberBase : Self.crimsonBase)

        context.fill(Path(roundedRect: barRect, cornerRadius: 2.5), with: .color(fillColor.opacity(spec.neutral ? 0.55 : 0.78)))

        // Per-token entropy modulation ticks inside bar.
        let segW = drawW / CGFloat(Self.segmentsPerLane)
        if segW >= 2.2 {
          for s in 0..<Self.segmentsPerLane {
            let wave = 0.5 + 0.5 * sin(elapsed * 2.1 + spec.phase + Double(s) * 0.62)
            let alpha = 0.06 + wave * 0.24
            let sx = barX + CGFloat(s) * segW + 0.5
            let sRect = CGRect(x: sx, y: y + 3, width: max(1, segW - 1.2), height: max(2, laneH - 6))
            context.fill(Path(sRect), with: .color(.white.opacity(alpha)))
          }
        }

        // Verified pass marker dot on right rail.
        let dotRect = CGRect(x: size.width - padX - 8, y: y + (laneH - 5) * 0.5, width: 5, height: 5)
        context.fill(
          Path(ellipseIn: dotRect),
          with: .color(passFlag ? Self.tealBase : Self.slateBase.opacity(0.32))
        )
      }
    }
  }
}

// MARK: - Page 2: Interactive Algorithm Comparison

private struct OnboardingAlgorithmsPage: View {
  @Binding var selectedAlgorithm: AlgorithmVariant
  @Namespace private var algoNamespace
  @Environment(\.accessibilityReduceMotion) private var reduceMotion

  private struct AlgorithmSpec {
    let formula: String
    let lengthRule: String
    let clipRule: String
    let badgeText: String
    let shortCorrectWeight: Double
    let longWrongWeight: Double
    let zeroVarWaste: Double
    let takeaway: String
  }

  private var spec: AlgorithmSpec {
    switch selectedAlgorithm {
    case .grpo:
      AlgorithmSpec(
        formula: "A_i = (r_i - mean(r)) / (std(r) + eps)",
        lengthRule: "1 / |o_i| per-response norm",
        clipRule: "Symmetric clip [0.20, 0.20]",
        badgeText: "Baseline",
        shortCorrectWeight: 0.92,
        longWrongWeight: 0.86,
        zeroVarWaste: 0.68,
        takeaway: "Use as your control baseline to expose prompt-difficulty weighting and wrong-answer rambling."
      )
    case .drGRPO:
      AlgorithmSpec(
        formula: "A_i = r_i - mean(r)",
        lengthRule: "1 / L_max fixed length norm",
        clipRule: "Symmetric clip [0.20, 0.20]",
        badgeText: "Recommended Default",
        shortCorrectWeight: 0.80,
        longWrongWeight: 0.34,
        zeroVarWaste: 0.58,
        takeaway: "Best default for 1.5B–4B runs: eliminates difficulty skew and stops wrong completions from growing."
      )
    case .dapo:
      AlgorithmSpec(
        formula: "A_i = r_i - mean(r)  ·  global token mean",
        lengthRule: "Token-level loss averaging",
        clipRule: "Clip-Higher [0.20, 0.28] + Dynamic Sampling",
        badgeText: "Exploration + Throughput",
        shortCorrectWeight: 0.84,
        longWrongWeight: 0.30,
        zeroVarWaste: 0.04,
        takeaway: "Skips zero-variance (0/G, G/G) groups and relaxes the upper clip to preserve policy entropy."
      )
    }
  }

  var body: some View {
    VStack(spacing: 18) {
      VStack(spacing: 6) {
        Text("Three Post-Training Algorithms, One Instrument")
          .font(.system(size: 22, weight: .semibold))
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Text("Switch variants live in the Recipe Inspector and compare gradient scaling behavior directly.")
          .font(.system(size: 13))
          .foregroundStyle(DesignTokens.Colors.textSecondary)
      }

      HStack(spacing: 4) {
        ForEach(AlgorithmVariant.allCases) { variant in
          let isSelected = selectedAlgorithm == variant
          Button {
            withAnimation(reduceMotion ? .easeInOut(duration: 0.15) : DesignTokens.Motion.crispSpring) {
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
                    .overlay {
                      RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .strokeBorder(DesignTokens.Colors.positiveAmber.opacity(0.65), lineWidth: 1)
                    }
                    .matchedGeometryEffect(id: "algo-switch-pill", in: algoNamespace)
                }
              }
              .contentShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
          }
          .buttonStyle(.plain)
          .accessibilityAddTraits(isSelected ? .isSelected : [])
        }
      }
      .padding(4)
      .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: 8, style: .continuous)
          .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
      }

      VStack(alignment: .leading, spacing: 14) {
        HStack {
          Text(spec.formula)
            .font(DesignTokens.Typography.monoReadout)
            .foregroundStyle(DesignTokens.Colors.textPrimary)
            .contentTransition(.numericText())
          Spacer()
          Text(spec.badgeText)
            .font(DesignTokens.Typography.monoLabel)
            .foregroundStyle(selectedAlgorithm == .drGRPO ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.positiveAmber)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(DesignTokens.Colors.controlWell, in: Capsule(style: .continuous))
            .overlay {
              Capsule(style: .continuous)
                .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
            }
        }

        HStack(spacing: 8) {
          ruleChip(symbol: "ruler", text: spec.lengthRule)
          ruleChip(symbol: "slider.horizontal.3", text: spec.clipRule)
        }

        Divider()
          .overlay(DesignTokens.Colors.hairline)

        VStack(alignment: .leading, spacing: 10) {
          Text("Relative Gradient Weight & Compute Profile (Illustrative)")
            .font(.system(size: 11, weight: .semibold))
            .foregroundStyle(DesignTokens.Colors.textTertiary)

          gradientBarRow(
            label: "Short Correct",
            value: spec.shortCorrectWeight,
            tint: DesignTokens.Colors.verifiedTeal,
            readout: String(format: "%.0f%%", spec.shortCorrectWeight * 100)
          )
          gradientBarRow(
            label: "Long Wrong",
            value: spec.longWrongWeight,
            tint: spec.longWrongWeight > 0.6 ? DesignTokens.Colors.negativeCrimson : DesignTokens.Colors.positiveAmber,
            readout: String(format: "%.0f%%", spec.longWrongWeight * 100)
          )
          gradientBarRow(
            label: "Zero-Var Group",
            value: spec.zeroVarWaste,
            tint: spec.zeroVarWaste < 0.2 ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.neutralSlate,
            readout: spec.zeroVarWaste < 0.2 ? "Skipped" : String(format: "%.0f%%", spec.zeroVarWaste * 100)
          )
        }
      }
      .padding(18)
      .frame(maxWidth: .infinity, alignment: .leading)
      .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: 10, style: .continuous)
          .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
      }

      HStack(spacing: 8) {
        Image(systemName: "arrow.right.circle")
          .font(.system(size: 12))
          .foregroundStyle(DesignTokens.Colors.positiveAmber)
          .accessibilityHidden(true)
        Text(spec.takeaway)
          .font(.system(size: 12))
          .foregroundStyle(DesignTokens.Colors.textSecondary)
      }
      .frame(maxWidth: .infinity, alignment: .leading)
    }
    .padding(.horizontal, 40)
    .padding(.vertical, 24)
  }

  private func ruleChip(symbol: String, text: String) -> some View {
    HStack(spacing: 5) {
      Image(systemName: symbol)
        .font(.system(size: 10, weight: .semibold))
        .foregroundStyle(DesignTokens.Colors.textSecondary)
        .accessibilityHidden(true)
      Text(text)
        .font(DesignTokens.Typography.monoLabel)
        .foregroundStyle(DesignTokens.Colors.textSecondary)
        .contentTransition(.numericText())
    }
    .padding(.horizontal, 9)
    .padding(.vertical, 4)
    .background(DesignTokens.Colors.panelGraphite, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
    .overlay {
      RoundedRectangle(cornerRadius: 6, style: .continuous)
        .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
    }
  }

  private func gradientBarRow(label: String, value: Double, tint: Color, readout: String) -> some View {
    HStack(spacing: 12) {
      Text(label)
        .font(.system(size: 12, weight: .medium))
        .foregroundStyle(DesignTokens.Colors.textPrimary)
        .frame(width: 112, alignment: .leading)

      GeometryReader { proxy in
        ZStack(alignment: .leading) {
          RoundedRectangle(cornerRadius: 4, style: .continuous)
            .fill(DesignTokens.Colors.controlWell)
          RoundedRectangle(cornerRadius: 4, style: .continuous)
            .fill(tint)
            .frame(width: max(4, proxy.size.width * value))
        }
      }
      .frame(height: 10)

      Text(readout)
        .font(DesignTokens.Typography.monoLabel)
        .monoNumeric()
        .foregroundStyle(DesignTokens.Colors.textSecondary)
        .frame(width: 54, alignment: .trailing)
        .contentTransition(.numericText())
    }
  }
}

// MARK: - Page 3: Live Apple Silicon & MLX Verification

private struct OnboardingHardwarePage: View {
  let probeReport: PythonEnvironmentReport?
  let metalSummary: MetalDeviceSummary
  let isProbing: Bool
  let onRunProbe: () -> Void
  let onChoosePython: () -> Void

  @Environment(\.accessibilityReduceMotion) private var reduceMotion
  @State private var revealed = false

  private var readinessBadge: (title: String, symbol: String, color: Color) {
    guard let report = probeReport else {
      return (isProbing ? "Probing…" : "Pending Probe", "clock", DesignTokens.Colors.textSecondary)
    }
    if report.isReadyForTraining {
      return ("Environment Ready", "checkmark.circle.fill", DesignTokens.Colors.verifiedTeal)
    }
    if !report.pythonExists || !report.hasRequiredPackages || !report.hardware.isAppleSilicon {
      return ("Setup Required", "exclamationmark.triangle.fill", DesignTokens.Colors.crimsonText)
    }
    return ("Action Needed", "exclamationmark.circle.fill", DesignTokens.Colors.positiveAmber)
  }

  private var chipValueText: String {
    guard let report = probeReport else { return isProbing ? "Detecting…" : "Not probed" }
    let memGiB = String(format: "%.1f GiB Unified", report.hardware.physicalMemoryGiB)
    return "\(report.hardware.chipName) · \(memGiB)"
  }

  private var metalValueText: String {
    guard metalSummary.isAvailable else { return "Metal device unavailable" }
    let wsGiB = MemorySnapshot.formatGiB(metalSummary.recommendedMaxWorkingSetBytes, decimals: 2)
    return "\(metalSummary.deviceName) · \(wsGiB) Working Set"
  }

  private var pythonValueText: String {
    guard let report = probeReport else { return isProbing ? "Inspecting environment…" : "Not probed" }
    guard report.pythonExists else { return "Executable missing" }
    let ver = report.pythonVersion.map { "v\($0)" } ?? "Unknown version"
    let installed = report.packages.filter { $0.isRequired && $0.isSatisfied }.map(\.name)
    let missing = report.packages.filter { $0.isRequired && !$0.isSatisfied }.map(\.name)
    if missing.isEmpty {
      return "\(ver) · \(installed.joined(separator: ", "))"
    }
    return "\(ver) · Missing: \(missing.joined(separator: ", "))"
  }

  private var modelsValueText: String {
    guard let report = probeReport else { return isProbing ? "Scanning cache…" : "Not probed" }
    let count = report.cachedModels.count
    guard count > 0 else { return "0 cached models found" }
    let featured = report.cachedModels.first(where: \.isStarterDefault)?.modelID ?? report.cachedModels[0].modelID
    return "\(count) cached · \(featured)"
  }

  var body: some View {
    VStack(spacing: 18) {
      HStack(alignment: .center) {
        VStack(alignment: .leading, spacing: 4) {
          Text("Live Apple Silicon & MLX Verification")
            .font(.system(size: 22, weight: .semibold))
            .foregroundStyle(DesignTokens.Colors.textPrimary)
          Text("Every metric below is probed directly from this Mac and your local Python environment.")
            .font(.system(size: 13))
            .foregroundStyle(DesignTokens.Colors.textSecondary)
        }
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
                .font(.system(size: 11, weight: .semibold))
            }
            Text("Re-Probe")
              .font(.system(size: 12, weight: .medium))
          }
        }
        .buttonStyle(.bordered)
        .disabled(isProbing)
      }

      HStack(spacing: 8) {
        Image(systemName: readinessBadge.symbol)
          .font(.system(size: 13, weight: .semibold))
          .foregroundStyle(readinessBadge.color)
          .accessibilityHidden(true)
        Text(readinessBadge.title)
          .font(.system(size: 12, weight: .semibold))
          .foregroundStyle(readinessBadge.color)
        Spacer()
        if let report = probeReport, let uv = report.uvPath {
          Text(uv)
            .font(DesignTokens.Typography.monoLabel)
            .foregroundStyle(DesignTokens.Colors.textTertiary)
            .lineLimit(1)
            .truncationMode(.middle)
        }
      }
      .padding(.horizontal, 14)
      .padding(.vertical, 9)
      .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: 8, style: .continuous)
          .strokeBorder(readinessBadge.color.opacity(0.35), lineWidth: 1)
      }

      VStack(spacing: 0) {
        probeRow(
          index: 0,
          symbol: "cpu",
          title: "Chip & Unified Memory",
          detail: chipValueText,
          status: probeReport.map { $0.hardware.isAppleSilicon ? .ok : .error } ?? .pending
        )
        rowDivider
        probeRow(
          index: 1,
          symbol: "memorychip",
          title: "Metal Device & Working Set",
          detail: metalValueText,
          status: metalSummary.isAvailable ? .ok : .error
        )
        rowDivider
        probeRow(
          index: 2,
          symbol: "terminal",
          title: "Python & MLX Packages",
          detail: pythonValueText,
          status: {
            guard let r = probeReport else { return .pending }
            return (r.pythonExists && r.hasRequiredPackages) ? .ok : .error
          }(),
          trailingAction: {
            if let r = probeReport, !r.pythonExists || !r.hasRequiredPackages {
              return AnyView(
                Button("Choose Python…", action: onChoosePython)
                  .buttonStyle(.bordered)
                  .controlSize(.small)
              )
            }
            return nil
          }()
        )
        rowDivider
        probeRow(
          index: 3,
          symbol: "internaldrive",
          title: "Cached Local Models",
          detail: modelsValueText,
          status: {
            guard let r = probeReport else { return .pending }
            return r.cachedModels.isEmpty ? .warning : .ok
          }()
        )
      }
      .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: 10, style: .continuous)
          .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
      }

      Spacer(minLength: 0)
    }
    .padding(.horizontal, 40)
    .padding(.vertical, 24)
    .task {
      if probeReport == nil && !isProbing {
        onRunProbe()
      }
      if reduceMotion {
        revealed = true
      } else {
        withAnimation(DesignTokens.Motion.crispSpring) {
          revealed = true
        }
      }
    }
  }

  private var rowDivider: some View {
    Divider()
      .overlay(DesignTokens.Colors.hairline)
      .padding(.horizontal, 14)
  }

  private enum RowStatus {
    case pending
    case ok
    case warning
    case error

    var color: Color {
      switch self {
      case .pending: DesignTokens.Colors.textTertiary
      case .ok: DesignTokens.Colors.verifiedTeal
      case .warning: DesignTokens.Colors.positiveAmber
      case .error: DesignTokens.Colors.crimsonText
      }
    }

    var symbol: String {
      switch self {
      case .pending: "circle.dotted"
      case .ok: "checkmark.circle.fill"
      case .warning: "exclamationmark.triangle.fill"
      case .error: "xmark.circle.fill"
      }
    }
  }

  private func probeRow(
    index: Int,
    symbol: String,
    title: String,
    detail: String,
    status: RowStatus,
    trailingAction: AnyView? = nil
  ) -> some View {
    HStack(spacing: 12) {
      Image(systemName: symbol)
        .font(.system(size: 13, weight: .semibold))
        .foregroundStyle(DesignTokens.Colors.textSecondary)
        .frame(width: 24, height: 24)
        .background(DesignTokens.Colors.panelGraphite, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
        .accessibilityHidden(true)

      VStack(alignment: .leading, spacing: 2) {
        Text(title)
          .font(.system(size: 12, weight: .semibold))
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Text(detail)
          .font(DesignTokens.Typography.monoLabel)
          .monoNumeric()
          .foregroundStyle(DesignTokens.Colors.textSecondary)
          .lineLimit(1)
          .truncationMode(.middle)
      }

      Spacer(minLength: 8)

      if let trailingAction {
        trailingAction
      }

      Image(systemName: status.symbol)
        .font(.system(size: 14, weight: .semibold))
        .foregroundStyle(status.color)
        .accessibilityLabel(
          status == .ok ? "Verified" : (status == .warning ? "Warning" : (status == .error ? "Error" : "Pending"))
        )
    }
    .padding(.horizontal, 14)
    .padding(.vertical, 13)
    .opacity(revealed ? 1 : 0)
    .offset(y: revealed || reduceMotion ? 0 : CGFloat(8 + index * 3))
  }
}

// MARK: - Page 4: Starter Recipe Picker

private struct OnboardingStarterPresetPage: View {
  let cachedModels: [CachedModelInfo]
  @Binding var selectedPresetID: String
  let currentRecipe: RLVRRecipe

  @Namespace private var presetNamespace
  @Environment(\.accessibilityReduceMotion) private var reduceMotion

  var body: some View {
    VStack(spacing: 18) {
      VStack(spacing: 4) {
        Text("Choose a Starter Recipe & Launch")
          .font(.system(size: 22, weight: .semibold))
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Text("Selecting a preset updates your active recipe when you click Start Experimenting.")
          .font(.system(size: 13))
          .foregroundStyle(DesignTokens.Colors.textSecondary)
      }

      VStack(spacing: 10) {
        ForEach(OnboardingStarterPreset.all) { preset in
          let isSelected = selectedPresetID == preset.id
          let resolvedModel = preset.resolvedModelID(cachedModels: cachedModels)
          let isFallback = resolvedModel != preset.preferredModelID

          Button {
            withAnimation(reduceMotion ? .easeInOut(duration: 0.15) : DesignTokens.Motion.crispSpring) {
              selectedPresetID = preset.id
            }
          } label: {
            HStack(alignment: .top, spacing: 14) {
              Image(systemName: preset.systemImage)
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(isSelected ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.textSecondary)
                .frame(width: 30, height: 30)
                .background(DesignTokens.Colors.panelGraphite, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
                .overlay {
                  RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
                }
                .accessibilityHidden(true)

              VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 8) {
                  Text(preset.title)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(DesignTokens.Colors.textPrimary)
                  Spacer()
                  Text(preset.algorithm.displayName)
                    .font(DesignTokens.Typography.monoLabel)
                    .foregroundStyle(preset.algorithm == .dapo ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.positiveAmber)
                }

                Text(preset.tagline)
                  .font(.system(size: 12))
                  .foregroundStyle(DesignTokens.Colors.textSecondary)

                HStack(spacing: 6) {
                  specTag(isFallback ? "\(resolvedModel) (fallback)" : resolvedModel)
                  specTag("G = \(preset.groupSize)")
                  specTag("L = \(preset.maxCompletionTokens)")
                  specTag("\(preset.totalSteps) steps")
                  specTag(preset.primaryDomain.displayName)
                }
                .padding(.top, 2)
              }
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
              isSelected ? DesignTokens.Colors.controlWell : DesignTokens.Colors.instrumentSurface,
              in: RoundedRectangle(cornerRadius: 10, style: .continuous)
            )
            .overlay {
              if isSelected {
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                  .strokeBorder(DesignTokens.Colors.positiveAmber, lineWidth: 1.5)
                  .matchedGeometryEffect(id: "preset-selection", in: presetNamespace)
              } else {
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                  .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
              }
            }
            .contentShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
          }
          .buttonStyle(.plain)
          .accessibilityAddTraits(isSelected ? .isSelected : [])
        }
      }

      HStack(spacing: 6) {
        Text("Current recipe:")
          .font(.system(size: 11))
          .foregroundStyle(DesignTokens.Colors.textTertiary)
        Text("\(currentRecipe.modelID) · \(currentRecipe.algorithm.shortLabel) · G=\(currentRecipe.groupSize) · L=\(currentRecipe.maxCompletionTokens) · \(currentRecipe.totalSteps) steps")
          .font(DesignTokens.Typography.monoLabel)
          .monoNumeric()
          .foregroundStyle(DesignTokens.Colors.textSecondary)
          .lineLimit(1)
          .truncationMode(.middle)
      }
      .frame(maxWidth: .infinity, alignment: .leading)

      Spacer(minLength: 0)
    }
    .padding(.horizontal, 40)
    .padding(.vertical, 24)
  }

  private func specTag(_ text: String) -> some View {
    Text(text)
      .font(DesignTokens.Typography.monoLabel)
      .monoNumeric()
      .foregroundStyle(DesignTokens.Colors.textSecondary)
      .lineLimit(1)
      .padding(.horizontal, 7)
      .padding(.vertical, 3)
      .background(DesignTokens.Colors.panelGraphite, in: RoundedRectangle(cornerRadius: 5, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: 5, style: .continuous)
          .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
      }
  }
}
