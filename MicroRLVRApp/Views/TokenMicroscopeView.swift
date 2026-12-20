import MicroRLVRCore
import MicroRLVRMetal
import Observation
import SwiftUI

@MainActor
@Observable
final class TokenInspectionState {
  var hoveredIndex: Int?
  var selectedIndex: Int? = 0
  private(set) var cachedRolloutID: String?
  private(set) var cachedHeatData: [TokenHeatData] = []

  func ensureCached(for sample: RolloutSnapshot) {
    if cachedRolloutID == sample.id {
      return
    }
    cachedRolloutID = sample.id
    hoveredIndex = nil
    selectedIndex = 0
    cachedHeatData = Self.buildHeatData(for: sample)
  }

  private static func buildHeatData(for sample: RolloutSnapshot) -> [TokenHeatData] {
    guard let ids = sample.tokenIDs, !ids.isEmpty else { return [] }
    let logps = sample.tokenLogprobs ?? []
    let ents = sample.tokenEntropies ?? []
    let advs = sample.tokenAdvantages ?? []
    let transitionSet = detectTransitionIndices(completion: sample.completion, totalCount: ids.count)

    return (0..<ids.count).map { idx in
      TokenHeatData(
        advantage: idx < advs.count ? advs[idx] : Float(sample.advantage),
        entropy: idx < ents.count ? ents[idx] : 0.8,
        logprob: idx < logps.count ? logps[idx] : -0.5,
        isTransition: transitionSet.contains(idx) ? 1.0 : 0.0
      )
    }
  }

  private static func detectTransitionIndices(completion: String, totalCount: Int) -> Set<Int> {
    guard totalCount > 0, !completion.isEmpty else { return [] }
    var indices = Set<Int>()
    let markers = ["<think>", "</think>", "```", "\\boxed{", "<answer>"]
    let totalChars = max(1, completion.count)
    for marker in markers {
      var searchStart = completion.startIndex
      while let range = completion.range(of: marker, range: searchStart..<completion.endIndex) {
        let charOffset = completion.distance(from: completion.startIndex, to: range.lowerBound)
        let approxIdx = min(totalCount - 1, max(0, Int(Double(charOffset) / Double(totalChars) * Double(totalCount))))
        indices.insert(approxIdx)
        searchStart = range.upperBound
      }
    }
    return indices
  }
}

struct TokenMicroscopeView: View {
  let store: RLVRSessionStore
  let namespace: Namespace.ID
  let onStartTraining: () -> Void

  @State private var inspectionState = TokenInspectionState()

  private var rollout: RolloutSnapshot? {
    store.selectedRollout()
  }

  private var stepRollouts: [RolloutSnapshot] {
    if let r = rollout {
      return store.rollouts(forStep: r.step)
    }
    return store.rollouts(forStep: store.displayedStep)
  }

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: DesignTokens.Spacing.lg) {
        if let sample = rollout {
          if !stepRollouts.isEmpty {
            RolloutSelectorStrip(
              rollouts: stepRollouts,
              selectedID: sample.id,
              onSelect: { id in
                store.selectedRolloutID = id
              }
            )
          }

          RolloutHeaderCard(sample: sample, namespace: namespace)

          if let prompt = sample.prompt, !prompt.isEmpty {
            TextSectionCard(title: "Prompt", text: prompt, useMono: false)
          }

          CompletionSegmentsCard(completion: sample.completion)

          if let trace = sample.verifierTrace, !trace.isEmpty {
            TextSectionCard(title: "Verifier Stderr Trace", text: trace, useMono: true, isError: !sample.verifierPassed)
          }

          TokenHeatmapSection(
            sample: sample,
            state: inspectionState
          )
        } else {
          EmptyMicroscopeState(
            title: "No Rollout Selected",
            symbol: "text.alignleft",
            description: store.runState.isActive
              ? (store.statusMessage ?? "Waiting for first rollout group…")
              : "Run training or click any rollout bar in the Live Rollout Field to inspect per-token log-probabilities, entropy, and advantages.",
            isLoading: store.runState.isActive,
            onStartTraining: onStartTraining
          )
        }
      }
      .padding(DesignTokens.Spacing.xl)
      .frame(maxWidth: .infinity, alignment: .leading)
    }
    .background(DesignTokens.Colors.canvasVoid)
  }
}

private struct RolloutSelectorStrip: View {
  let rollouts: [RolloutSnapshot]
  let selectedID: String
  let onSelect: (String) -> Void

  var body: some View {
    ScrollView(.horizontal, showsIndicators: false) {
      HStack(spacing: 6) {
        ForEach(Array(rollouts.enumerated()), id: \.element.id) { idx, item in
          let isSelected = item.id == selectedID
          Button {
            onSelect(item.id)
          } label: {
            HStack(spacing: 5) {
              Image(systemName: item.verifierPassed ? "checkmark.circle.fill" : "xmark.circle.fill")
                .font(.caption2)
                .foregroundStyle(item.verifierPassed ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.negativeCrimson)
                .accessibilityHidden(true)
              Text("Rollout \(idx + 1)")
                .font(.caption.weight(.medium))
                .foregroundStyle(DesignTokens.Colors.textPrimary)
              Text(String(format: "%+.2f", item.advantage))
                .font(DesignTokens.Typography.monoLabel)
                .monoNumeric()
                .foregroundStyle(item.advantage >= 0 ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.crimsonText)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(isSelected ? DesignTokens.Colors.controlWell : DesignTokens.Colors.instrumentSurface, in: Capsule())
            .overlay {
              Capsule()
                .strokeBorder(isSelected ? DesignTokens.Colors.positiveAmber.opacity(0.6) : DesignTokens.Colors.hairline, lineWidth: 1)
            }
          }
          .buttonStyle(.plain)
        }
      }
    }
  }
}

private struct RolloutHeaderCard: View {
  let sample: RolloutSnapshot
  let namespace: Namespace.ID

  var body: some View {
    HStack(spacing: DesignTokens.Spacing.lg) {
      VStack(alignment: .leading, spacing: 3) {
        HStack(spacing: 8) {
          Image(systemName: sample.verifierPassed ? "checkmark.shield.fill" : "xmark.octagon.fill")
            .foregroundStyle(sample.verifierPassed ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.negativeCrimson)
            .accessibilityHidden(true)
          Text(sample.verifierPassed ? "Verified Pass" : (sample.failureReason ?? "Failed"))
            .font(.headline)
            .foregroundStyle(sample.verifierPassed ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.crimsonText)
          Text("· \(sample.domain.displayName)")
            .font(.subheadline)
            .foregroundStyle(DesignTokens.Colors.textSecondary)
        }
        Text("\(sample.id) · Step \(sample.step) · \(sample.promptID)")
          .font(DesignTokens.Typography.monoLabel)
          .monoNumeric()
          .foregroundStyle(DesignTokens.Colors.textTertiary)
      }

      Spacer()

      metric("Reward", String(format: "%.2f", sample.reward), sample.verifierPassed ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.textPrimary)
      metric("Format", String(format: "%.2f", sample.formatReward), DesignTokens.Colors.textSecondary)
      metric("Advantage", String(format: "%+.3f", sample.advantage), sample.advantage >= 0 ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.crimsonText)
      metric("Tokens", "\(sample.tokenCount)", DesignTokens.Colors.textPrimary)
      metric("Verifier", String(format: "%.1f ms", sample.verifierLatencyMs), DesignTokens.Colors.textSecondary)
    }
    .padding(DesignTokens.Spacing.lg)
    .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    .overlay {
      RoundedRectangle(cornerRadius: 12, style: .continuous)
        .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
    }
    .matchedGeometryEffect(id: sample.id, in: namespace)
  }

  private func metric(_ label: String, _ value: String, _ color: Color) -> some View {
    VStack(alignment: .trailing, spacing: 2) {
      Text(label)
        .font(.caption2)
        .foregroundStyle(DesignTokens.Colors.textTertiary)
      Text(value)
        .font(DesignTokens.Typography.monoReadout)
        .monoNumeric()
        .foregroundStyle(color)
    }
  }
}

private struct TextSectionCard: View {
  let title: String
  let text: String
  let useMono: Bool
  var isError: Bool = false

  var body: some View {
    VStack(alignment: .leading, spacing: 6) {
      Text(title)
        .font(.headline)
        .foregroundStyle(isError ? DesignTokens.Colors.crimsonText : DesignTokens.Colors.textPrimary)
      Text(text)
        .font(useMono ? DesignTokens.Typography.monoBody : .body)
        .foregroundStyle(isError ? DesignTokens.Colors.crimsonText : DesignTokens.Colors.textPrimary)
        .textSelection(.enabled)
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(DesignTokens.Spacing.md)
        .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay {
          RoundedRectangle(cornerRadius: 12, style: .continuous)
            .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
        }
    }
  }
}

private struct CompletionSegment: Identifiable {
  enum Kind {
    case reasoning
    case code
    case boxed
    case text
  }
  let id: Int
  let kind: Kind
  let content: String
}

private struct CompletionSegmentsCard: View {
  let completion: String

  private var segments: [CompletionSegment] {
    var result: [CompletionSegment] = []
    var remaining = completion
    var nextID = 0

    func appendText(_ s: String, kind: CompletionSegment.Kind) {
      let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
      if !trimmed.isEmpty {
        result.append(CompletionSegment(id: nextID, kind: kind, content: trimmed))
        nextID += 1
      }
    }

    while !remaining.isEmpty {
      if let start = remaining.range(of: "<think>"),
         let end = remaining.range(of: "</think>", range: start.upperBound..<remaining.endIndex) {
        appendText(String(remaining[..<start.lowerBound]), kind: .text)
        appendText(String(remaining[start.upperBound..<end.lowerBound]), kind: .reasoning)
        remaining = String(remaining[end.upperBound...])
      } else if let fenceStart = remaining.range(of: "```"),
                let fenceEnd = remaining.range(of: "```", range: fenceStart.upperBound..<remaining.endIndex) {
        appendText(String(remaining[..<fenceStart.lowerBound]), kind: .text)
        appendText(String(remaining[fenceStart.upperBound..<fenceEnd.lowerBound]), kind: .code)
        remaining = String(remaining[fenceEnd.upperBound...])
      } else if let boxStart = remaining.range(of: "\\boxed{") {
        appendText(String(remaining[..<boxStart.lowerBound]), kind: .text)
        var depth = 1
        var cursor = boxStart.upperBound
        while cursor < remaining.endIndex && depth > 0 {
          if remaining[cursor] == "{" { depth += 1 }
          else if remaining[cursor] == "}" { depth -= 1 }
          cursor = remaining.index(after: cursor)
        }
        appendText(String(remaining[boxStart.lowerBound..<cursor]), kind: .boxed)
        remaining = String(remaining[cursor...])
      } else {
        appendText(remaining, kind: .text)
        break
      }
    }
    return result.isEmpty ? [CompletionSegment(id: 0, kind: .text, content: completion)] : result
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 6) {
      Text("Completion Trace")
        .font(.headline)
        .foregroundStyle(DesignTokens.Colors.textPrimary)

      VStack(alignment: .leading, spacing: 8) {
        ForEach(segments) { seg in
          VStack(alignment: .leading, spacing: 4) {
            if seg.kind != .text {
              Text(label(for: seg.kind))
                .font(.caption.weight(.medium))
                .foregroundStyle(accent(for: seg.kind))
            }
            Text(seg.content)
              .font(seg.kind == .code || seg.kind == .boxed ? DesignTokens.Typography.monoBody : .body)
              .foregroundStyle(DesignTokens.Colors.textPrimary)
              .textSelection(.enabled)
              .frame(maxWidth: .infinity, alignment: .leading)
          }
          .padding(seg.kind == .text ? 4 : 10)
          .background(
            seg.kind == .text ? Color.clear : DesignTokens.Colors.controlWell.opacity(0.65),
            in: RoundedRectangle(cornerRadius: 8, style: .continuous)
          )
        }
      }
      .padding(DesignTokens.Spacing.md)
      .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: 12, style: .continuous)
          .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
      }
    }
  }

  private func label(for kind: CompletionSegment.Kind) -> String {
    switch kind {
    case .reasoning: "Reasoning (<think>)"
    case .code: "Code Block"
    case .boxed: "Extracted Final Answer"
    case .text: ""
    }
  }

  private func accent(for kind: CompletionSegment.Kind) -> Color {
    switch kind {
    case .reasoning: DesignTokens.Colors.positiveAmber
    case .code: DesignTokens.Colors.slateText
    case .boxed: DesignTokens.Colors.verifiedTeal
    case .text: DesignTokens.Colors.textPrimary
    }
  }
}

private struct TokenHeatmapSection: View {
  let sample: RolloutSnapshot
  let state: TokenInspectionState

  var body: some View {
    let _ = state.ensureCached(for: sample)
    let ids = sample.tokenIDs ?? []
    let heat = state.cachedHeatData

    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      HStack {
        Text("Token Gradient & Entropy Ribbon")
          .font(.headline)
          .foregroundStyle(DesignTokens.Colors.textPrimary)
        Spacer()
        LegendSwatch(color: DesignTokens.Colors.positiveAmber, label: "+A")
        LegendSwatch(color: DesignTokens.Colors.negativeCrimson, label: "−A")
        LegendSwatch(color: DesignTokens.Colors.verifiedTeal, label: "Reasoning Transition")
      }

      if !ids.isEmpty && heat.count == ids.count {
        TokenHeatStripHost(heat: heat, state: state)
        TokenDetailReadoutStrip(ids: ids, heat: heat, state: state)
        TokenChipStrip(ids: ids, heat: heat, state: state)
      } else {
        Text("This rollout does not include per-token log-probability telemetry.")
          .font(.subheadline)
          .foregroundStyle(DesignTokens.Colors.textSecondary)
          .padding(DesignTokens.Spacing.md)
          .frame(maxWidth: .infinity, alignment: .leading)
          .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
      }
    }
  }
}

private struct TokenHeatStripHost: View {
  let heat: [TokenHeatData]
  let state: TokenInspectionState

  var body: some View {
    TokenHeatCanvas(
      tokens: heat,
      hoveredIndex: state.hoveredIndex,
      selectedIndex: state.selectedIndex,
      onHoverIndex: { idx in
        if state.hoveredIndex != idx {
          state.hoveredIndex = idx
        }
      },
      onSelectIndex: { idx in
        state.selectedIndex = idx
      }
    )
    .frame(height: 76)
    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
    .overlay {
      RoundedRectangle(cornerRadius: 10, style: .continuous)
        .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
    }
  }
}

private struct TokenDetailReadoutStrip: View {
  let ids: [Int]
  let heat: [TokenHeatData]
  let state: TokenInspectionState

  var body: some View {
    if let activeIdx = state.hoveredIndex ?? state.selectedIndex, activeIdx >= 0, activeIdx < ids.count {
      let td = heat[activeIdx]
      HStack(spacing: DesignTokens.Spacing.lg) {
        stat("Token Index", "#\(activeIdx)")
        stat("Token ID", "\(ids[activeIdx])")
        stat("Log-Prob", String(format: "%.4f", td.logprob))
        stat("Entropy", String(format: "%.4f", td.entropy))
        stat("Advantage", String(format: "%+.4f", td.advantage), td.advantage >= 0 ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.crimsonText)
        if td.isTransition > 0.5 {
          Text("Transition")
            .font(.caption.weight(.medium))
            .foregroundStyle(DesignTokens.Colors.verifiedTeal)
        }
        Spacer()
      }
      .padding(.horizontal, 12)
      .padding(.vertical, 8)
      .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: 8, style: .continuous)
          .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
      }
    }
  }

  private func stat(_ label: String, _ value: String, _ color: Color = DesignTokens.Colors.textPrimary) -> some View {
    HStack(spacing: 4) {
      Text(label)
        .font(.caption)
        .foregroundStyle(DesignTokens.Colors.textTertiary)
      Text(value)
        .font(DesignTokens.Typography.monoLabel)
        .monoNumeric()
        .foregroundStyle(color)
    }
  }
}

private struct TokenChipStrip: View {
  let ids: [Int]
  let heat: [TokenHeatData]
  let state: TokenInspectionState

  var body: some View {
    ScrollView(.horizontal, showsIndicators: false) {
      LazyHStack(spacing: 4) {
        ForEach(0..<ids.count, id: \.self) { idx in
          let td = heat[idx]
          let isSel = idx == state.selectedIndex
          Button {
            state.selectedIndex = idx
          } label: {
            Text(verbatim: String(ids[idx]))
              .font(DesignTokens.Typography.monoLabel)
              .monoNumeric()
              .foregroundStyle(isSel ? DesignTokens.Colors.inkOnSignal : DesignTokens.Colors.textPrimary)
              .padding(.horizontal, 6)
              .padding(.vertical, 4)
              .background(
                isSel
                  ? DesignTokens.Colors.positiveAmber
                  : (td.advantage > 0 ? DesignTokens.Colors.positiveAmber.opacity(0.18) : (td.advantage < 0 ? DesignTokens.Colors.negativeCrimson.opacity(0.18) : DesignTokens.Colors.controlWell)),
                in: RoundedRectangle(cornerRadius: 5, style: .continuous)
              )
          }
          .buttonStyle(.plain)
        }
      }
      .padding(.vertical, 2)
    }
  }
}
