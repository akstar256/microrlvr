import AppKit
import MicroRLVRCore
import SwiftUI

struct RecipeInspectorView: View {
  @Bindable var document: MicroRLVRExperimentDocument
  let cachedModels: [CachedModelInfo]
  let isLocked: Bool

  private var clipHigherBinding: Binding<Bool> {
    Binding(
      get: { document.recipe.isClipHigherEnabled },
      set: { enabled in
        document.recipe.clipHigh = enabled ? 0.28 : document.recipe.clipLow
      }
    )
  }

  private var tokenBudget: Int {
    RecipeInputValidation.tokenBudget(
      groupSize: document.recipe.groupSize,
      maxTokens: document.recipe.maxCompletionTokens
    )
  }

  private var isHighMemoryBudget: Bool {
    RecipeInputValidation.isHighMemoryBudget(
      groupSize: document.recipe.groupSize,
      maxTokens: document.recipe.maxCompletionTokens
    )
  }

  var body: some View {
    Form {
      Section {
        TextField("Name", text: $document.manifest.name)
          .disabled(isLocked)
        LabeledContent("Package") {
          Text(".microrlvr")
            .font(DesignTokens.Typography.monoBody)
            .foregroundStyle(DesignTokens.Colors.textSecondary)
        }
        LabeledContent("Schema") {
          Text("v\(document.manifest.schemaVersion)")
            .font(DesignTokens.Typography.monoBody)
            .monoNumeric()
            .foregroundStyle(DesignTokens.Colors.textSecondary)
        }
      } header: {
        Text("Experiment")
      } footer: {
        if isLocked {
          Text("Recipe settings are locked while a training run is active.")
            .font(.caption2)
            .foregroundStyle(DesignTokens.Colors.positiveAmber)
        }
      }

      Section("Model & Algorithm") {
        Picker("Algorithm", selection: $document.recipe.algorithm) {
          ForEach(AlgorithmVariant.allCases) { variant in
            Text(variant.displayName).tag(variant)
          }
        }
        .pickerStyle(.menu)
        .onChange(of: document.recipe.algorithm) { _, newValue in
          document.recipe.clipLow = newValue.defaultClipLow
          document.recipe.clipHigh = newValue.defaultClipHigh
          document.recipe.dynamicSampling = newValue.enablesDynamicSamplingByDefault
          document.recipe.tokenLevelLoss = newValue.enablesTokenLevelLossByDefault
        }

        if cachedModels.isEmpty {
          LabeledContent("Base Model") {
            Text(document.recipe.modelID)
              .font(DesignTokens.Typography.monoLabel)
              .lineLimit(1)
              .truncationMode(.middle)
          }
        } else {
          Picker("Base Model", selection: $document.recipe.modelID) {
            ForEach(cachedModels) { model in
              Text(model.modelID).tag(model.modelID)
            }
            if !cachedModels.contains(where: { $0.modelID == document.recipe.modelID }) {
              Text(document.recipe.modelID).tag(document.recipe.modelID)
            }
          }
          .pickerStyle(.menu)
        }

        LabeledContent("Dataset") {
          HStack(spacing: 6) {
            Text(datasetDisplayName)
              .font(DesignTokens.Typography.monoLabel)
              .foregroundStyle(DesignTokens.Colors.textSecondary)
              .lineLimit(1)
              .truncationMode(.middle)
              .help(document.recipe.datasetPath ?? "Bundled starter pack for \(document.recipe.activeDomain.displayName)")
            Button("Choose…", action: chooseDataset)
              .controlSize(.mini)
              .fixedSize()
          }
          .frame(maxWidth: .infinity, alignment: .trailing)
        }
      }
      .disabled(isLocked)

      Section {
        EditableIntStepperRow(
          label: "Group Size (G)",
          accessibilityName: "Group size",
          value: $document.recipe.groupSize,
          range: RecipeInputValidation.groupSizeRange,
          step: 2,
          fieldWidth: 48
        )

        EditableMaxTokensRow(
          value: $document.recipe.maxCompletionTokens
        )

        EditableLearningRateRow(
          value: $document.recipe.learningRate
        )

        EditableKLBetaRow(
          value: $document.recipe.klCoefficient
        )

        EditableIntStepperRow(
          label: "LoRA Rank (r)",
          accessibilityName: "LoRA rank",
          value: $document.recipe.loraRank,
          range: RecipeInputValidation.loraRankRange,
          step: 4,
          fieldWidth: 52
        )

        EditableIntStepperRow(
          label: "LoRA Layers",
          accessibilityName: "LoRA layers",
          value: $document.recipe.loraNumLayers,
          range: RecipeInputValidation.loraLayersRange,
          step: 2,
          fieldWidth: 48
        )

        EditableIntStepperRow(
          label: "Total Steps",
          accessibilityName: "Total steps",
          value: $document.recipe.totalSteps,
          range: RecipeInputValidation.totalStepsRange,
          step: 5,
          fieldWidth: 58
        )
      } header: {
        Text("Hyperparameters")
      } footer: {
        HStack(spacing: 4) {
          if isHighMemoryBudget {
            Image(systemName: "exclamationmark.triangle.fill")
              .font(.caption2)
              .accessibilityHidden(true)
          }
          Text(batchBudgetCaption)
            .font(.caption2)
            .monoNumeric()
        }
        .foregroundStyle(isHighMemoryBudget ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.textTertiary)
      }
      .disabled(isLocked)

      Section("DAPO Enhancements") {
        Toggle("Clip-Higher (0.20 / 0.28)", isOn: clipHigherBinding)
        Toggle("Dynamic Sampling", isOn: $document.recipe.dynamicSampling)
        Toggle("Token-Level Loss", isOn: $document.recipe.tokenLevelLoss)
      }
      .disabled(isLocked)

      Section {
        VStack(alignment: .leading, spacing: 4) {
          ForEach(document.recipe.verifierOrder) { domain in
            HStack(spacing: 8) {
              Image(systemName: "line.3.horizontal")
                .font(.caption2)
                .foregroundStyle(DesignTokens.Colors.textTertiary)
                .accessibilityHidden(true)
              Image(systemName: domain.systemImage)
                .font(.caption)
                .foregroundStyle(domain == document.recipe.activeDomain ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.textSecondary)
                .frame(width: 14)
                .accessibilityHidden(true)
              Text(domain.displayName)
                .font(.subheadline)
                .foregroundStyle(DesignTokens.Colors.textPrimary)
              Spacer()
              if domain == document.recipe.activeDomain {
                Text("Active")
                  .font(.caption2.weight(.medium))
                  .foregroundStyle(DesignTokens.Colors.verifiedTeal)
              }
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .background(DesignTokens.Colors.controlWell.opacity(0.65), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
          }
          .reorderable()
        }
        .reorderContainer(for: VerifierDomain.self) { difference in
          guard !isLocked else { return }
          applyReorder(difference, to: &document.recipe.verifierOrder)
        }
      } header: {
        Text("Verifier Priority")
      } footer: {
        Text("Drag to reorder domains. The top domain is used for rollout verification and dataset defaults.")
          .font(.caption2)
          .foregroundStyle(DesignTokens.Colors.textTertiary)
      }
      .disabled(isLocked)
    }
    .formStyle(.grouped)
  }

  private var batchBudgetCaption: String {
    let formatted = tokenBudget.formatted(.number)
    if isHighMemoryBudget {
      return "Batch budget: G × L = \(formatted) max tokens/step · High Unified Memory"
    }
    return "Batch budget: G × L = \(formatted) max tokens/step"
  }

  private var datasetDisplayName: String {
    if let path = document.recipe.datasetPath, !path.isEmpty {
      return URL(filePath: path).lastPathComponent
    }
    return "Starter · \(document.recipe.activeDomain.rawValue)"
  }

  private func chooseDataset() {
    let panel = NSOpenPanel()
    panel.title = "Select Verifiable Dataset (.jsonl)"
    panel.canChooseFiles = true
    panel.canChooseDirectories = false
    panel.allowsMultipleSelection = false
    if panel.runModal() == .OK, let url = panel.url {
      document.recipe.datasetPath = url.path(percentEncoded: false)
    }
  }

  private func applyReorder(
    _ difference: ReorderDifference<VerifierDomain.ID, ReorderableSingleCollectionIdentifier>,
    to collection: inout [VerifierDomain]
  ) {
    let moving = Set(difference.sources)
    guard !moving.isEmpty else { return }
    var moved: [VerifierDomain] = []
    moved.reserveCapacity(moving.count)
    collection.removeAll { element in
      guard moving.contains(element.id) else { return false }
      moved.append(element)
      return true
    }
    switch difference.destination.position {
    case .before(let targetID):
      let index = collection.firstIndex { $0.id == targetID } ?? collection.endIndex
      collection.insert(contentsOf: moved, at: index)
    case .end:
      collection.append(contentsOf: moved)
    }
  }
}

private struct EditableIntStepperRow: View {
  let label: String
  let accessibilityName: String
  @Binding var value: Int
  let range: ClosedRange<Int>
  let step: Int
  let fieldWidth: CGFloat

  @State private var text = ""
  @FocusState private var isFocused: Bool

  private var isInvalidDraft: Bool {
    isFocused && !text.isEmpty && !RecipeInputValidation.isValidIntInput(text)
  }

  var body: some View {
    LabeledContent(label) {
      HStack(spacing: 6) {
        TextField(accessibilityName, text: $text)
          .textFieldStyle(.roundedBorder)
          .labelsHidden()
          .font(DesignTokens.Typography.monoBody)
          .monoNumeric()
          .multilineTextAlignment(.trailing)
          .frame(width: fieldWidth)
          .focused($isFocused)
          .overlay(alignment: .leading) {
            if isInvalidDraft {
              RoundedRectangle(cornerRadius: 1, style: .continuous)
                .fill(DesignTokens.Colors.negativeCrimson)
                .frame(width: 2)
                .padding(.vertical, 3)
            }
          }
          .help("Range \(range.lowerBound)–\(range.upperBound)")
          .accessibilityLabel(accessibilityName)
          .onSubmit(commitText)
          .onChange(of: isFocused) { _, focused in
            if !focused {
              commitText()
            }
          }

        Stepper(accessibilityName, value: $value, in: range, step: step)
          .labelsHidden()
      }
    }
    .onAppear {
      text = "\(value)"
    }
    .onChange(of: value) { _, newValue in
      let clamped = RecipeInputValidation.clampInt(newValue, to: range)
      if clamped != newValue {
        value = clamped
      }
      if !isFocused {
        text = "\(clamped)"
      }
    }
  }

  private func commitText() {
    let clamped = RecipeInputValidation.parseAndClampInt(text, in: range, fallback: value)
    if clamped != value {
      value = clamped
    }
    text = "\(clamped)"
  }
}

private struct EditableMaxTokensRow: View {
  @Binding var value: Int
  @State private var text = ""
  @FocusState private var isFocused: Bool

  private var isInvalidDraft: Bool {
    isFocused && !text.isEmpty && !RecipeInputValidation.isValidIntInput(text)
  }

  var body: some View {
    LabeledContent("Max Tokens (L)") {
      HStack(spacing: 4) {
        TextField("Max tokens", text: $text)
          .textFieldStyle(.roundedBorder)
          .labelsHidden()
          .font(DesignTokens.Typography.monoBody)
          .monoNumeric()
          .multilineTextAlignment(.trailing)
          .frame(width: 64)
          .focused($isFocused)
          .overlay(alignment: .leading) {
            if isInvalidDraft {
              RoundedRectangle(cornerRadius: 1, style: .continuous)
                .fill(DesignTokens.Colors.negativeCrimson)
                .frame(width: 2)
                .padding(.vertical, 3)
            }
          }
          .help("Enter 32–4096 tokens or pick a preset")
          .accessibilityLabel("Max completion tokens")
          .onSubmit(commitText)
          .onChange(of: isFocused) { _, focused in
            if !focused {
              commitText()
            }
          }

        Menu {
          ForEach(RecipeInputValidation.maxTokenPresets, id: \.self) { preset in
            Button {
              value = preset
              text = "\(preset)"
            } label: {
              if value == preset {
                Label("\(preset)", systemImage: "checkmark")
              } else {
                Text("\(preset)")
              }
            }
          }
        } label: {
          Image(systemName: "chevron.down")
            .font(.system(size: 10, weight: .semibold))
            .foregroundStyle(DesignTokens.Colors.textSecondary)
            .frame(width: 18, height: 20)
            .contentShape(Rectangle())
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .fixedSize()
        .help("Choose a Max Tokens preset")
        .accessibilityLabel("Max tokens presets")
      }
    }
    .onAppear {
      text = "\(value)"
    }
    .onChange(of: value) { _, newValue in
      let clamped = RecipeInputValidation.clampMaxTokens(newValue)
      if clamped != newValue {
        value = clamped
      }
      if !isFocused {
        text = "\(clamped)"
      }
    }
  }

  private func commitText() {
    let clamped = RecipeInputValidation.parseAndClampMaxTokens(text, fallback: value)
    if clamped != value {
      value = clamped
    }
    text = "\(clamped)"
  }
}

private struct EditableLearningRateRow: View {
  @Binding var value: Double
  @State private var text = ""
  @FocusState private var isFocused: Bool

  private var isInvalidDraft: Bool {
    isFocused && !text.isEmpty && RecipeInputValidation.parseLearningRate(text) == nil
  }

  var body: some View {
    LabeledContent("Learning Rate") {
      HStack(spacing: 4) {
        TextField("Learning rate", text: $text)
          .textFieldStyle(.roundedBorder)
          .labelsHidden()
          .font(DesignTokens.Typography.monoBody)
          .monoNumeric()
          .multilineTextAlignment(.trailing)
          .frame(width: 78)
          .focused($isFocused)
          .overlay(alignment: .leading) {
            if isInvalidDraft {
              RoundedRectangle(cornerRadius: 1, style: .continuous)
                .fill(DesignTokens.Colors.negativeCrimson)
                .frame(width: 2)
                .padding(.vertical, 3)
            }
          }
          .help("Accepts scientific or decimal input, e.g. 3e-6 or 0.00001 (1e-7 to 1e-2)")
          .accessibilityLabel("Learning rate")
          .onSubmit(commitText)
          .onChange(of: isFocused) { _, focused in
            if !focused {
              commitText()
            }
          }

        Menu {
          ForEach(RecipeInputValidation.learningRatePresets, id: \.self) { preset in
            Button {
              value = preset
              text = RecipeInputValidation.formatLearningRate(preset)
            } label: {
              let labelText = RecipeInputValidation.formatLearningRate(preset)
              if abs(value - preset) <= preset * 0.01 {
                Label(labelText, systemImage: "checkmark")
              } else {
                Text(labelText)
              }
            }
          }
        } label: {
          Image(systemName: "chevron.down")
            .font(.system(size: 10, weight: .semibold))
            .foregroundStyle(DesignTokens.Colors.textSecondary)
            .frame(width: 18, height: 20)
            .contentShape(Rectangle())
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .fixedSize()
        .help("Choose a Learning Rate preset")
        .accessibilityLabel("Learning rate presets")
      }
    }
    .onAppear {
      text = RecipeInputValidation.formatLearningRate(value)
    }
    .onChange(of: value) { _, newValue in
      let clamped = RecipeInputValidation.clampLearningRate(newValue)
      if clamped != newValue {
        value = clamped
      }
      if !isFocused {
        text = RecipeInputValidation.formatLearningRate(clamped)
      }
    }
  }

  private func commitText() {
    let clamped = RecipeInputValidation.parseAndClampLearningRate(text, fallback: value)
    if clamped != value {
      value = clamped
    }
    text = RecipeInputValidation.formatLearningRate(clamped)
  }
}

private struct EditableKLBetaRow: View {
  @Binding var value: Double
  @State private var text = ""
  @FocusState private var isFocused: Bool

  private var isInvalidDraft: Bool {
    isFocused && !text.isEmpty && RecipeInputValidation.parseKLCoefficient(text) == nil
  }

  var body: some View {
    LabeledContent("KL Beta") {
      TextField("KL coefficient", text: $text)
        .textFieldStyle(.roundedBorder)
        .labelsHidden()
        .font(DesignTokens.Typography.monoBody)
        .monoNumeric()
        .multilineTextAlignment(.trailing)
        .frame(width: 72)
        .focused($isFocused)
        .overlay(alignment: .leading) {
          if isInvalidDraft {
            RoundedRectangle(cornerRadius: 1, style: .continuous)
              .fill(DesignTokens.Colors.negativeCrimson)
              .frame(width: 2)
              .padding(.vertical, 3)
          }
        }
        .help("Enter 0.000 to 1.000")
        .accessibilityLabel("KL coefficient beta")
        .onSubmit(commitText)
        .onChange(of: isFocused) { _, focused in
          if !focused {
            commitText()
          }
        }
    }
    .onAppear {
      text = RecipeInputValidation.formatKLCoefficient(value)
    }
    .onChange(of: value) { _, newValue in
      let clamped = RecipeInputValidation.clampKLCoefficient(newValue)
      if clamped != newValue {
        value = clamped
      }
      if !isFocused {
        text = RecipeInputValidation.formatKLCoefficient(clamped)
      }
    }
  }

  private func commitText() {
    let clamped = RecipeInputValidation.parseAndClampKLCoefficient(text, fallback: value)
    if clamped != value {
      value = clamped
    }
    text = RecipeInputValidation.formatKLCoefficient(clamped)
  }
}
