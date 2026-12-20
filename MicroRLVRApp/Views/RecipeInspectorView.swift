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

  private var learningRateOptions: [Double] {
    [1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5]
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

      Section("Hyperparameters") {
        LabeledContent("Group Size") {
          HStack(spacing: 6) {
            Text("G = \(document.recipe.groupSize)")
              .font(DesignTokens.Typography.monoBody)
              .monoNumeric()
              .frame(minWidth: 46, alignment: .trailing)
            Stepper("Group Size", value: $document.recipe.groupSize, in: 2...16, step: 2)
              .labelsHidden()
          }
        }

        Picker("Max Tokens (L)", selection: $document.recipe.maxCompletionTokens) {
          Text("128").tag(128)
          Text("256").tag(256)
          Text("512").tag(512)
          Text("1024").tag(1024)
        }
        .pickerStyle(.menu)

        Picker("Learning Rate", selection: $document.recipe.learningRate) {
          ForEach(learningRateOptions, id: \.self) { lr in
            Text(String(format: "%.1e", lr)).tag(lr)
          }
          if !learningRateOptions.contains(document.recipe.learningRate) {
            Text(String(format: "%.1e", document.recipe.learningRate)).tag(document.recipe.learningRate)
          }
        }
        .pickerStyle(.menu)

        LabeledContent("KL Beta") {
          TextField("KL", value: $document.recipe.klCoefficient, format: .number.precision(.fractionLength(3)))
            .font(DesignTokens.Typography.monoBody)
            .monoNumeric()
            .frame(width: 72)
            .multilineTextAlignment(.trailing)
            .onChange(of: document.recipe.klCoefficient) { _, newValue in
              if !newValue.isFinite {
                document.recipe.klCoefficient = 0.04
              } else {
                let clamped = min(1.0, max(0.0, newValue))
                if clamped != newValue {
                  document.recipe.klCoefficient = clamped
                }
              }
            }
        }

        LabeledContent("LoRA Rank") {
          HStack(spacing: 6) {
            Text("r = \(document.recipe.loraRank)")
              .font(DesignTokens.Typography.monoBody)
              .monoNumeric()
              .frame(minWidth: 46, alignment: .trailing)
            Stepper("LoRA Rank", value: $document.recipe.loraRank, in: 4...64, step: 4)
              .labelsHidden()
          }
        }

        LabeledContent("LoRA Layers") {
          HStack(spacing: 6) {
            Text("\(document.recipe.loraNumLayers)")
              .font(DesignTokens.Typography.monoBody)
              .monoNumeric()
              .frame(minWidth: 32, alignment: .trailing)
            Stepper("LoRA Layers", value: $document.recipe.loraNumLayers, in: 2...28, step: 2)
              .labelsHidden()
          }
        }

        LabeledContent("Total Steps") {
          HStack(spacing: 6) {
            Text("\(document.recipe.totalSteps)")
              .font(DesignTokens.Typography.monoBody)
              .monoNumeric()
              .frame(minWidth: 36, alignment: .trailing)
            Stepper("Total Steps", value: $document.recipe.totalSteps, in: 5...500, step: 5)
              .labelsHidden()
          }
        }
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
