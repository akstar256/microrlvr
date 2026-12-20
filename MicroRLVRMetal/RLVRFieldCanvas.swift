import MetalKit
import MicroRLVRCore
import SwiftUI

public struct RLVRFieldCanvas: View {
  public let rollouts: [RolloutSnapshot]
  public let maxTokens: Int
  public let selectedRolloutID: String?
  public let onHoverIndex: (Int?) -> Void
  public let onSelectRollout: (RolloutSnapshot) -> Void

  public init(
    rollouts: [RolloutSnapshot],
    maxTokens: Int,
    selectedRolloutID: String?,
    onHoverIndex: @escaping (Int?) -> Void = { _ in },
    onSelectRollout: @escaping (RolloutSnapshot) -> Void
  ) {
    self.rollouts = rollouts
    self.maxTokens = maxTokens
    self.selectedRolloutID = selectedRolloutID
    self.onHoverIndex = onHoverIndex
    self.onSelectRollout = onSelectRollout
  }

  public var body: some View {
    if MTLCreateSystemDefaultDevice() != nil {
      MetalSurfaceView<RLVRFieldRenderer>(
        preferredFPS: 120,
        makeCoordinator: { device in
          RLVRFieldRenderer(device: device)
        },
        updateCoordinator: { renderer in
          renderer.configure(
            rollouts: rollouts,
            maxTokens: maxTokens,
            selectedRolloutID: selectedRolloutID,
            onHoverIndex: onHoverIndex,
            onSelectRollout: onSelectRollout
          )
        }
      )
    } else {
      FallbackFieldCanvas(rollouts: rollouts, onSelectRollout: onSelectRollout)
    }
  }
}

final class RLVRFieldRenderer: NSObject, MetalRingRenderer {
  private static let ringCount = 3
  private static let maxBars = 32
  private static let binsPerBar = 64

  private let queue: (any MTLCommandQueue)?
  private let pipeline: (any MTLRenderPipelineState)?
  private let uniformBuffers: [any MTLBuffer]
  private let barBuffers: [any MTLBuffer]
  private let entropyBuffers: [any MTLBuffer]
  private var ringIndex = 0
  private var viewportSize = CGSize(width: 600, height: 320)
  private let startTime = CACurrentMediaTime()
  private var lastFrameTime = CACurrentMediaTime()

  private var rollouts: [RolloutSnapshot] = []
  private var targetAdvantages = [Float](repeating: 0, count: maxBars)
  private var currentAdvantages = [Float](repeating: 0, count: maxBars)
  private var advantageVelocities = [Float](repeating: 0, count: maxBars)
  private var targetFractions = [Float](repeating: 0, count: maxBars)
  private var currentFractions = [Float](repeating: 0, count: maxBars)
  private var barScratch = [RLVRFieldBarData](repeating: RLVRFieldBarData(advantage: 0, reward: 0, tokenFraction: 0, passed: 0, meanEntropy: 0, rowIndex: 0), count: maxBars)
  private var entropyScratch = [Float](repeating: 0, count: maxBars * binsPerBar)

  private var maxTokens: Float = 128
  private var selectedIndex: Int = -1
  private var hoveredIndex: Int = -1
  private var zeroVarianceFlag: Float = 0
  private var onHoverIndex: ((Int?) -> Void)?
  private var onSelectRollout: ((RolloutSnapshot) -> Void)?

  init(device: any MTLDevice) {
    self.queue = device.makeCommandQueue()
    self.pipeline = try? MetalPipelineFactory.makePipeline(device: device, shader: .rlvrField)

    var uBufs: [any MTLBuffer] = []
    var bBufs: [any MTLBuffer] = []
    var eBufs: [any MTLBuffer] = []
    for _ in 0..<Self.ringCount {
      if let u = device.makeBuffer(length: MemoryLayout<RLVRFieldUniforms>.stride, options: .storageModeShared) {
        uBufs.append(u)
      }
      if let b = device.makeBuffer(length: MemoryLayout<RLVRFieldBarData>.stride * Self.maxBars, options: .storageModeShared) {
        bBufs.append(b)
      }
      if let e = device.makeBuffer(length: MemoryLayout<Float>.stride * Self.maxBars * Self.binsPerBar, options: .storageModeShared) {
        eBufs.append(e)
      }
    }
    self.uniformBuffers = uBufs
    self.barBuffers = bBufs
    self.entropyBuffers = eBufs
    super.init()
  }

  func configure(
    rollouts: [RolloutSnapshot],
    maxTokens: Int,
    selectedRolloutID: String?,
    onHoverIndex: @escaping (Int?) -> Void,
    onSelectRollout: @escaping (RolloutSnapshot) -> Void
  ) {
    self.onHoverIndex = onHoverIndex
    self.onSelectRollout = onSelectRollout
    self.maxTokens = Float(max(1, maxTokens))

    let clipped = Array(rollouts.prefix(Self.maxBars))
    let countChanged = clipped.count != self.rollouts.count
    self.rollouts = clipped
    self.selectedIndex = clipped.firstIndex(where: { $0.id == selectedRolloutID }) ?? -1

    let maxAbsAdv = max(0.05, clipped.map { abs(Float($0.advantage)) }.max() ?? 1.0)
    let rewards = clipped.map(\.reward)
    if let minR = rewards.min(), let maxR = rewards.max(), (maxR - minR) < 1e-6 {
      self.zeroVarianceFlag = 1.0
    } else {
      self.zeroVarianceFlag = 0.0
    }

    for i in 0..<clipped.count {
      let sample = clipped[i]
      let targetAdv = Float(sample.advantage) / maxAbsAdv
      let frac = min(1.0, max(0.08, Float(sample.tokenCount) / self.maxTokens))
      targetAdvantages[i] = targetAdv
      targetFractions[i] = frac
      if countChanged {
        currentAdvantages[i] = targetAdv
        currentFractions[i] = frac
        advantageVelocities[i] = 0
      }

      let entropies = sample.tokenEntropies ?? []
      let meanEnt = entropies.isEmpty ? 0.9 : (entropies.reduce(0, +) / Float(entropies.count))
      barScratch[i] = RLVRFieldBarData(
        advantage: currentAdvantages[i],
        reward: Float(sample.reward),
        tokenFraction: currentFractions[i],
        passed: sample.verifierPassed ? 1.0 : 0.0,
        meanEntropy: meanEnt,
        maxEntropy: 2.5,
        rowIndex: Float(i)
      )

      let baseOffset = i * Self.binsPerBar
      if entropies.isEmpty {
        for b in 0..<Self.binsPerBar {
          entropyScratch[baseOffset + b] = meanEnt
        }
      } else {
        for b in 0..<Self.binsPerBar {
          let srcIdx = min(entropies.count - 1, Int(Float(b) / Float(Self.binsPerBar) * Float(entropies.count)))
          entropyScratch[baseOffset + b] = entropies[srcIdx]
        }
      }
    }
  }

  func handlePointerMove(_ normalizedUV: CGPoint?) {
    guard let uv = normalizedUV else {
      if hoveredIndex != -1 {
        hoveredIndex = -1
        onHoverIndex?(nil)
      }
      return
    }
    let idx = hitTestRow(normalizedY: Float(uv.y))
    if idx != hoveredIndex {
      hoveredIndex = idx
      onHoverIndex?(idx >= 0 ? idx : nil)
    }
  }

  func handlePointerClick(_ normalizedUV: CGPoint) {
    let idx = hitTestRow(normalizedY: Float(normalizedUV.y))
    guard idx >= 0 && idx < rollouts.count else { return }
    selectedIndex = idx
    onSelectRollout?(rollouts[idx])
  }

  private func hitTestRow(normalizedY: Float) -> Int {
    let count = rollouts.count
    guard count > 0 else { return -1 }
    let innerH = max(1.0, Float(viewportSize.height) - 32.0)
    let gap: Float = 10.0
    let rowH = min(56.0, max(18.0, (innerH - gap * Float(max(0, count - 1))) / Float(count)))
    let totalH = rowH * Float(count) + gap * Float(max(0, count - 1))
    let startY = 16.0 + (innerH - totalH) * 0.5
    let py = normalizedY * Float(viewportSize.height)
    let relY = py - startY
    guard relY >= 0 && relY <= totalH else { return -1 }
    let stride = rowH + gap
    let rowIdx = Int(floor(relY / stride))
    guard rowIdx >= 0 && rowIdx < count else { return -1 }
    return (relY - Float(rowIdx) * stride) <= rowH ? rowIdx : -1
  }

  func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
    viewportSize = view.bounds.size
  }

  func draw(in view: MTKView) {
    guard let pipeline,
          let queue,
          !uniformBuffers.isEmpty,
          !barBuffers.isEmpty,
          !entropyBuffers.isEmpty,
          let passDesc = view.currentRenderPassDescriptor,
          let drawable = view.currentDrawable,
          let cmdBuffer = queue.makeCommandBuffer(),
          let encoder = cmdBuffer.makeRenderCommandEncoder(descriptor: passDesc) else {
      return
    }

    let now = CACurrentMediaTime()
    let dt = min(0.05, Float(now - lastFrameTime))
    lastFrameTime = now
    viewportSize = view.bounds.size

    // Damped spring interpolation matching UI motion feel (zero allocations).
    let stiffness: Float = 190.0
    let damping: Float = 24.0
    let activeCount = rollouts.count
    for i in 0..<activeCount {
      let disp = targetAdvantages[i] - currentAdvantages[i]
      let accel = disp * stiffness - advantageVelocities[i] * damping
      advantageVelocities[i] += accel * dt
      currentAdvantages[i] += advantageVelocities[i] * dt
      currentFractions[i] += (targetFractions[i] - currentFractions[i]) * min(1.0, dt * 14.0)
      barScratch[i].advantage = currentAdvantages[i]
      barScratch[i].tokenFraction = currentFractions[i]
    }

    let slot = ringIndex % Self.ringCount
    ringIndex += 1

    var uniforms = RLVRFieldUniforms(
      viewportSize: SIMD2<Float>(Float(max(1, viewportSize.width)), Float(max(1, viewportSize.height))),
      time: Float(now - startTime),
      barCount: Float(activeCount),
      maxTokenCount: maxTokens,
      hoveredIndex: Float(hoveredIndex),
      selectedIndex: Float(selectedIndex),
      zeroVariance: zeroVarianceFlag
    )

    memcpy(uniformBuffers[slot].contents(), &uniforms, MemoryLayout<RLVRFieldUniforms>.stride)
    if activeCount > 0 {
      memcpy(barBuffers[slot].contents(), &barScratch, MemoryLayout<RLVRFieldBarData>.stride * activeCount)
      memcpy(entropyBuffers[slot].contents(), &entropyScratch, MemoryLayout<Float>.stride * activeCount * Self.binsPerBar)
    }

    encoder.setRenderPipelineState(pipeline)
    encoder.setFragmentBuffer(uniformBuffers[slot], offset: 0, index: 0)
    encoder.setFragmentBuffer(barBuffers[slot], offset: 0, index: 1)
    encoder.setFragmentBuffer(entropyBuffers[slot], offset: 0, index: 2)
    encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
    encoder.endEncoding()
    cmdBuffer.present(drawable)
    cmdBuffer.commit()
  }
}

private struct FallbackFieldCanvas: View {
  let rollouts: [RolloutSnapshot]
  let onSelectRollout: (RolloutSnapshot) -> Void

  var body: some View {
    VStack(spacing: 8) {
      ForEach(rollouts) { sample in
        Button {
          onSelectRollout(sample)
        } label: {
          HStack {
            Text(sample.id)
              .font(DesignTokens.Typography.monoLabel)
            Spacer()
            RoundedRectangle(cornerRadius: 4, style: .continuous)
              .fill(sample.advantage >= 0 ? DesignTokens.Colors.positiveAmber : DesignTokens.Colors.negativeCrimson)
              .frame(width: 120, height: 12)
          }
          .padding(.horizontal, 12)
          .padding(.vertical, 6)
        }
        .buttonStyle(.plain)
      }
    }
    .padding()
    .background(DesignTokens.Colors.canvasVoid)
  }
}
