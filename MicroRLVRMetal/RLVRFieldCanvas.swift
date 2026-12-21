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
    if MetalCapabilities.sharedDevice != nil {
      MetalSurfaceView<RLVRFieldRenderer>(
        preferredFPS: 120,
        isOnDemand: false,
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

@MainActor
public final class RLVRFieldRenderer: NSObject, MetalRingRenderer {
  private static let ringCount = 3
  private static let maxBars = 32
  private static let binsPerBar = 64

  private weak var targetView: MTKView?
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
  private var lastConfiguredSignature: Int = 0
  private var onHoverIndex: ((Int?) -> Void)?
  private var onSelectRollout: ((RolloutSnapshot) -> Void)?

  public private(set) var isSettled: Bool = false
  public private(set) var isZeroVarianceActive: Bool = false

  public static func rowGeometry(
    rowCount: Int,
    viewportHeight: Float
  ) -> (rowHeight: Float, gap: Float, startY: Float, totalHeight: Float) {
    guard rowCount > 0 else {
      return (0, 0, 16.0, 0)
    }
    let innerH = max(1.0, viewportHeight - 32.0)
    let gap: Float = rowCount > 12 ? 3.0 : 10.0
    let minRowH: Float = rowCount > 12 ? 4.0 : 18.0
    let totalGaps = gap * Float(max(0, rowCount - 1))
    let rowH = min(56.0, max(minRowH, (innerH - totalGaps) / Float(rowCount)))
    let totalH = rowH * Float(rowCount) + totalGaps
    let startY = 16.0 + (innerH - totalH) * 0.5
    return (rowH, gap, startY, totalH)
  }

  public init(device: any MTLDevice) {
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

  public func attach(view: MTKView) {
    self.targetView = view
  }

  public func configure(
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
    let newSelectedIndex = clipped.firstIndex(where: { $0.id == selectedRolloutID }) ?? -1

    var hasher = Hasher()
    hasher.combine(clipped.count)
    hasher.combine(maxTokens)
    hasher.combine(newSelectedIndex)
    for item in clipped {
      hasher.combine(item.id)
      hasher.combine(item.advantage)
      hasher.combine(item.tokenCount)
      hasher.combine(item.verifierPassed)
    }
    let signature = hasher.finalize()
    if signature == lastConfiguredSignature && !clipped.isEmpty {
      return
    }
    lastConfiguredSignature = signature

    let countChanged = clipped.count != self.rollouts.count
    self.rollouts = clipped
    self.selectedIndex = newSelectedIndex

    let rawMaxAbsAdv = clipped.map { abs(Float($0.advantage)) }.max() ?? 0
    let maxAbsAdv = max(0.05, rawMaxAbsAdv)
    let totalRewards = clipped.map { $0.reward + $0.formatReward }
    if let minR = totalRewards.min(), let maxR = totalRewards.max(),
       ((maxR - minR) <= 1e-6 || rawMaxAbsAdv < 1e-5) {
      self.zeroVarianceFlag = 1.0
      self.isZeroVarianceActive = true
    } else {
      self.zeroVarianceFlag = 0.0
      self.isZeroVarianceActive = false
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

    wakeRenderLoop()
  }

  public func wakeRenderLoop() {
    isSettled = false
    lastFrameTime = CACurrentMediaTime()
    targetView?.isPaused = false
  }

  /// Advances spring physics one step and returns whether motion has settled.
  @discardableResult
  public func stepSpring(dt: Float) -> Bool {
    let stiffness: Float = 190.0
    let damping: Float = 24.0
    let activeCount = rollouts.count
    var maxDisp: Float = 0
    var maxVel: Float = 0

    for i in 0..<activeCount {
      let disp = targetAdvantages[i] - currentAdvantages[i]
      let accel = disp * stiffness - advantageVelocities[i] * damping
      advantageVelocities[i] += accel * dt
      currentAdvantages[i] += advantageVelocities[i] * dt
      let fracDisp = targetFractions[i] - currentFractions[i]
      currentFractions[i] += fracDisp * min(1.0, dt * 14.0)
      barScratch[i].advantage = currentAdvantages[i]
      barScratch[i].tokenFraction = currentFractions[i]
      maxDisp = max(maxDisp, abs(targetAdvantages[i] - currentAdvantages[i]), abs(targetFractions[i] - currentFractions[i]))
      maxVel = max(maxVel, abs(advantageVelocities[i]))
    }

    let settled = (maxDisp <= 0.0005 && maxVel <= 0.0005)
    if settled {
      for i in 0..<activeCount {
        currentAdvantages[i] = targetAdvantages[i]
        currentFractions[i] = targetFractions[i]
        advantageVelocities[i] = 0
        barScratch[i].advantage = currentAdvantages[i]
        barScratch[i].tokenFraction = currentFractions[i]
      }
    }
    isSettled = settled
    return settled
  }

  public func handlePointerMove(_ normalizedUV: CGPoint?) {
    guard let uv = normalizedUV else {
      if hoveredIndex != -1 {
        hoveredIndex = -1
        onHoverIndex?(nil)
        wakeRenderLoop()
      }
      return
    }
    let idx = hitTestRow(normalizedY: Float(uv.y))
    if idx != hoveredIndex {
      hoveredIndex = idx
      onHoverIndex?(idx >= 0 ? idx : nil)
      wakeRenderLoop()
    }
  }

  public func handlePointerClick(_ normalizedUV: CGPoint) {
    let idx = hitTestRow(normalizedY: Float(normalizedUV.y))
    guard idx >= 0 && idx < rollouts.count else { return }
    selectedIndex = idx
    onSelectRollout?(rollouts[idx])
    wakeRenderLoop()
  }

  private func hitTestRow(normalizedY: Float) -> Int {
    let count = rollouts.count
    guard count > 0 else { return -1 }
    let geom = Self.rowGeometry(rowCount: count, viewportHeight: Float(viewportSize.height))
    let py = normalizedY * Float(viewportSize.height)
    let relY = py - geom.startY
    guard relY >= 0 && relY <= geom.totalHeight else { return -1 }
    let stride = geom.rowHeight + geom.gap
    let rowIdx = Int(floor(relY / stride))
    guard rowIdx >= 0 && rowIdx < count else { return -1 }
    return (relY - Float(rowIdx) * stride) <= geom.rowHeight ? rowIdx : -1
  }

  public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
    viewportSize = view.bounds.size
    wakeRenderLoop()
  }

  public func draw(in view: MTKView) {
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

    let settled = stepSpring(dt: dt)
    let activeCount = rollouts.count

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

    if settled {
      view.isPaused = true
    }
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
