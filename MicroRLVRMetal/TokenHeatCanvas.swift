import MetalKit
import MicroRLVRCore
import SwiftUI

public struct TokenHeatCanvas: View {
  public let tokens: [TokenHeatData]
  public let hoveredIndex: Int?
  public let selectedIndex: Int?
  public let onHoverIndex: (Int?) -> Void
  public let onSelectIndex: (Int) -> Void

  public init(
    tokens: [TokenHeatData],
    hoveredIndex: Int?,
    selectedIndex: Int?,
    onHoverIndex: @escaping (Int?) -> Void,
    onSelectIndex: @escaping (Int) -> Void
  ) {
    self.tokens = tokens
    self.hoveredIndex = hoveredIndex
    self.selectedIndex = selectedIndex
    self.onHoverIndex = onHoverIndex
    self.onSelectIndex = onSelectIndex
  }

  public var body: some View {
    if MetalCapabilities.sharedDevice != nil {
      MetalSurfaceView<TokenHeatRenderer>(
        preferredFPS: 120,
        isOnDemand: true,
        makeCoordinator: { device in
          TokenHeatRenderer(device: device)
        },
        updateCoordinator: { renderer in
          renderer.configure(
            tokens: tokens,
            hoveredIndex: hoveredIndex,
            selectedIndex: selectedIndex,
            onHoverIndex: onHoverIndex,
            onSelectIndex: onSelectIndex
          )
        }
      )
    } else {
      DesignTokens.Colors.canvasVoid
    }
  }
}

@MainActor
public final class TokenHeatRenderer: NSObject, MetalRingRenderer {
  private static let ringCount = 3
  public static let maxTokens = 4096

  private weak var targetView: MTKView?
  private let queue: (any MTLCommandQueue)?
  private let pipeline: (any MTLRenderPipelineState)?
  private let uniformBuffers: [any MTLBuffer]
  private let tokenBuffers: [any MTLBuffer]
  private var ringIndex = 0
  private var viewportSize = CGSize(width: 600, height: 64)

  private var tokenScratch = [TokenHeatData](repeating: TokenHeatData(advantage: 0, entropy: 0, logprob: 0, isTransition: 0), count: maxTokens)
  public private(set) var tokenCount = 0
  private var maxEntropy: Float = 2.0
  private var maxAbsAdv: Float = 1.0
  private var hoveredIndex = -1
  private var selectedIndex = -1
  private var lastSignature: Int = 0
  private var onHoverIndex: ((Int?) -> Void)?
  private var onSelectIndex: ((Int) -> Void)?

  public init(device: any MTLDevice) {
    self.queue = device.makeCommandQueue()
    self.pipeline = try? MetalPipelineFactory.makePipeline(device: device, shader: .tokenHeat)

    var uBufs: [any MTLBuffer] = []
    var tBufs: [any MTLBuffer] = []
    for _ in 0..<Self.ringCount {
      if let u = device.makeBuffer(length: MemoryLayout<TokenHeatUniforms>.stride, options: .storageModeShared) {
        uBufs.append(u)
      }
      if let t = device.makeBuffer(length: MemoryLayout<TokenHeatData>.stride * Self.maxTokens, options: .storageModeShared) {
        tBufs.append(t)
      }
    }
    self.uniformBuffers = uBufs
    self.tokenBuffers = tBufs
    super.init()
  }

  public func attach(view: MTKView) {
    self.targetView = view
  }

  public func configure(
    tokens: [TokenHeatData],
    hoveredIndex: Int?,
    selectedIndex: Int?,
    onHoverIndex: @escaping (Int?) -> Void,
    onSelectIndex: @escaping (Int) -> Void
  ) {
    self.onHoverIndex = onHoverIndex
    self.onSelectIndex = onSelectIndex

    let nextHover = hoveredIndex ?? -1
    let nextSelect = selectedIndex ?? -1
    var hasher = Hasher()
    hasher.combine(tokens.count)
    hasher.combine(nextHover)
    hasher.combine(nextSelect)
    hasher.combine(tokens.first?.logprob)
    hasher.combine(tokens.first?.advantage)
    hasher.combine(tokens.count > 1 ? tokens[tokens.count / 2].logprob : 0)
    hasher.combine(tokens.last?.logprob)
    hasher.combine(tokens.last?.advantage)
    let sig = hasher.finalize()
    if sig == lastSignature && !tokens.isEmpty {
      return
    }
    lastSignature = sig

    self.hoveredIndex = nextHover
    self.selectedIndex = nextSelect

    let count = min(Self.maxTokens, tokens.count)
    self.tokenCount = count
    var maxE: Float = 0.5
    var maxA: Float = 0.05
    for i in 0..<count {
      tokenScratch[i] = tokens[i]
      maxE = max(maxE, tokens[i].entropy)
      maxA = max(maxA, abs(tokens[i].advantage))
    }
    self.maxEntropy = maxE
    self.maxAbsAdv = maxA

    if let view = targetView {
      view.setNeedsDisplay(view.bounds)
    }
  }

  public func handlePointerMove(_ normalizedUV: CGPoint?) {
    guard let uv = normalizedUV, tokenCount > 0 else {
      if hoveredIndex != -1 {
        hoveredIndex = -1
        onHoverIndex?(nil)
        if let view = targetView {
          view.setNeedsDisplay(view.bounds)
        }
      }
      return
    }
    let idx = hitTestToken(normalizedX: Float(uv.x))
    if idx != hoveredIndex {
      hoveredIndex = idx
      onHoverIndex?(idx >= 0 ? idx : nil)
      if let view = targetView {
        view.setNeedsDisplay(view.bounds)
      }
    }
  }

  public func handlePointerClick(_ normalizedUV: CGPoint) {
    let idx = hitTestToken(normalizedX: Float(normalizedUV.x))
    guard idx >= 0 && idx < tokenCount else { return }
    selectedIndex = idx
    onSelectIndex?(idx)
    if let view = targetView {
      view.setNeedsDisplay(view.bounds)
    }
  }

  private func hitTestToken(normalizedX: Float) -> Int {
    guard tokenCount > 0 else { return -1 }
    let innerW = max(1.0, Float(viewportSize.width) - 16.0)
    let localX = normalizedX * Float(viewportSize.width) - 8.0
    guard localX >= 0 && localX <= innerW else { return -1 }
    return min(tokenCount - 1, max(0, Int(floor((localX / innerW) * Float(tokenCount)))))
  }

  public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
    viewportSize = view.bounds.size
    view.setNeedsDisplay(view.bounds)
  }

  public func draw(in view: MTKView) {
    guard let pipeline,
          let queue,
          !uniformBuffers.isEmpty,
          !tokenBuffers.isEmpty,
          let passDesc = view.currentRenderPassDescriptor,
          let drawable = view.currentDrawable,
          let cmdBuffer = queue.makeCommandBuffer(),
          let encoder = cmdBuffer.makeRenderCommandEncoder(descriptor: passDesc) else {
      return
    }

    viewportSize = view.bounds.size
    let slot = ringIndex % Self.ringCount
    ringIndex += 1

    var uniforms = TokenHeatUniforms(
      viewportSize: SIMD2<Float>(Float(max(1, viewportSize.width)), Float(max(1, viewportSize.height))),
      tokenCount: Float(tokenCount),
      hoveredIndex: Float(hoveredIndex),
      selectedIndex: Float(selectedIndex),
      maxEntropy: maxEntropy,
      maxAbsAdvantage: maxAbsAdv
    )

    memcpy(uniformBuffers[slot].contents(), &uniforms, MemoryLayout<TokenHeatUniforms>.stride)
    if tokenCount > 0 {
      memcpy(tokenBuffers[slot].contents(), &tokenScratch, MemoryLayout<TokenHeatData>.stride * tokenCount)
    }

    encoder.setRenderPipelineState(pipeline)
    encoder.setFragmentBuffer(uniformBuffers[slot], offset: 0, index: 0)
    encoder.setFragmentBuffer(tokenBuffers[slot], offset: 0, index: 1)
    encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
    encoder.endEncoding()
    cmdBuffer.present(drawable)
    cmdBuffer.commit()
  }
}
