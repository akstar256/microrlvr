import MetalKit
import MicroRLVRCore
import SwiftUI

public struct KLDriftRibbonCanvas: View {
  public let telemetry: [StepTelemetry]
  public let alerts: [DiagnosticAlert]
  public let klCeiling: Double
  public let onHoverStep: (StepTelemetry?) -> Void

  public init(
    telemetry: [StepTelemetry],
    alerts: [DiagnosticAlert],
    klCeiling: Double = 0.15,
    onHoverStep: @escaping (StepTelemetry?) -> Void = { _ in }
  ) {
    self.telemetry = telemetry
    self.alerts = alerts
    self.klCeiling = klCeiling
    self.onHoverStep = onHoverStep
  }

  public var body: some View {
    if MTLCreateSystemDefaultDevice() != nil {
      MetalSurfaceView<KLDriftRibbonRenderer>(
        preferredFPS: 120,
        makeCoordinator: { device in
          KLDriftRibbonRenderer(device: device)
        },
        updateCoordinator: { renderer in
          renderer.configure(
            telemetry: telemetry,
            alerts: alerts,
            klCeiling: klCeiling,
            onHoverStep: onHoverStep
          )
        }
      )
    } else {
      DesignTokens.Colors.canvasVoid
    }
  }
}

final class KLDriftRibbonRenderer: NSObject, MetalRingRenderer {
  private static let ringCount = 3
  private static let maxPoints = 2048

  private let queue: (any MTLCommandQueue)?
  private let pipeline: (any MTLRenderPipelineState)?
  private let uniformBuffers: [any MTLBuffer]
  private let pointBuffers: [any MTLBuffer]
  private var ringIndex = 0
  private var viewportSize = CGSize(width: 600, height: 220)

  private var telemetry: [StepTelemetry] = []
  private var pointsScratch = [KLDriftPointData](repeating: KLDriftPointData(kl: 0, entropy: 0, clipFraction: 0, alertFlags: 0), count: maxPoints)
  private var pointCount = 0
  private var maxKL: Float = 0.15
  private var maxEntropy: Float = 1.5
  private var klCeiling: Float = 0.15
  private var entropyFloor: Float = 0.25
  private var hoverX: Float = -1.0
  private var lastHoveredIdx: Int = -1
  private var onHoverStep: ((StepTelemetry?) -> Void)?

  init(device: any MTLDevice) {
    self.queue = device.makeCommandQueue()
    self.pipeline = try? MetalPipelineFactory.makePipeline(device: device, shader: .klDriftRibbon)

    var uBufs: [any MTLBuffer] = []
    var pBufs: [any MTLBuffer] = []
    for _ in 0..<Self.ringCount {
      if let u = device.makeBuffer(length: MemoryLayout<KLDriftUniforms>.stride, options: .storageModeShared) {
        uBufs.append(u)
      }
      if let p = device.makeBuffer(length: MemoryLayout<KLDriftPointData>.stride * Self.maxPoints, options: .storageModeShared) {
        pBufs.append(p)
      }
    }
    self.uniformBuffers = uBufs
    self.pointBuffers = pBufs
    super.init()
  }

  func configure(
    telemetry: [StepTelemetry],
    alerts: [DiagnosticAlert],
    klCeiling: Double,
    onHoverStep: @escaping (StepTelemetry?) -> Void
  ) {
    self.onHoverStep = onHoverStep
    self.klCeiling = Float(max(0.02, klCeiling))
    let window = telemetry.count > Self.maxPoints ? Array(telemetry.suffix(Self.maxPoints)) : telemetry
    self.telemetry = window
    self.pointCount = window.count

    let step0Ent = window.first?.meanEntropy ?? 0
    self.entropyFloor = Float(step0Ent * 0.40)
    self.maxKL = max(self.klCeiling * 1.15, Float((window.map(\.klDivergence).max() ?? 0.05) * 1.2), 0.05)
    self.maxEntropy = max(0.5, Float((window.map(\.meanEntropy).max() ?? 1.2) * 1.15))

    let hasGlobalCollapse = alerts.contains { $0.kind == .entropyCollapse }
    for i in 0..<window.count {
      let item = window[i]
      var flags: Float = 0
      if (hasGlobalCollapse && step0Ent > 0.05 && item.meanEntropy < step0Ent * 0.45) {
        flags += 1.0
      }
      if item.klDivergence > klCeiling {
        flags += 2.0
      }
      pointsScratch[i] = KLDriftPointData(
        kl: Float(item.klDivergence),
        entropy: Float(item.meanEntropy),
        clipFraction: Float(item.clipFraction),
        alertFlags: flags
      )
    }
  }

  func handlePointerMove(_ normalizedUV: CGPoint?) {
    guard let uv = normalizedUV, pointCount >= 1 else {
      hoverX = -1.0
      if lastHoveredIdx != -1 {
        lastHoveredIdx = -1
        onHoverStep?(nil)
      }
      return
    }
    let w = max(1.0, Float(viewportSize.width) - 32.0)
    let localX = Float(uv.x) * Float(viewportSize.width) - 16.0
    let norm = min(1.0, max(0.0, localX / w))
    hoverX = norm
    let idx = min(pointCount - 1, max(0, Int((norm * Float(max(1, pointCount - 1))).rounded())))
    if idx != lastHoveredIdx {
      lastHoveredIdx = idx
      onHoverStep?(telemetry[idx])
    }
  }

  func handlePointerClick(_ normalizedUV: CGPoint) {
    handlePointerMove(normalizedUV)
  }

  func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
    viewportSize = view.bounds.size
  }

  func draw(in view: MTKView) {
    guard let pipeline,
          let queue,
          !uniformBuffers.isEmpty,
          !pointBuffers.isEmpty,
          let passDesc = view.currentRenderPassDescriptor,
          let drawable = view.currentDrawable,
          let cmdBuffer = queue.makeCommandBuffer(),
          let encoder = cmdBuffer.makeRenderCommandEncoder(descriptor: passDesc) else {
      return
    }

    viewportSize = view.bounds.size
    let slot = ringIndex % Self.ringCount
    ringIndex += 1

    var uniforms = KLDriftUniforms(
      viewportSize: SIMD2<Float>(Float(max(1, viewportSize.width)), Float(max(1, viewportSize.height))),
      pointCount: Float(pointCount),
      maxKL: maxKL,
      maxEntropy: maxEntropy,
      hoverX: hoverX,
      klCeiling: klCeiling,
      entropyFloor: entropyFloor
    )

    memcpy(uniformBuffers[slot].contents(), &uniforms, MemoryLayout<KLDriftUniforms>.stride)
    if pointCount > 0 {
      memcpy(pointBuffers[slot].contents(), &pointsScratch, MemoryLayout<KLDriftPointData>.stride * pointCount)
    }

    encoder.setRenderPipelineState(pipeline)
    encoder.setFragmentBuffer(uniformBuffers[slot], offset: 0, index: 0)
    encoder.setFragmentBuffer(pointBuffers[slot], offset: 0, index: 1)
    encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
    encoder.endEncoding()
    cmdBuffer.present(drawable)
    cmdBuffer.commit()
  }
}
