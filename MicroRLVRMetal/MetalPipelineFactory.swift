import Foundation
import Metal

public enum MetalShaderID: String, CaseIterable, Sendable {
  case rlvrField = "RLVRFieldShader"
  case klDriftRibbon = "KLDriftRibbon"
  case tokenHeat = "TokenHeatShader"

  public var vertexFunction: String {
    switch self {
    case .rlvrField: "rlvr_field_vertex"
    case .klDriftRibbon: "kl_ribbon_vertex"
    case .tokenHeat: "token_heat_vertex"
    }
  }

  public var fragmentFunction: String {
    switch self {
    case .rlvrField: "rlvr_field_fragment"
    case .klDriftRibbon: "kl_ribbon_fragment"
    case .tokenHeat: "token_heat_fragment"
    }
  }
}

public enum MetalPipelineError: LocalizedError, Sendable {
  case deviceUnavailable
  case libraryLoadFailed(String)
  case functionMissing(String)
  case commandQueueFailed
  case textureAllocationFailed

  public var errorDescription: String? {
    switch self {
    case .deviceUnavailable: "No Metal device is available."
    case .libraryLoadFailed(let msg): "Failed to load MicroRLVRMetal default library: \(msg)"
    case .functionMissing(let name): "Metal shader function '\(name)' was not found in default.metallib."
    case .commandQueueFailed: "Failed to create Metal command queue."
    case .textureAllocationFailed: "Failed to allocate offscreen Metal texture."
    }
  }
}

private final class MetalBundleToken {}

public enum MetalPipelineFactory {
  public static func loadLibrary(device: any MTLDevice) throws -> any MTLLibrary {
    let bundle = Bundle(for: MetalBundleToken.self)
    do {
      return try device.makeDefaultLibrary(bundle: bundle)
    } catch {
      throw MetalPipelineError.libraryLoadFailed(error.localizedDescription)
    }
  }

  public static func makePipeline(
    device: any MTLDevice,
    shader: MetalShaderID,
    pixelFormat: MTLPixelFormat = .bgra8Unorm
  ) throws -> any MTLRenderPipelineState {
    let library = try loadLibrary(device: device)
    guard let vertexFn = library.makeFunction(name: shader.vertexFunction) else {
      throw MetalPipelineError.functionMissing(shader.vertexFunction)
    }
    guard let fragmentFn = library.makeFunction(name: shader.fragmentFunction) else {
      throw MetalPipelineError.functionMissing(shader.fragmentFunction)
    }

    let descriptor = MTLRenderPipelineDescriptor()
    descriptor.label = shader.rawValue
    descriptor.vertexFunction = vertexFn
    descriptor.fragmentFunction = fragmentFn
    descriptor.colorAttachments[0].pixelFormat = pixelFormat
    return try device.makeRenderPipelineState(descriptor: descriptor)
  }

  /// Encodes and waits for a real offscreen GPU render pass for the given shader to verify compilation and runtime execution.
  public static func verifyOffscreenRenderPass(shader: MetalShaderID, size: Int = 64) throws -> Bool {
    guard let device = MetalCapabilities.sharedDevice else {
      throw MetalPipelineError.deviceUnavailable
    }
    guard let queue = device.makeCommandQueue() else {
      throw MetalPipelineError.commandQueueFailed
    }
    let pipeline = try makePipeline(device: device, shader: shader, pixelFormat: .bgra8Unorm)

    let texDesc = MTLTextureDescriptor.texture2DDescriptor(
      pixelFormat: .bgra8Unorm,
      width: size,
      height: size,
      mipmapped: false
    )
    texDesc.usage = [.renderTarget, .shaderRead]
    texDesc.storageMode = .shared
    guard let texture = device.makeTexture(descriptor: texDesc) else {
      throw MetalPipelineError.textureAllocationFailed
    }

    let passDesc = MTLRenderPassDescriptor()
    passDesc.colorAttachments[0].texture = texture
    passDesc.colorAttachments[0].loadAction = .clear
    passDesc.colorAttachments[0].storeAction = .store
    passDesc.colorAttachments[0].clearColor = MTLClearColor(red: 0.067, green: 0.071, blue: 0.078, alpha: 1.0)

    guard let cmdBuffer = queue.makeCommandBuffer(),
          let encoder = cmdBuffer.makeRenderCommandEncoder(descriptor: passDesc) else {
      throw MetalPipelineError.commandQueueFailed
    }

    encoder.setRenderPipelineState(pipeline)

    switch shader {
    case .rlvrField:
      var uniforms = RLVRFieldUniforms(
        viewportSize: SIMD2<Float>(Float(size), Float(size)),
        time: 0.5,
        barCount: 2,
        maxTokenCount: 128,
        hoveredIndex: -1,
        selectedIndex: 0,
        zeroVariance: 0
      )
      var bars = [
        RLVRFieldBarData(advantage: 0.75, reward: 1.0, tokenFraction: 0.6, passed: 1.0, meanEntropy: 0.9, rowIndex: 0),
        RLVRFieldBarData(advantage: -0.25, reward: 0.0, tokenFraction: 0.8, passed: 0.0, meanEntropy: 1.4, rowIndex: 1),
      ]
      var bins = [Float](repeating: 0.8, count: 128)
      encoder.setFragmentBytes(&uniforms, length: MemoryLayout<RLVRFieldUniforms>.stride, index: 0)
      encoder.setFragmentBytes(&bars, length: MemoryLayout<RLVRFieldBarData>.stride * bars.count, index: 1)
      encoder.setFragmentBytes(&bins, length: MemoryLayout<Float>.stride * bins.count, index: 2)

    case .klDriftRibbon:
      var uniforms = KLDriftUniforms(
        viewportSize: SIMD2<Float>(Float(size), Float(size)),
        pointCount: 3,
        maxKL: 0.2,
        maxEntropy: 2.0,
        hoverX: 0.5
      )
      var pts = [
        KLDriftPointData(kl: 0.01, entropy: 1.2, clipFraction: 0.02, alertFlags: 0),
        KLDriftPointData(kl: 0.04, entropy: 1.0, clipFraction: 0.05, alertFlags: 0),
        KLDriftPointData(kl: 0.16, entropy: 0.4, clipFraction: 0.12, alertFlags: 3),
      ]
      encoder.setFragmentBytes(&uniforms, length: MemoryLayout<KLDriftUniforms>.stride, index: 0)
      encoder.setFragmentBytes(&pts, length: MemoryLayout<KLDriftPointData>.stride * pts.count, index: 1)

    case .tokenHeat:
      var uniforms = TokenHeatUniforms(
        viewportSize: SIMD2<Float>(Float(size), Float(size)),
        tokenCount: 4,
        hoveredIndex: 1,
        selectedIndex: 2,
        maxEntropy: 2.0,
        maxAbsAdvantage: 1.0
      )
      var toks = [
        TokenHeatData(advantage: 0.6, entropy: 0.7, logprob: -0.2, isTransition: 1.0),
        TokenHeatData(advantage: 0.6, entropy: 1.1, logprob: -0.8, isTransition: 0.0),
        TokenHeatData(advantage: -0.4, entropy: 1.5, logprob: -1.6, isTransition: 0.0),
        TokenHeatData(advantage: 0.6, entropy: 0.4, logprob: -0.1, isTransition: 1.0),
      ]
      encoder.setFragmentBytes(&uniforms, length: MemoryLayout<TokenHeatUniforms>.stride, index: 0)
      encoder.setFragmentBytes(&toks, length: MemoryLayout<TokenHeatData>.stride * toks.count, index: 1)
    }

    encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
    encoder.endEncoding()
    cmdBuffer.commit()
    cmdBuffer.waitUntilCompleted()

    return cmdBuffer.status == .completed && cmdBuffer.error == nil
  }
}
