import Metal
import MicroRLVRMetal
import Testing

struct MetalShaderPipelineTests {
  @Test(arguments: MetalShaderID.allCases)
  func `Compiles pipeline state and executes offscreen render pass`(shader: MetalShaderID) throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let pipeline = try MetalPipelineFactory.makePipeline(device: device, shader: shader)
    #expect(pipeline.label == shader.rawValue)

    let succeeded = try MetalPipelineFactory.verifyOffscreenRenderPass(shader: shader, size: 64)
    #expect(succeeded)
  }
}
