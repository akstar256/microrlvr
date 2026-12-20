import AppKit
import MetalKit
import SwiftUI

public final class InteractiveMTKView: MTKView {
  public var onPointerMove: ((CGPoint?) -> Void)?
  public var onPointerDown: ((CGPoint) -> Void)?

  private var trackingArea: NSTrackingArea?

  public override func updateTrackingAreas() {
    super.updateTrackingAreas()
    if let trackingArea {
      removeTrackingArea(trackingArea)
    }
    let area = NSTrackingArea(
      rect: bounds,
      options: [.activeInKeyWindow, .mouseMoved, .mouseEnteredAndExited, .inVisibleRect],
      owner: self,
      userInfo: nil
    )
    addTrackingArea(area)
    trackingArea = area
  }

  public override func mouseMoved(with event: NSEvent) {
    let pt = convert(event.locationInWindow, from: nil)
    onPointerMove?(normalizedPoint(from: pt))
  }

  public override func mouseExited(with event: NSEvent) {
    onPointerMove?(nil)
  }

  public override func mouseDown(with event: NSEvent) {
    let pt = convert(event.locationInWindow, from: nil)
    onPointerDown?(normalizedPoint(from: pt))
  }

  public override func mouseDragged(with event: NSEvent) {
    let pt = convert(event.locationInWindow, from: nil)
    onPointerMove?(normalizedPoint(from: pt))
  }

  private func normalizedPoint(from viewPoint: NSPoint) -> CGPoint {
    let w = max(1, bounds.width)
    let h = max(1, bounds.height)
    let x = min(1, max(0, viewPoint.x / w))
    // Flip Y so 0 is top, matching shader UV space.
    let y = min(1, max(0, 1.0 - (viewPoint.y / h)))
    return CGPoint(x: x, y: y)
  }
}

public protocol MetalRingRenderer: MTKViewDelegate {
  func handlePointerMove(_ normalizedUV: CGPoint?)
  func handlePointerClick(_ normalizedUV: CGPoint)
}

public struct MetalSurfaceView<Coordinator: MetalRingRenderer>: NSViewRepresentable {
  public let preferredFPS: Int
  public let makeCoordinatorBlock: (any MTLDevice) -> Coordinator
  public let updateCoordinatorBlock: (Coordinator) -> Void

  public init(
    preferredFPS: Int = 120,
    makeCoordinator: @escaping (any MTLDevice) -> Coordinator,
    updateCoordinator: @escaping (Coordinator) -> Void
  ) {
    self.preferredFPS = preferredFPS
    self.makeCoordinatorBlock = makeCoordinator
    self.updateCoordinatorBlock = updateCoordinator
  }

  public func makeCoordinator() -> Holder {
    Holder()
  }

  public func makeNSView(context: Context) -> InteractiveMTKView {
    let view = InteractiveMTKView(frame: .zero, device: MTLCreateSystemDefaultDevice())
    view.preferredFramesPerSecond = preferredFPS
    view.colorPixelFormat = .bgra8Unorm
    view.clearColor = MTLClearColor(red: 0.0667, green: 0.0706, blue: 0.0784, alpha: 1.0)
    view.framebufferOnly = true
    view.isPaused = false
    view.enableSetNeedsDisplay = false

    if let device = view.device {
      let renderer = makeCoordinatorBlock(device)
      context.coordinator.renderer = renderer
      view.delegate = renderer
      view.onPointerMove = { [weak renderer] uv in
        renderer?.handlePointerMove(uv)
      }
      view.onPointerDown = { [weak renderer] uv in
        renderer?.handlePointerClick(uv)
      }
      updateCoordinatorBlock(renderer)
    }
    return view
  }

  public func updateNSView(_ nsView: InteractiveMTKView, context: Context) {
    if let renderer = context.coordinator.renderer {
      updateCoordinatorBlock(renderer)
    }
  }

  public final class Holder {
    var renderer: Coordinator?
  }
}
