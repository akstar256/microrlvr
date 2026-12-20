import AppKit
import SwiftUI

struct GraphiteMaterialView: NSViewRepresentable {
  let material: NSVisualEffectView.Material
  let blendingMode: NSVisualEffectView.BlendingMode

  init(
    material: NSVisualEffectView.Material = .sidebar,
    blendingMode: NSVisualEffectView.BlendingMode = .behindWindow
  ) {
    self.material = material
    self.blendingMode = blendingMode
  }

  func makeNSView(context: Context) -> NSVisualEffectView {
    let view = NSVisualEffectView()
    view.material = material
    view.blendingMode = blendingMode
    view.state = .active
    view.appearance = NSAppearance(named: .darkAqua)
    return view
  }

  func updateNSView(_ nsView: NSVisualEffectView, context: Context) {
    nsView.material = material
    nsView.blendingMode = blendingMode
  }
}
