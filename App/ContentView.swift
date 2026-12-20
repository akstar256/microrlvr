import MicroRLVRCore
import SwiftUI

struct ContentView: View {
  @State private var document = MicroRLVRExperimentDocument()

  var body: some View {
    LabChromeView(document: document)
  }
}
