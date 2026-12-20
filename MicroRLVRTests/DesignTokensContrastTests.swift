import MicroRLVRCore
import MicroRLVRMetal
import Testing

struct DesignTokensContrastTests {
  @Test func `All text-on-surface token pairs satisfy WCAG AA contrast`() {
    #expect(!DesignTokens.textContrastChecks.isEmpty)
    for check in DesignTokens.textContrastChecks {
      #expect(
        check.passesAA,
        "Expected \(check.foregroundName) on \(check.backgroundName) >= 4.5:1, got \(String(format: "%.2f", check.ratio)):1"
      )
    }
  }

  @Test func `Functional accent hex values match specification`() {
    #expect(DesignTokens.Palette.verifiedTeal.hexString == "#2DD4BF")
    #expect(DesignTokens.Palette.positiveAmber.hexString == "#F59E0B")
    #expect(DesignTokens.Palette.negativeCrimson.hexString == "#EF4444")
    #expect(DesignTokens.Palette.neutralSlate.hexString == "#64748B")
  }

  @Test func `Metal capabilities probe detects unified memory GPU`() {
    let summary = MetalCapabilities.probe()
    #expect(summary.isAvailable)
    #expect(summary.hasUnifiedMemory)
    #expect(summary.recommendedMaxWorkingSetBytes > 0)
    #expect(summary.maxBufferLengthBytes > 0)
  }
}
