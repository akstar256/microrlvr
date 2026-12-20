import MicroRLVRCore
import SwiftUI

struct DesignSystemAuditView: View {
  private let surfaceTokens: [(name: String, color: RGBAColor)] = [
    ("canvasVoid", DesignTokens.Palette.canvasVoid),
    ("instrumentSurface", DesignTokens.Palette.instrumentSurface),
    ("panelGraphite", DesignTokens.Palette.panelGraphite),
    ("controlWell", DesignTokens.Palette.controlWell),
  ]

  private let accentTokens: [(name: String, usage: String, color: RGBAColor)] = [
    ("verifiedTeal", "Verified Pass (r = 1)", DesignTokens.Palette.verifiedTeal),
    ("positiveAmber", "Positive Advantage / Active Gradient", DesignTokens.Palette.positiveAmber),
    ("negativeCrimson", "Negative Advantage / KL Spike / Alert Graphic", DesignTokens.Palette.negativeCrimson),
    ("crimsonText", "Alert Text (AA on elevated graphite)", DesignTokens.Palette.crimsonText),
    ("neutralSlate", "Zero-Advantage Skipped Bar / Neutral Graphic", DesignTokens.Palette.neutralSlate),
    ("slateText", "Neutral Text (AA on elevated graphite)", DesignTokens.Palette.slateText),
  ]

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: DesignTokens.Spacing.lg) {
        VStack(alignment: .leading, spacing: 4) {
          Text("Design Tokens & WCAG AA Audit")
            .font(.system(size: 20, weight: .semibold))
            .foregroundStyle(DesignTokens.Colors.textPrimary)
          Text("Warm obsidian-graphite instrument palette with functional accents only. Contrast ratios are computed live from linear sRGB luminance.")
            .font(DesignTokens.Typography.body)
            .foregroundStyle(DesignTokens.Colors.textSecondary)
        }

        VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
          SectionEyebrow(title: "SURFACE RAMP")
          HStack(spacing: 0) {
            ForEach(Array(surfaceTokens.enumerated()), id: \.offset) { index, token in
              VStack(alignment: .leading, spacing: 6) {
                RoundedRectangle(cornerRadius: DesignTokens.Radii.sm, style: .continuous)
                  .fill(token.color.color)
                  .frame(height: 36)
                  .instrumentHairlineBorder(cornerRadius: DesignTokens.Radii.sm)
                Text(token.name)
                  .font(DesignTokens.Typography.monoLabel)
                  .foregroundStyle(DesignTokens.Colors.textPrimary)
                Text(token.color.hexString)
                  .font(DesignTokens.Typography.monoLabel)
                  .foregroundStyle(DesignTokens.Colors.textTertiary)
              }
              .padding(DesignTokens.Spacing.md)
              .frame(maxWidth: .infinity, alignment: .leading)
              if index < surfaceTokens.count - 1 {
                VerticalHairline()
              }
            }
          }
          .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: DesignTokens.Radii.md, style: .continuous))
          .instrumentHairlineBorder()
        }

        VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
          SectionEyebrow(title: "FUNCTIONAL ACCENT TOKENS")
          VStack(spacing: 0) {
            ForEach(Array(accentTokens.enumerated()), id: \.offset) { index, token in
              HStack(spacing: DesignTokens.Spacing.md) {
                RoundedRectangle(cornerRadius: 3, style: .continuous)
                  .fill(token.color.color)
                  .frame(width: 24, height: 14)
                  .instrumentHairlineBorder(cornerRadius: 3)
                Text(token.name)
                  .font(DesignTokens.Typography.monoBody)
                  .foregroundStyle(DesignTokens.Colors.textPrimary)
                  .frame(width: 140, alignment: .leading)
                Text(token.color.hexString)
                  .font(DesignTokens.Typography.monoLabel)
                  .foregroundStyle(DesignTokens.Colors.textSecondary)
                  .frame(width: 72, alignment: .leading)
                Text(token.usage)
                  .font(DesignTokens.Typography.caption)
                  .foregroundStyle(DesignTokens.Colors.textSecondary)
                Spacer()
              }
              .padding(.horizontal, DesignTokens.Spacing.md)
              .padding(.vertical, 9)
              if index < accentTokens.count - 1 {
                HorizontalHairline()
              }
            }
          }
          .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: DesignTokens.Radii.md, style: .continuous))
          .instrumentHairlineBorder()
        }

        VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
          let failingCount = DesignTokens.textContrastChecks.filter { !$0.passesAA }.count
          HStack {
            SectionEyebrow(title: "WCAG AA CONTRAST MATRIX (\(DesignTokens.textContrastChecks.count) PAIRS)")
            Spacer()
            Text(failingCount == 0 ? "ALL PASS (>= 4.5:1)" : "\(failingCount) FAIL")
              .font(DesignTokens.Typography.monoLabel)
              .foregroundStyle(failingCount == 0 ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.crimsonText)
          }

          VStack(spacing: 0) {
            ForEach(Array(DesignTokens.textContrastChecks.enumerated()), id: \.element.id) { index, check in
              HStack(spacing: DesignTokens.Spacing.md) {
                Text("Aa")
                  .font(DesignTokens.Typography.monoReadout)
                  .foregroundStyle(check.foreground.color)
                  .frame(width: 34, height: 22)
                  .background(check.background.color, in: RoundedRectangle(cornerRadius: 3, style: .continuous))
                  .instrumentHairlineBorder(cornerRadius: 3)

                Text("\(check.foregroundName) on \(check.backgroundName)")
                  .font(DesignTokens.Typography.monoBody)
                  .foregroundStyle(DesignTokens.Colors.textPrimary)

                Spacer()

                Text(String(format: "%.2f:1", check.ratio))
                  .font(DesignTokens.Typography.monoLabel)
                  .monoNumeric()
                  .foregroundStyle(DesignTokens.Colors.textSecondary)

                Text(check.passesAAA ? "AAA" : (check.passesAA ? "AA" : "FAIL"))
                  .font(DesignTokens.Typography.monoLabel)
                  .foregroundStyle(check.passesAA ? DesignTokens.Colors.verifiedTeal : DesignTokens.Colors.crimsonText)
                  .frame(width: 34, alignment: .trailing)
              }
              .padding(.horizontal, DesignTokens.Spacing.md)
              .padding(.vertical, 6)
              if index < DesignTokens.textContrastChecks.count - 1 {
                HorizontalHairline()
              }
            }
          }
          .background(DesignTokens.Colors.instrumentSurface, in: RoundedRectangle(cornerRadius: DesignTokens.Radii.md, style: .continuous))
          .instrumentHairlineBorder()
        }
      }
      .padding(DesignTokens.Spacing.xl)
      .frame(maxWidth: .infinity, alignment: .leading)
    }
    .background(DesignTokens.Colors.canvasVoid)
  }
}
