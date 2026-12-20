import SwiftUI

public struct RGBAColor: Equatable, Sendable {
  public let red: Double
  public let green: Double
  public let blue: Double
  public let alpha: Double

  public init(hex: UInt32, alpha: Double = 1.0) {
    self.red = Double((hex >> 16) & 0xFF) / 255.0
    self.green = Double((hex >> 8) & 0xFF) / 255.0
    self.blue = Double(hex & 0xFF) / 255.0
    self.alpha = alpha
  }

  public init(red: Double, green: Double, blue: Double, alpha: Double = 1.0) {
    self.red = red
    self.green = green
    self.blue = blue
    self.alpha = alpha
  }

  public var color: Color {
    Color(.sRGB, red: red, green: green, blue: blue, opacity: alpha)
  }

  public var hexString: String {
    let r = Int((red * 255.0).rounded())
    let g = Int((green * 255.0).rounded())
    let b = Int((blue * 255.0).rounded())
    return String(format: "#%02X%02X%02X", r, g, b)
  }

  public var relativeLuminance: Double {
    func linearize(_ channel: Double) -> Double {
      if channel <= 0.04045 {
        return channel / 12.92
      }
      return pow((channel + 0.055) / 1.055, 2.4)
    }
    return 0.2126 * linearize(red) + 0.7152 * linearize(green) + 0.0722 * linearize(blue)
  }

  public func contrastRatio(against other: RGBAColor) -> Double {
    let l1 = max(relativeLuminance, other.relativeLuminance)
    let l2 = min(relativeLuminance, other.relativeLuminance)
    return (l1 + 0.05) / (l2 + 0.05)
  }
}

public enum DesignTokens {
  public enum Palette {
    // Warm obsidian-graphite surfaces (Braun instrument aesthetic; zero purple/indigo cast)
    public static let canvasVoid = RGBAColor(hex: 0x111214)
    public static let instrumentSurface = RGBAColor(hex: 0x17181B)
    public static let panelGraphite = RGBAColor(hex: 0x1E2024)
    public static let controlWell = RGBAColor(hex: 0x25282D)
    public static let controlWellHover = RGBAColor(hex: 0x2D3137)

    // Crisp 1px hairlines (matte, non-glowing)
    public static let hairline = RGBAColor(hex: 0xFFFFFF, alpha: 0.07)
    public static let hairlineStrong = RGBAColor(hex: 0xFFFFFF, alpha: 0.11)

    // High-contrast warm neutral text hierarchy (>= 4.5:1 across all graphite surfaces)
    public static let textPrimary = RGBAColor(hex: 0xECEAE4)
    public static let textSecondary = RGBAColor(hex: 0xABA8A0)
    public static let textTertiary = RGBAColor(hex: 0x96938B)

    // Functional signal accents ONLY
    public static let verifiedTeal = RGBAColor(hex: 0x2DD4BF)
    public static let positiveAmber = RGBAColor(hex: 0xF59E0B)
    public static let negativeCrimson = RGBAColor(hex: 0xEF4444)
    public static let neutralSlate = RGBAColor(hex: 0x64748B)

    // WCAG AA legible text tints paired with crimson/slate indicators on elevated panels
    public static let crimsonText = RGBAColor(hex: 0xF87171)
    public static let slateText = RGBAColor(hex: 0x94A3B8)

    // Dark ink used on solid teal/amber fills
    public static let inkOnSignal = RGBAColor(hex: 0x0E0F11)
  }

  public enum Colors {
    public static let canvasVoid = Palette.canvasVoid.color
    public static let instrumentSurface = Palette.instrumentSurface.color
    public static let panelGraphite = Palette.panelGraphite.color
    public static let controlWell = Palette.controlWell.color
    public static let controlWellHover = Palette.controlWellHover.color

    public static let hairline = Palette.hairline.color
    public static let hairlineStrong = Palette.hairlineStrong.color

    public static let textPrimary = Palette.textPrimary.color
    public static let textSecondary = Palette.textSecondary.color
    public static let textTertiary = Palette.textTertiary.color

    public static let verifiedTeal = Palette.verifiedTeal.color
    public static let positiveAmber = Palette.positiveAmber.color
    public static let negativeCrimson = Palette.negativeCrimson.color
    public static let neutralSlate = Palette.neutralSlate.color

    public static let crimsonText = Palette.crimsonText.color
    public static let slateText = Palette.slateText.color
    public static let inkOnSignal = Palette.inkOnSignal.color
  }

  public enum Typography {
    public static let sectionHeader = Font.system(size: 11, weight: .semibold)
    public static let panelTitle = Font.system(size: 13, weight: .semibold)
    public static let instrumentTitle = Font.system(size: 18, weight: .semibold)
    public static let body = Font.system(size: 13, weight: .regular)
    public static let caption = Font.system(size: 11, weight: .regular)

    public static let monoLabel = Font.system(size: 11, weight: .medium, design: .monospaced)
    public static let monoBody = Font.system(size: 12, weight: .regular, design: .monospaced)
    public static let monoReadout = Font.system(size: 13, weight: .semibold, design: .monospaced)
    public static let monoMetric = Font.system(size: 16, weight: .semibold, design: .monospaced)
  }

  public enum Spacing {
    public static let xs: CGFloat = 4
    public static let sm: CGFloat = 8
    public static let md: CGFloat = 12
    public static let lg: CGFloat = 16
    public static let xl: CGFloat = 24
  }

  public enum Radii {
    public static let sm: CGFloat = 4
    public static let md: CGFloat = 6
    public static let lg: CGFloat = 8
  }

  public enum Motion {
    public static let crispSpring = Animation.spring(duration: 0.32, bounce: 0.08)
  }

  public struct ContrastCheck: Identifiable, Equatable, Sendable {
    public let id: String
    public let foregroundName: String
    public let backgroundName: String
    public let foreground: RGBAColor
    public let background: RGBAColor
    public let ratio: Double

    public var passesAA: Bool {
      ratio >= 4.5
    }

    public var passesAAA: Bool {
      ratio >= 7.0
    }
  }

  public static let textContrastChecks: [ContrastCheck] = {
    let backgrounds: [(String, RGBAColor)] = [
      ("canvasVoid", Palette.canvasVoid),
      ("instrumentSurface", Palette.instrumentSurface),
      ("panelGraphite", Palette.panelGraphite),
      ("controlWell", Palette.controlWell),
    ]
    let foregrounds: [(String, RGBAColor)] = [
      ("textPrimary", Palette.textPrimary),
      ("textSecondary", Palette.textSecondary),
      ("textTertiary", Palette.textTertiary),
      ("verifiedTeal", Palette.verifiedTeal),
      ("positiveAmber", Palette.positiveAmber),
      ("crimsonText", Palette.crimsonText),
      ("slateText", Palette.slateText),
    ]

    var checks: [ContrastCheck] = []
    for fg in foregrounds {
      for bg in backgrounds {
        checks.append(
          ContrastCheck(
            id: "\(fg.0)-on-\(bg.0)",
            foregroundName: fg.0,
            backgroundName: bg.0,
            foreground: fg.1,
            background: bg.1,
            ratio: fg.1.contrastRatio(against: bg.1)
          )
        )
      }
    }
    return checks
  }()
}

public extension View {
  func monoNumeric() -> some View {
    self.monospacedDigit()
  }

  func instrumentHairlineBorder(cornerRadius: CGFloat = DesignTokens.Radii.md) -> some View {
    self.overlay {
      RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        .strokeBorder(DesignTokens.Colors.hairline, lineWidth: 1)
    }
  }
}
