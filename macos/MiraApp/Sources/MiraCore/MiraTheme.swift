#if canImport(AppKit)
import AppKit
#endif
import SwiftUI

/// Canonical Lumen Editorial 2.0 single-source design tokens matching `docs/brand/tokens.json`
/// and `web/styles.css` bit-for-bit across `MiraApp`, `MiraAppKit`, and `MiraWidgets`.
public enum MiraTokens {
    public enum Light {
        public static let sidebarBg: UInt32 = 0xF5F2ED
        public static let canvasBg: UInt32 = 0xFAF8F5
        public static let surfaceBg: UInt32 = 0xFFFFFF
        public static let wellBg: UInt32 = 0xF1EEE8
        public static let amber: UInt32 = 0xB46A1A
        public static let ctaBg: UInt32 = 0x9E5A0E
        public static let amberSoftAlpha: Double = 0.12
        public static let green: UInt32 = 0x227641
        public static let greenSoftAlpha: Double = 0.12
        public static let red: UInt32 = 0xB8322A
        public static let redSoftAlpha: Double = 0.12
        public static let textPrimary: UInt32 = 0x1C1917
        public static let textSecondary: UInt32 = 0x524E49
        public static let textTertiary: UInt32 = 0x6B655F
    }

    public enum Dark {
        public static let sidebarBg: UInt32 = 0x161618
        public static let canvasBg: UInt32 = 0x1C1C1F
        public static let surfaceBg: UInt32 = 0x232327
        public static let wellBg: UInt32 = 0x2B2B30
        public static let amber: UInt32 = 0xE09843
        public static let ctaBg: UInt32 = 0xA85E10
        public static let amberSoftAlpha: Double = 0.16
        public static let green: UInt32 = 0x52C47B
        public static let greenSoftAlpha: Double = 0.16
        public static let red: UInt32 = 0xEA6A60
        public static let redSoftAlpha: Double = 0.16
        public static let textPrimary: UInt32 = 0xF4F4F6
        public static let textSecondary: UInt32 = 0xB4B4BF
        public static let textTertiary: UInt32 = 0x92929D
    }
}

/// Lumen Editorial 2.0 Warm-Paper Light & Warm-Charcoal Dark palette shared by `MiraApp` and `MiraWidgets`.
public struct MiraPalette: Sendable {
    public let scheme: ColorScheme

    public init(scheme: ColorScheme) {
        self.scheme = scheme
    }

    public var isDark: Bool { scheme == .dark }

    public var sidebarBg: Color {
        Color(hex: isDark ? MiraTokens.Dark.sidebarBg : MiraTokens.Light.sidebarBg)
    }

    public var canvasBg: Color {
        Color(hex: isDark ? MiraTokens.Dark.canvasBg : MiraTokens.Light.canvasBg)
    }

    public var surfaceBg: Color {
        Color(hex: isDark ? MiraTokens.Dark.surfaceBg : MiraTokens.Light.surfaceBg)
    }

    public var surfaceBorder: Color {
        isDark
            ? Color.white.opacity(0.085)
            : Color(hex: MiraTokens.Light.textPrimary, opacity: 0.085)
    }

    public var wellBg: Color {
        Color(hex: isDark ? MiraTokens.Dark.wellBg : MiraTokens.Light.wellBg)
    }

    public var hairline: Color {
        isDark
            ? Color.white.opacity(0.08)
            : Color(hex: MiraTokens.Light.textPrimary, opacity: 0.075)
    }

    public var amber: Color {
        Color(hex: isDark ? MiraTokens.Dark.amber : MiraTokens.Light.amber)
    }

    public var amberSoft: Color {
        Color(
            hex: isDark ? MiraTokens.Dark.amber : MiraTokens.Light.amber,
            opacity: isDark ? MiraTokens.Dark.amberSoftAlpha : MiraTokens.Light.amberSoftAlpha
        )
    }

    public var ctaBg: Color {
        Color(hex: isDark ? MiraTokens.Dark.ctaBg : MiraTokens.Light.ctaBg)
    }

    public var green: Color {
        Color(hex: isDark ? MiraTokens.Dark.green : MiraTokens.Light.green)
    }

    public var greenSoft: Color {
        Color(
            hex: isDark ? MiraTokens.Dark.green : MiraTokens.Light.green,
            opacity: isDark ? MiraTokens.Dark.greenSoftAlpha : MiraTokens.Light.greenSoftAlpha
        )
    }

    public var red: Color {
        Color(hex: isDark ? MiraTokens.Dark.red : MiraTokens.Light.red)
    }

    public var redSoft: Color {
        Color(
            hex: isDark ? MiraTokens.Dark.red : MiraTokens.Light.red,
            opacity: isDark ? MiraTokens.Dark.redSoftAlpha : MiraTokens.Light.redSoftAlpha
        )
    }

    public var inkPrimary: Color {
        Color(hex: isDark ? MiraTokens.Dark.textPrimary : MiraTokens.Light.textPrimary)
    }

    public var inkSecondary: Color {
        Color(hex: isDark ? MiraTokens.Dark.textSecondary : MiraTokens.Light.textSecondary)
    }

    public var inkTertiary: Color {
        Color(hex: isDark ? MiraTokens.Dark.textTertiary : MiraTokens.Light.textTertiary)
    }

    #if canImport(AppKit)
    public static func dynamicWindowNSColor() -> NSColor {
        NSColor(name: NSColor.Name("MiraCanvasBg")) { appearance in
            let isDark = appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            return NSColor(miraHex: isDark ? MiraTokens.Dark.canvasBg : MiraTokens.Light.canvasBg)
        }
    }

    public static func dynamicSidebarNSColor() -> NSColor {
        NSColor(name: NSColor.Name("MiraSidebarBg")) { appearance in
            let isDark = appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            return NSColor(miraHex: isDark ? MiraTokens.Dark.sidebarBg : MiraTokens.Light.sidebarBg)
        }
    }
    #endif
}

public extension Color {
    init(hex: UInt32, opacity: Double = 1.0) {
        let r = Double((hex >> 16) & 0xFF) / 255.0
        let g = Double((hex >> 8) & 0xFF) / 255.0
        let b = Double(hex & 0xFF) / 255.0
        self.init(.sRGB, red: r, green: g, blue: b, opacity: opacity)
    }
}

#if canImport(AppKit)
public extension NSColor {
    convenience init(miraHex hex: UInt32, alpha: CGFloat = 1.0) {
        let r = CGFloat((hex >> 16) & 0xFF) / 255.0
        let g = CGFloat((hex >> 8) & 0xFF) / 255.0
        let b = CGFloat(hex & 0xFF) / 255.0
        self.init(srgbRed: r, green: g, blue: b, alpha: alpha)
    }
}
#endif

/// Crisp vector renderer for Mira's Concept A 16-facet origami star emblem
/// matching `docs/brand/mira-logo.svg` at any resolution.
public struct MiraEmblemView: View {
    public var size: CGFloat

    public init(size: CGFloat = 24) {
        self.size = size
    }

    private struct Facet: Sendable {
        let points: [(CGFloat, CGFloat)]
        let hex: UInt32
    }

    // Coordinates normalized from the 1024x1024 master SVG (`docs/brand/mira-logo.svg`)
    private static let facets: [Facet] = [
        Facet(points: [(512, 194), (596, 428), (510.2, 512)], hex: 0xDF953C),
        Facet(points: [(512, 194), (512, 512), (428, 428)], hex: 0xFFD482),
        Facet(points: [(194, 512), (512, 510.2), (428, 596)], hex: 0xCC802B),
        Facet(points: [(194, 512), (428, 428), (512, 512)], hex: 0xF5B95B),
        Facet(points: [(830, 512), (596, 596), (512, 510.2)], hex: 0x9B5315),
        Facet(points: [(830, 512), (512, 512), (596, 428)], hex: 0xC47B29),
        Facet(points: [(512, 830), (510.2, 512), (596, 596)], hex: 0x824210),
        Facet(points: [(512, 830), (428, 596), (512, 512)], hex: 0xB0641C),
        Facet(points: [(512, 512), (512, 680), (596, 596)], hex: 0x934C13),
        Facet(points: [(512, 512), (596, 596), (680, 512)], hex: 0xAC601A),
        Facet(points: [(512, 512), (428, 596), (512, 680)], hex: 0xC47826),
        Facet(points: [(512, 512), (344, 512), (428, 596)], hex: 0xE59E44),
        Facet(points: [(512, 512), (680, 512), (596, 428)], hex: 0xD48932),
        Facet(points: [(512, 512), (596, 428), (512, 344)], hex: 0xF0AE52),
        Facet(points: [(512, 512), (428, 428), (344, 512)], hex: 0xFFCE74),
        Facet(points: [(512, 512), (512, 344), (428, 428)], hex: 0xFFE4A3),
    ]

    public var body: some View {
        Canvas { context, canvasSize in
            let side = min(canvasSize.width, canvasSize.height)
            let rect = CGRect(x: 0, y: 0, width: side, height: side)
            let squircle = Path(roundedRect: rect, cornerRadius: side * 0.225, style: .continuous)
            context.fill(squircle, with: .color(Color(hex: 0x231206)))

            let origin: CGFloat = 100
            let span: CGFloat = 824
            let scale = side / span

            for facet in Self.facets {
                var path = Path()
                for (index, pt) in facet.points.enumerated() {
                    let mapped = CGPoint(x: (pt.0 - origin) * scale, y: (pt.1 - origin) * scale)
                    if index == 0 {
                        path.move(to: mapped)
                    } else {
                        path.addLine(to: mapped)
                    }
                }
                path.closeSubpath()
                context.fill(path, with: .color(Color(hex: facet.hex)))
            }
        }
        .frame(width: size, height: size)
        .accessibilityLabel("Mira")
    }
}

/// Capsule progress bar shared across `MiraAppKit` and `MiraWidgets`.
public struct MiraProgressBar: View {
    public let ratio: Double
    public let tint: Color
    public let track: Color
    public var height: CGFloat

    public init(ratio: Double, tint: Color, track: Color, height: CGFloat = 5) {
        self.ratio = ratio
        self.tint = tint
        self.track = track
        self.height = height
    }

    public var body: some View {
        GeometryReader { proxy in
            let clamped = min(max(ratio, 0), 1)
            ZStack(alignment: .leading) {
                Capsule().fill(track)
                Capsule()
                    .fill(tint)
                    .frame(width: max(clamped > 0 ? height : 0, proxy.size.width * clamped))
            }
        }
        .frame(height: height)
    }
}

/// Circular utilization gauge shared by desktop widgets and status panels.
public struct MiraRingGauge: View {
    public let ratio: Double
    public let tint: Color
    public let track: Color
    public var lineWidth: CGFloat

    public init(ratio: Double, tint: Color, track: Color, lineWidth: CGFloat = 6.5) {
        self.ratio = ratio
        self.tint = tint
        self.track = track
        self.lineWidth = lineWidth
    }

    public var body: some View {
        let clamped = min(max(ratio, 0), 1)
        ZStack {
            Circle()
                .stroke(track, lineWidth: lineWidth)
            Circle()
                .trim(from: 0, to: clamped)
                .stroke(tint, style: StrokeStyle(lineWidth: lineWidth, lineCap: .round))
                .rotationEffect(.degrees(-90))
        }
    }
}

#if canImport(AppKit)
/// Loads `MenuBarIcon.png` & `MenuBarIcon@2x.png` as a crisp 18pt macOS template `NSImage`,
/// falling back to a programmatic vector rendering of `docs/brand/mira-menubar-template.svg`.
@MainActor
public enum MenuBarIconLoader {
    public static func templateImage() -> NSImage {
        if let bundleImg = loadBundledTemplate() {
            return bundleImg
        }
        return drawFallbackTemplate()
    }

    private static func loadBundledTemplate() -> NSImage? {
        guard let resURL = Bundle.main.resourceURL else { return nil }
        let url1x = resURL.appendingPathComponent("MenuBarIcon.png")
        let url2x = resURL.appendingPathComponent("MenuBarIcon@2x.png")

        let image = NSImage(size: NSSize(width: 18, height: 18))
        var loadedAny = false

        if let data2x = try? Data(contentsOf: url2x),
           let rep2x = NSBitmapImageRep(data: data2x) {
            rep2x.size = NSSize(width: 18, height: 18)
            image.addRepresentation(rep2x)
            loadedAny = true
        }
        if let data1x = try? Data(contentsOf: url1x),
           let rep1x = NSBitmapImageRep(data: data1x) {
            rep1x.size = NSSize(width: 18, height: 18)
            image.addRepresentation(rep1x)
            loadedAny = true
        }

        guard loadedAny else { return nil }
        image.isTemplate = true
        return image
    }

    private static func drawFallbackTemplate() -> NSImage {
        let image = NSImage(size: NSSize(width: 18, height: 18), flipped: true) { _ in
            let path = NSBezierPath()
            path.windingRule = .evenOdd

            // Outer 4-point Concept A star (matches `docs/brand/mira-menubar-template.svg`)
            path.move(to: NSPoint(x: 9, y: 1))
            path.line(to: NSPoint(x: 11.45, y: 6.55))
            path.line(to: NSPoint(x: 17, y: 9))
            path.line(to: NSPoint(x: 11.45, y: 11.45))
            path.line(to: NSPoint(x: 9, y: 17))
            path.line(to: NSPoint(x: 6.55, y: 11.45))
            path.line(to: NSPoint(x: 1, y: 9))
            path.line(to: NSPoint(x: 6.55, y: 6.55))
            path.close()

            // Inner diamond cutout
            path.move(to: NSPoint(x: 9, y: 6.65))
            path.line(to: NSPoint(x: 11.35, y: 9))
            path.line(to: NSPoint(x: 9, y: 11.35))
            path.line(to: NSPoint(x: 6.65, y: 9))
            path.close()

            NSColor.black.setFill()
            path.fill()
            return true
        }
        image.isTemplate = true
        return image
    }
}
#endif
