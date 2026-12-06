import AppKit
import SwiftUI

/// Lumen Editorial Warm-Paper Light & Warm-Dark color tokens matching `web/styles.css`.
struct MiraPalette {
    let scheme: ColorScheme

    var sidebarBg: Color {
        scheme == .dark ? Color(hex: 0x161618) : Color(hex: 0xF5F2ED)
    }

    var canvasBg: Color {
        scheme == .dark ? Color(hex: 0x1C1C1F) : Color(hex: 0xFAF8F5)
    }

    var surfaceBg: Color {
        scheme == .dark ? Color(hex: 0x232327) : Color(hex: 0xFFFFFF)
    }

    var surfaceBorder: Color {
        scheme == .dark ? Color.white.opacity(0.085) : Color(hex: 0x1C1917).opacity(0.085)
    }

    var wellBg: Color {
        scheme == .dark ? Color(hex: 0x2A2A2F) : Color(hex: 0xF1EEE8)
    }

    var hairline: Color {
        scheme == .dark ? Color.white.opacity(0.08) : Color(hex: 0x1C1917).opacity(0.075)
    }

    var amber: Color {
        scheme == .dark ? Color(hex: 0xE09843) : Color(hex: 0xC47B29)
    }

    var amberSoft: Color {
        scheme == .dark ? Color(hex: 0xE09843).opacity(0.17) : Color(hex: 0xC47B29).opacity(0.13)
    }

    var ctaBg: Color {
        scheme == .dark ? Color(hex: 0xBE6C14) : Color(hex: 0xC47619)
    }

    var green: Color {
        scheme == .dark ? Color(hex: 0x52C47B) : Color(hex: 0x2D8A4E)
    }

    var greenSoft: Color {
        scheme == .dark ? Color(hex: 0x52C47B).opacity(0.16) : Color(hex: 0x2D8A4E).opacity(0.12)
    }

    var red: Color {
        scheme == .dark ? Color(hex: 0xEA6A60) : Color(hex: 0xC93B32)
    }

    var redSoft: Color {
        scheme == .dark ? Color(hex: 0xEA6A60).opacity(0.16) : Color(hex: 0xC93B32).opacity(0.12)
    }

    var inkPrimary: Color {
        scheme == .dark ? Color(hex: 0xF4F4F6) : Color(hex: 0x1C1917)
    }

    var inkSecondary: Color {
        scheme == .dark ? Color(hex: 0xA9A9B4) : Color(hex: 0x57534E)
    }

    var inkTertiary: Color {
        scheme == .dark ? Color(hex: 0x7B7B86) : Color(hex: 0x87817B)
    }

    static func dynamicWindowNSColor() -> NSColor {
        NSColor(name: NSColor.Name("MiraCanvasBg")) { appearance in
            let isDark = appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            return isDark
                ? NSColor(srgbRed: 0x1B / 255.0, green: 0x1B / 255.0, blue: 0x1E / 255.0, alpha: 1)
                : NSColor(srgbRed: 0xFA / 255.0, green: 0xF8 / 255.0, blue: 0xF5 / 255.0, alpha: 1)
        }
    }

    static func dynamicSidebarNSColor() -> NSColor {
        NSColor(name: NSColor.Name("MiraSidebarBg")) { appearance in
            let isDark = appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            return isDark
                ? NSColor(srgbRed: 0x16 / 255.0, green: 0x16 / 255.0, blue: 0x18 / 255.0, alpha: 1)
                : NSColor(srgbRed: 0xF5 / 255.0, green: 0xF2 / 255.0, blue: 0xED / 255.0, alpha: 1)
        }
    }
}

extension Color {
    init(hex: UInt32, opacity: Double = 1.0) {
        let r = Double((hex >> 16) & 0xFF) / 255.0
        let g = Double((hex >> 8) & 0xFF) / 255.0
        let b = Double(hex & 0xFF) / 255.0
        self.init(.sRGB, red: r, green: g, blue: b, opacity: opacity)
    }
}

/// Crisp vector renderer for Mira's Concept A 16-facet origami star emblem
/// matching `docs/brand/mira-logo.svg` at any resolution.
struct MiraEmblemView: View {
    var size: CGFloat = 24

    private struct Facet {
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

    var body: some View {
        Canvas { context, canvasSize in
            let side = min(canvasSize.width, canvasSize.height)
            let rect = CGRect(x: 0, y: 0, width: side, height: side)
            let squircle = Path(roundedRect: rect, cornerRadius: side * 0.225, style: .continuous)
            context.fill(squircle, with: .color(Color(hex: 0x231206)))

            // Map inner 100..924 box onto full emblem rect so proportions match `mira-logo.svg`.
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

/// Loads `MenuBarIcon.png` & `MenuBarIcon@2x.png` as a crisp 18pt macOS template `NSImage`,
/// falling back to a programmatic vector rendering of `docs/brand/mira-menubar-template.svg`.
@MainActor
enum MenuBarIconLoader {
    static func templateImage() -> NSImage {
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
