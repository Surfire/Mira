import SwiftUI

/// Lumen Editorial Warm-Paper Light & Warm-Dark color tokens for macOS Desktop Widgets.
struct WidgetPalette {
    let scheme: ColorScheme

    var canvasBg: Color {
        scheme == .dark ? Color(widgetHex: 0x1C1C1F) : Color(widgetHex: 0xFAF8F5)
    }

    var surfaceBg: Color {
        scheme == .dark ? Color(widgetHex: 0x232327) : Color(widgetHex: 0xFFFFFF)
    }

    var surfaceBorder: Color {
        scheme == .dark ? Color.white.opacity(0.085) : Color(widgetHex: 0x1C1917).opacity(0.085)
    }

    var wellBg: Color {
        scheme == .dark ? Color(widgetHex: 0x2A2A2F) : Color(widgetHex: 0xF1EEE8)
    }

    var hairline: Color {
        scheme == .dark ? Color.white.opacity(0.08) : Color(widgetHex: 0x1C1917).opacity(0.075)
    }

    var amber: Color {
        scheme == .dark ? Color(widgetHex: 0xE09843) : Color(widgetHex: 0xC47B29)
    }

    var amberSoft: Color {
        scheme == .dark ? Color(widgetHex: 0xE09843).opacity(0.18) : Color(widgetHex: 0xC47B29).opacity(0.14)
    }

    var ctaBg: Color {
        scheme == .dark ? Color(widgetHex: 0xBE6C14) : Color(widgetHex: 0xC47619)
    }

    var green: Color {
        scheme == .dark ? Color(widgetHex: 0x52C47B) : Color(widgetHex: 0x2D8A4E)
    }

    var greenSoft: Color {
        scheme == .dark ? Color(widgetHex: 0x52C47B).opacity(0.16) : Color(widgetHex: 0x2D8A4E).opacity(0.12)
    }

    var red: Color {
        scheme == .dark ? Color(widgetHex: 0xEA6A60) : Color(widgetHex: 0xC93B32)
    }

    var inkPrimary: Color {
        scheme == .dark ? Color(widgetHex: 0xF4F4F6) : Color(widgetHex: 0x1C1917)
    }

    var inkSecondary: Color {
        scheme == .dark ? Color(widgetHex: 0xA9A9B4) : Color(widgetHex: 0x57534E)
    }

    var inkTertiary: Color {
        scheme == .dark ? Color(widgetHex: 0x7B7B86) : Color(widgetHex: 0x87817B)
    }
}

extension Color {
    init(widgetHex hex: UInt32, opacity: Double = 1.0) {
        let r = Double((hex >> 16) & 0xFF) / 255.0
        let g = Double((hex >> 8) & 0xFF) / 255.0
        let b = Double(hex & 0xFF) / 255.0
        self.init(.sRGB, red: r, green: g, blue: b, opacity: opacity)
    }
}

/// Crisp vector Concept A 16-facet origami star emblem matching `docs/brand/mira-logo.svg`.
struct WidgetEmblemView: View {
    var size: CGFloat = 18

    private struct Facet {
        let points: [(CGFloat, CGFloat)]
        let hex: UInt32
    }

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
            context.fill(squircle, with: .color(Color(widgetHex: 0x231206)))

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
                context.fill(path, with: .color(Color(widgetHex: facet.hex)))
            }
        }
        .frame(width: size, height: size)
        .accessibilityLabel("Mira")
    }
}

struct WidgetProgressBar: View {
    let ratio: Double
    let tint: Color
    let track: Color
    var height: CGFloat = 5

    var body: some View {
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

struct WidgetRingGauge: View {
    let ratio: Double
    let tint: Color
    let track: Color
    var lineWidth: CGFloat = 6.5

    var body: some View {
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
