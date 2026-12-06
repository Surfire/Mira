#if canImport(AppKit)
import AppKit

/// Transparent native titlebar drag overlay pinned along the top edge of the Studio window
/// above `WKWebView` so dragging moves the window and double-clicking zooms, without blocking
/// traffic lights (`x < 76pt`) or web content below (`y > 32pt` from top).
@MainActor
public final class WindowDragStripView: NSView {
    public static let defaultLeadingInset: CGFloat = 76
    public static let defaultTrailingInset: CGFloat = 0
    public static let defaultHeight: CGFloat = 32
    public static let accessibilityIdentifierValue = "mira.windowDragStrip"

    /// Injected into Studio `WKWebView` at `.atDocumentStart` so Web CSS applies
    /// top clearance for the macOS traffic lights (`38px`) and 32pt drag strip (`40px`).
    public static let macOSClassInjectionScript = """
    (function() {
      try {
        if (document.documentElement) {
          document.documentElement.classList.add('mira-macos-app');
        } else {
          document.addEventListener('DOMContentLoaded', function() {
            document.documentElement && document.documentElement.classList.add('mira-macos-app');
          }, { once: true });
        }
      } catch (_) {}
    })();
    """

    public override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        configure()
    }

    public required init?(coder: NSCoder) {
        super.init(coder: coder)
        configure()
    }

    private func configure() {
        translatesAutoresizingMaskIntoConstraints = false
        identifier = NSUserInterfaceItemIdentifier(Self.accessibilityIdentifierValue)
        setAccessibilityIdentifier(Self.accessibilityIdentifierValue)
    }

    public override var mouseDownCanMoveWindow: Bool {
        true
    }

    public override func acceptsFirstMouse(for event: NSEvent?) -> Bool {
        true
    }

    public override func mouseDown(with event: NSEvent) {
        if event.clickCount == 2 {
            window?.performZoom(nil)
        } else {
            window?.performDrag(with: event)
        }
    }

    /// Computes the expected frame of the drag strip inside a container of `size`.
    public static func expectedFrame(
        inContainerSize size: CGSize,
        leadingInset: CGFloat = defaultLeadingInset,
        trailingInset: CGFloat = defaultTrailingInset,
        height: CGFloat = defaultHeight,
        isFlipped: Bool = false
    ) -> CGRect {
        let clampedLeading = max(0, min(leadingInset, size.width))
        let clampedTrailing = max(0, min(trailingInset, max(0, size.width - clampedLeading)))
        let width = max(0, size.width - clampedLeading - clampedTrailing)
        let clampedHeight = max(0, min(height, size.height))
        let y = isFlipped ? 0 : max(0, size.height - clampedHeight)
        return CGRect(x: clampedLeading, y: y, width: width, height: clampedHeight)
    }

    /// Installs a `WindowDragStripView` pinned to the top edge of `container` above existing subviews.
    @discardableResult
    public static func install(
        in container: NSView,
        leadingInset: CGFloat = defaultLeadingInset,
        trailingInset: CGFloat = defaultTrailingInset,
        height: CGFloat = defaultHeight
    ) -> WindowDragStripView {
        let strip = WindowDragStripView(frame: .zero)
        container.addSubview(strip, positioned: .above, relativeTo: nil)
        NSLayoutConstraint.activate([
            strip.topAnchor.constraint(equalTo: container.topAnchor),
            strip.leadingAnchor.constraint(equalTo: container.leadingAnchor, constant: leadingInset),
            strip.trailingAnchor.constraint(equalTo: container.trailingAnchor, constant: -trailingInset),
            strip.heightAnchor.constraint(equalToConstant: height),
        ])
        return strip
    }
}
#endif
