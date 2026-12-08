import AppKit
import MiraAppKit
import SwiftUI

@main
struct MiraApp: App {
    @NSApplicationDelegateAdaptor(MiraAppDelegate.self) private var delegate

    var body: some Scene {
        MenuBarExtra {
            MenuBarPopoverView(
                store: delegate.store,
                onOpenStudio: { delegate.windowManager.openStudio() },
                onOpenAbout: { delegate.windowManager.openAbout() },
                onOpenSettings: { delegate.windowManager.openSettings() },
                onQuitApp: { NSApp.terminate(nil) },
                onDropFiles: { delegate.windowManager.handleDroppedFileURLs($0) }
            )
        } label: {
            MenuBarLabelView(store: delegate.store)
        }
        .menuBarExtraStyle(.window)
    }
}
