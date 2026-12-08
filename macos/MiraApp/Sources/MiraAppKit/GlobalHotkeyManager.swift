import Carbon
import Foundation

/// Zero-overhead global hotkey manager (`⌘⇧M`) backed by Carbon `RegisterEventHotKey`.
/// Consumes zero background CPU/RAM and cleanly unregisters on `stop()` or `deinit`.
@MainActor
public final class GlobalHotkeyManager {
    public static let defaultKeyCode: UInt32 = UInt32(kVK_ANSI_M)
    public static let defaultModifiers: UInt32 = UInt32(cmdKey | shiftKey)
    private static let signature: OSType = 0x4D495241 // 'MIRA'
    private static let hotKeyID: UInt32 = 1

    nonisolated(unsafe) private var hotKeyRef: EventHotKeyRef?
    nonisolated(unsafe) private var eventHandlerRef: EventHandlerRef?
    private var onTrigger: (() -> Void)?

    public private(set) var isRegistered: Bool = false

    public init() {}

    deinit {
        if let hotKeyRef {
            UnregisterEventHotKey(hotKeyRef)
        }
        if let eventHandlerRef {
            RemoveEventHandler(eventHandlerRef)
        }
    }

    @discardableResult
    public func register(
        keyCode: UInt32 = defaultKeyCode,
        modifiers: UInt32 = defaultModifiers,
        onTrigger: @escaping @MainActor () -> Void
    ) -> Bool {
        unregister()
        self.onTrigger = onTrigger

        var eventSpec = EventTypeSpec(
            eventClass: OSType(kEventClassKeyboard),
            eventKind: UInt32(kEventHotKeyPressed)
        )

        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        let installStatus = InstallEventHandler(
            GetApplicationEventTarget(),
            { _, eventRef, userData -> OSStatus in
                guard let userData, let eventRef else { return noErr }
                var incomingID = EventHotKeyID()
                let paramStatus = GetEventParameter(
                    eventRef,
                    EventParamName(kEventParamDirectObject),
                    EventParamType(typeEventHotKeyID),
                    nil,
                    MemoryLayout<EventHotKeyID>.size,
                    nil,
                    &incomingID
                )
                guard paramStatus == noErr,
                      incomingID.signature == GlobalHotkeyManager.signature,
                      incomingID.id == GlobalHotkeyManager.hotKeyID
                else {
                    return noErr
                }
                let manager = Unmanaged<GlobalHotkeyManager>.fromOpaque(userData).takeUnretainedValue()
                MainActor.assumeIsolated {
                    manager.handleHotKeyEvent()
                }
                return noErr
            },
            1,
            &eventSpec,
            selfPtr,
            &eventHandlerRef
        )
        guard installStatus == noErr else {
            unregister()
            return false
        }

        let id = EventHotKeyID(signature: Self.signature, id: Self.hotKeyID)
        let regStatus = RegisterEventHotKey(
            keyCode,
            modifiers,
            id,
            GetApplicationEventTarget(),
            0,
            &hotKeyRef
        )
        guard regStatus == noErr else {
            unregister()
            return false
        }

        isRegistered = true
        return true
    }

    public func unregister() {
        if let hotKeyRef {
            UnregisterEventHotKey(hotKeyRef)
            self.hotKeyRef = nil
        }
        if let eventHandlerRef {
            RemoveEventHandler(eventHandlerRef)
            self.eventHandlerRef = nil
        }
        onTrigger = nil
        isRegistered = false
    }

    private func handleHotKeyEvent() {
        onTrigger?()
    }
}
