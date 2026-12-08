import Foundation
import WidgetKit

struct MiraWidgetEntry: TimelineEntry, Sendable {
    let date: Date
    let snapshot: WidgetSnapshot
    let locale: MiraLocale

    init(date: Date, snapshot: WidgetSnapshot, locale: MiraLocale = MiraLocale.resolve(MiraConfig.load().defaultLocale)) {
        self.date = date
        self.snapshot = snapshot
        self.locale = locale
    }
}

private struct SendableCompletion<Value>: @unchecked Sendable {
    let handler: (Value) -> Void
}

struct MiraWidgetTimelineProvider: TimelineProvider {
    func placeholder(in context: Context) -> MiraWidgetEntry {
        MiraWidgetEntry(date: .now, snapshot: .placeholder)
    }

    func getSnapshot(in context: Context, completion: @escaping (MiraWidgetEntry) -> Void) {
        let config = MiraConfig.load()
        let locale = MiraLocale.resolve(config.defaultLocale)

        if let local = WidgetSnapshotLoader.loadLocalFile() {
            let effective = WidgetSnapshotLoader.isFresh(local, maxAgeSeconds: 90)
                ? local
                : local.markedOffline()
            completion(MiraWidgetEntry(date: .now, snapshot: effective, locale: locale))
            return
        }

        if context.isPreview {
            completion(MiraWidgetEntry(date: .now, snapshot: .placeholder, locale: locale))
            return
        }

        let box = SendableCompletion(handler: completion)
        Task {
            let snapshot = await WidgetSnapshotLoader.loadLive(config: config)
            box.handler(MiraWidgetEntry(date: .now, snapshot: snapshot, locale: locale))
        }
    }

    func getTimeline(in context: Context, completion: @escaping (Timeline<MiraWidgetEntry>) -> Void) {
        let box = SendableCompletion(handler: completion)
        Task {
            let now = Date()
            let config = MiraConfig.load()
            let locale = MiraLocale.resolve(config.defaultLocale)
            let snapshot = await WidgetSnapshotLoader.loadLive(config: config, now: now)
            let entry = MiraWidgetEntry(date: now, snapshot: snapshot, locale: locale)
            let nextRefresh = Calendar.current.date(byAdding: .second, value: 60, to: now)
                ?? now.addingTimeInterval(60)
            box.handler(Timeline(entries: [entry], policy: .after(nextRefresh)))
        }
    }
}
