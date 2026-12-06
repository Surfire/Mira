import Foundation
import WidgetKit

struct MiraWidgetEntry: TimelineEntry, Sendable {
    let date: Date
    let snapshot: WidgetSnapshot
}

private struct SendableCompletion<Value>: @unchecked Sendable {
    let handler: (Value) -> Void
}

struct MiraWidgetTimelineProvider: TimelineProvider {
    func placeholder(in context: Context) -> MiraWidgetEntry {
        MiraWidgetEntry(date: .now, snapshot: .placeholder)
    }

    func getSnapshot(in context: Context, completion: @escaping (MiraWidgetEntry) -> Void) {
        if let local = WidgetSnapshotLoader.loadLocalFile() {
            let effective = WidgetSnapshotLoader.isFresh(local, maxAgeSeconds: 90)
                ? local
                : local.markedOffline()
            completion(MiraWidgetEntry(date: .now, snapshot: effective))
            return
        }

        if context.isPreview {
            completion(MiraWidgetEntry(date: .now, snapshot: .placeholder))
            return
        }

        let box = SendableCompletion(handler: completion)
        Task {
            let snapshot = await WidgetSnapshotLoader.loadLive()
            box.handler(MiraWidgetEntry(date: .now, snapshot: snapshot))
        }
    }

    func getTimeline(in context: Context, completion: @escaping (Timeline<MiraWidgetEntry>) -> Void) {
        let box = SendableCompletion(handler: completion)
        Task {
            let now = Date()
            let snapshot = await WidgetSnapshotLoader.loadLive(now: now)
            let entry = MiraWidgetEntry(date: now, snapshot: snapshot)
            let nextRefresh = Calendar.current.date(byAdding: .second, value: 60, to: now)
                ?? now.addingTimeInterval(60)
            box.handler(Timeline(entries: [entry], policy: .after(nextRefresh)))
        }
    }
}
