import Foundation
import MiraCore
import UserNotifications

/// Terminal job completion event emitted when a tracked active job finishes.
public struct CompletedJobEvent: Sendable, Equatable {
    public let id: String
    public let modality: String
    public let modelName: String
    public let succeeded: Bool
    public let error: String?

    public init(id: String, modality: String, modelName: String, succeeded: Bool, error: String? = nil) {
        self.id = id
        self.modality = modality
        self.modelName = modelName
        self.succeeded = succeeded
        self.error = error
    }

    public var deepLinkURL: URL {
        URL(string: "mira://jobs/\(id)") ?? URL(string: "mira://overview")!
    }
}

/// Pure, deterministic state machine that tracks active job IDs and detects transitions
/// from active (`queued`/`running`/`cancelling`) to terminal (`succeeded`/`failed`) without duplicate notifications.
public struct JobTransitionTracker: Sendable {
    public private(set) var trackedActive: [String: ActiveJob] = [:]
    private var notifiedIds: Set<String> = []
    private var notifiedOrder: [String] = []
    public let maxNotifiedHistory: Int

    public init(maxNotifiedHistory: Int = 256) {
        self.maxNotifiedHistory = max(1, maxNotifiedHistory)
    }

    public var notifiedCount: Int {
        notifiedOrder.count
    }

    public func hasNotified(_ id: String) -> Bool {
        notifiedIds.contains(id)
    }

    private mutating func markNotified(_ id: String) {
        guard notifiedIds.insert(id).inserted else { return }
        notifiedOrder.append(id)
        if notifiedOrder.count > maxNotifiedHistory {
            let overflow = notifiedOrder.count - maxNotifiedHistory
            for evicted in notifiedOrder.prefix(overflow) {
                notifiedIds.remove(evicted)
            }
            notifiedOrder.removeFirst(overflow)
        }
    }

    public mutating func observe(
        activeJobs: [ActiveJob],
        recentJobs: [OverviewRecentJob] = []
    ) -> (completed: [CompletedJobEvent], disappearedIds: [String]) {
        let currentActiveMap = Dictionary(uniqueKeysWithValues: activeJobs.filter(\.isActive).map { ($0.id, $0) })
        let recentById = Dictionary(uniqueKeysWithValues: recentJobs.map { ($0.id, $0) })

        var completed: [CompletedJobEvent] = []
        var disappearedIds: [String] = []

        for (id, previous) in trackedActive where currentActiveMap[id] == nil {
            if notifiedIds.contains(id) {
                trackedActive.removeValue(forKey: id)
                continue
            }
            if let recent = recentById[id] {
                let st = recent.status.lowercased()
                if st == "succeeded" || st == "completed" || st == "failed" || st == "error" {
                    completed.append(
                        CompletedJobEvent(
                            id: id,
                            modality: previous.modality,
                            modelName: previous.shortModelName,
                            succeeded: st == "succeeded" || st == "completed",
                            error: recent.error
                        )
                    )
                    markNotified(id)
                }
                trackedActive.removeValue(forKey: id)
            } else {
                disappearedIds.append(id)
            }
        }

        for (id, job) in currentActiveMap where !notifiedIds.contains(id) {
            trackedActive[id] = job
        }

        return (completed, disappearedIds)
    }

    /// Resolves a disappeared job after fetching its final status from `GET /api/jobs/{id}`.
    public mutating func resolveFetchedJob(_ job: ActiveJob) -> CompletedJobEvent? {
        defer { trackedActive.removeValue(forKey: job.id) }
        guard !notifiedIds.contains(job.id) else { return nil }
        let st = job.status.lowercased()
        guard st == "succeeded" || st == "completed" || st == "failed" || st == "error" else {
            return nil
        }
        markNotified(job.id)
        return CompletedJobEvent(
            id: job.id,
            modality: job.modality,
            modelName: job.shortModelName,
            succeeded: st == "succeeded" || st == "completed",
            error: job.error
        )
    }

    public mutating func clearDisappeared(_ id: String) {
        trackedActive.removeValue(forKey: id)
    }

    public mutating func reset() {
        trackedActive.removeAll()
    }
}

/// Safe `UNUserNotificationCenter` wrapper that activates ONLY when running inside a `.app` bundle
/// (preventing `NSInternalInconsistencyException` under `swift run` / `swift test`).
@MainActor
public final class JobNotificationManager: NSObject {
    public var onOpenJob: ((String) -> Void)?
    private var authorizationRequested = false

    public static var isRunningInAppBundle: Bool {
        Bundle.main.bundleURL.pathExtension.lowercased() == "app"
            && Bundle.main.bundleIdentifier != nil
    }

    public override init() {
        super.init()
    }

    public func configureIfSupported() {
        guard Self.isRunningInAppBundle else { return }
        UNUserNotificationCenter.current().delegate = self
    }

    public func requestAuthorizationIfNeeded() {
        guard Self.isRunningInAppBundle, !authorizationRequested else { return }
        authorizationRequested = true
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in }
    }

    public func deliver(_ event: CompletedJobEvent, strings: MiraStrings) {
        guard Self.isRunningInAppBundle else { return }
        requestAuthorizationIfNeeded()

        let content = UNMutableNotificationContent()
        content.title = event.succeeded
            ? strings.text(.notificationJobSucceededTitle)
            : strings.text(.notificationJobFailedTitle)
        content.body = strings.notificationJobBody(
            modality: event.modality,
            model: event.modelName,
            error: event.error
        )
        content.sound = .default
        content.userInfo = [
            "jobId": event.id,
            "deepLink": event.deepLinkURL.absoluteString,
        ]

        let request = UNNotificationRequest(
            identifier: "io.mira.job.\(event.id)",
            content: content,
            trigger: nil
        )
        UNUserNotificationCenter.current().add(request, withCompletionHandler: nil)
    }
}

extension JobNotificationManager: UNUserNotificationCenterDelegate {
    nonisolated public func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        willPresent notification: UNNotification,
        withCompletionHandler completionHandler: @escaping (UNNotificationPresentationOptions) -> Void
    ) {
        completionHandler([.banner, .sound])
    }

    nonisolated public func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        didReceive response: UNNotificationResponse,
        withCompletionHandler completionHandler: @escaping () -> Void
    ) {
        let userInfo = response.notification.request.content.userInfo
        let jobId = userInfo["jobId"] as? String
        if let jobId, !jobId.isEmpty {
            Task { @MainActor in
                self.onOpenJob?(jobId)
            }
        }
        completionHandler()
    }
}
