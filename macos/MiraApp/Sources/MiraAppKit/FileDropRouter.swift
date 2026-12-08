import Foundation

public enum DroppedFileKind: String, Sendable, Equatable {
    case image
    case audio
}

public struct DroppedFilePayload: Sendable, Equatable {
    public let kind: DroppedFileKind
    public let dataURL: String
    public let filename: String

    public init(kind: DroppedFileKind, dataURL: String, filename: String) {
        self.kind = kind
        self.dataURL = dataURL
        self.filename = filename
    }
}

public enum FileDropError: LocalizedError, Sendable, Equatable {
    case fileTooLarge(maxMegabytes: Int)
    case unreadable

    public var errorDescription: String? {
        switch self {
        case let .fileTooLarge(mb):
            return "File exceeds \(mb) MB drop limit"
        case .unreadable:
            return "Unable to read dropped file"
        }
    }
}

/// Routes dropped local image/audio files into Studio's `window.__miraReceiveDrop(kind, dataUrl, filename)` bridge.
public enum FileDropRouter {
    public static let defaultMaxBytes = 50 * 1024 * 1024

    private static let imageMimeByExt: [String: String] = [
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
        "gif": "image/gif",
        "heic": "image/heic",
        "heif": "image/heif",
        "bmp": "image/bmp",
        "tif": "image/tiff",
        "tiff": "image/tiff",
    ]

    private static let audioMimeByExt: [String: String] = [
        "wav": "audio/wav",
        "mp3": "audio/mpeg",
        "m4a": "audio/mp4",
        "flac": "audio/flac",
        "ogg": "audio/ogg",
        "aac": "audio/aac",
        "aif": "audio/aiff",
        "aiff": "audio/aiff",
        "opus": "audio/opus",
        "webm": "audio/webm",
    ]

    public static func classify(url: URL) -> (kind: DroppedFileKind, mimeType: String)? {
        let ext = url.pathExtension.lowercased()
        if let mime = imageMimeByExt[ext] {
            return (.image, mime)
        }
        if let mime = audioMimeByExt[ext] {
            return (.audio, mime)
        }
        return nil
    }

    public static func isSupportedFileURL(_ url: URL) -> Bool {
        url.isFileURL && classify(url: url) != nil
    }

    /// Reads and base64-encodes a local image or audio file into a `DroppedFilePayload`.
    public static func encodeFile(at url: URL, maxBytes: Int = defaultMaxBytes) throws -> DroppedFilePayload? {
        guard url.isFileURL, let match = classify(url: url) else {
            return nil
        }
        let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
        if let size = attrs[.size] as? NSNumber, size.intValue > maxBytes {
            throw FileDropError.fileTooLarge(maxMegabytes: max(1, maxBytes / (1024 * 1024)))
        }
        guard let data = try? Data(contentsOf: url) else {
            throw FileDropError.unreadable
        }
        let base64 = data.base64EncodedString()
        let dataURL = "data:\(match.mimeType);base64,\(base64)"
        return DroppedFilePayload(
            kind: match.kind,
            dataURL: dataURL,
            filename: url.lastPathComponent
        )
    }

    /// Builds a safe JavaScript snippet invoking `window.__miraReceiveDrop(kind, dataUrl, filename)`.
    public static func jsDispatchScript(for payload: DroppedFilePayload) -> String {
        let kindJSON = jsonLiteral(payload.kind.rawValue)
        let dataJSON = jsonLiteral(payload.dataURL)
        let nameJSON = jsonLiteral(payload.filename)
        return """
        (function() {
          if (typeof window.__miraReceiveDrop === 'function') {
            window.__miraReceiveDrop(\(kindJSON), \(dataJSON), \(nameJSON));
            return true;
          }
          return false;
        })();
        """
    }

    public static func jsonLiteral(_ value: String) -> String {
        if let data = try? JSONEncoder().encode(value),
           let encoded = String(data: data, encoding: .utf8) {
            return encoded
        }
        return "\"\""
    }
}
