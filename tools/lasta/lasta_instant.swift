// Local Lasta — Pure-Swift Instant Command Bypass (<5 ms) & Shared Regex / JSON Helpers
//
// Strictly global, context-independent instant commands:
//   - CoreAudio volume / mute / media transport keys
//   - Live captions / translation / bilingual toggle
//   - Continuous always-listening hands-free toggle
// Zero app-corrupting blind keyboard shortcuts, zero fuzzy app-open heuristics.

import Foundation

// MARK: - Thread-Safe Sendable Regex Helper

struct LastaRegex: Sendable {
    private let regex: NSRegularExpression
    let pattern: String

    init(_ pattern: String, options: NSRegularExpression.Options = []) {
        self.pattern = pattern
        self.regex = try! NSRegularExpression(pattern: pattern, options: options)
    }

    func matches(_ s: String) -> Bool {
        let ns = s as NSString
        return regex.firstMatch(in: s, options: [], range: NSRange(location: 0, length: ns.length)) != nil
    }

    func firstMatchGroups(_ s: String) -> [String?]? {
        let ns = s as NSString
        guard let m = regex.firstMatch(in: s, options: [], range: NSRange(location: 0, length: ns.length)) else {
            return nil
        }
        var out: [String?] = []
        out.reserveCapacity(m.numberOfRanges)
        for i in 0..<m.numberOfRanges {
            let r = m.range(at: i)
            if r.location != NSNotFound {
                out.append(ns.substring(with: r))
            } else {
                out.append(nil)
            }
        }
        return out
    }

    func allMatches(_ s: String) -> [NSTextCheckingResult] {
        let ns = s as NSString
        return regex.matches(in: s, options: [], range: NSRange(location: 0, length: ns.length))
    }

    func replacing(_ s: String, with template: String) -> String {
        let ns = s as NSString
        return regex.stringByReplacingMatches(in: s, options: [], range: NSRange(location: 0, length: ns.length), withTemplate: template)
    }
}

// MARK: - Strictly Sendable JSONValue (Zero Swift 6 Concurrency Warnings)

enum JSONValue: Sendable, Equatable {
    case null
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    var stringValue: String? {
        if case .string(let s) = self { return s }
        return nil
    }

    var boolValue: Bool? {
        if case .bool(let b) = self { return b }
        return nil
    }

    var intValue: Int? {
        switch self {
        case .int(let i): return i
        case .double(let d): return Int(d)
        case .string(let s): return Int(s)
        default: return nil
        }
    }

    var doubleValue: Double? {
        switch self {
        case .double(let d): return d
        case .int(let i): return Double(i)
        case .string(let s): return Double(s)
        default: return nil
        }
    }

    var arrayValue: [JSONValue]? {
        if case .array(let a) = self { return a }
        return nil
    }

    var objectValue: [String: JSONValue]? {
        if case .object(let o) = self { return o }
        return nil
    }

    subscript(_ key: String) -> JSONValue? {
        if case .object(let o) = self { return o[key] }
        return nil
    }

    func toFoundation() -> Any {
        switch self {
        case .null: return NSNull()
        case .bool(let b): return b
        case .int(let i): return i
        case .double(let d): return d
        case .string(let s): return s
        case .array(let a): return a.map { $0.toFoundation() }
        case .object(let o):
            var dict: [String: Any] = [:]
            dict.reserveCapacity(o.count)
            for (k, v) in o { dict[k] = v.toFoundation() }
            return dict
        }
    }

    static func fromFoundation(_ any: Any?) -> JSONValue {
        guard let any else { return .null }
        if any is NSNull { return .null }
        if let s = any as? String { return .string(s) }
        if let n = any as? NSNumber {
            // Distinguish CFBoolean from numeric NSNumber reliably
            if CFGetTypeID(n) == CFBooleanGetTypeID() {
                return .bool(n.boolValue)
            }
            let objCType = String(cString: n.objCType)
            if objCType == "f" || objCType == "d" {
                return .double(n.doubleValue)
            }
            return .int(n.intValue)
        }
        if let b = any as? Bool { return .bool(b) }
        if let i = any as? Int { return .int(i) }
        if let d = any as? Double { return .double(d) }
        if let arr = any as? [Any] {
            return .array(arr.map { fromFoundation($0) })
        }
        if let dict = any as? [String: Any] {
            var out: [String: JSONValue] = [:]
            out.reserveCapacity(dict.count)
            for (k, v) in dict { out[k] = fromFoundation(v) }
            return .object(out)
        }
        return .string("\(any)")
    }

    static func parse(data: Data) throws -> JSONValue {
        let obj = try JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed])
        return fromFoundation(obj)
    }

    static func parse(string: String) throws -> JSONValue {
        guard let data = string.data(using: .utf8) else {
            throw NSError(domain: "json", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid UTF-8"])
        }
        return try parse(data: data)
    }

    func encodeData(options: JSONSerialization.WritingOptions = [.sortedKeys, .withoutEscapingSlashes]) throws -> Data {
        try JSONSerialization.data(withJSONObject: toFoundation(), options: options)
    }

    func encodeString() -> String {
        guard let d = try? encodeData(), let s = String(data: d, encoding: .utf8) else { return "{}" }
        return s
    }
}

// MARK: - Instant Command Plan & Language Mapping

struct InstantPlan: Sendable, Equatable {
    let action: [String: JSONValue]
    let reply: String
    let toast: String

    init(action: [String: JSONValue], reply: String, toast: String = "") {
        self.action = action
        self.reply = reply
        self.toast = toast
    }
}

let kLastaLangNames: [String: String] = [
    "en": "English",
    "de": "German",
    "bs": "Bosnian",
    "hr": "Croatian",
    "sr": "Serbian",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "pt": "Portuguese",
    "tr": "Turkish",
    "ja": "Japanese",
    "zh": "Chinese",
    "ko": "Korean",
    "ar": "Arabic",
    "ru": "Russian",
    "nl": "Dutch",
    "pl": "Polish",
]

private let kInstantLangMap: [String: String] = [
    "english": "en", "en": "en",
    "german": "de", "deutsch": "de", "de": "de",
    "bosnian": "bs", "bosanski": "bs", "croatian": "hr", "serbian": "sr", "bs": "bs",
    "hr": "hr", "sr": "sr",
    "spanish": "es", "español": "es", "es": "es",
    "french": "fr", "français": "fr", "fr": "fr",
    "italian": "it", "it": "it",
    "portuguese": "pt", "pt": "pt",
    "turkish": "tr", "tr": "tr",
    "japanese": "ja", "ja": "ja",
    "chinese": "zh", "mandarin": "zh", "zh": "zh",
    "korean": "ko", "ko": "ko",
    "arabic": "ar", "ar": "ar",
    "russian": "ru", "ru": "ru",
    "dutch": "nl", "nl": "nl",
    "polish": "pl", "pl": "pl",
]

func normalizeInstantLang(_ raw: String?, defaultCode: String = "en") -> String {
    guard let r = raw else { return defaultCode }
    let key = r.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    if key.isEmpty { return defaultCode }
    return kInstantLangMap[key] ?? defaultCode
}

func normalizeLiveLangCode(_ raw: String?, defaultCode: String = "en") -> String {
    guard let r = raw else { return defaultCode }
    let key = r.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    if key.isEmpty { return defaultCode }
    return kInstantLangMap[key] ?? String(key.prefix(8))
}

private let kPrefixStripRe = LastaRegex(#"^(?:hey\s+lasta|lasta|please|can\s+you|could\s+you)\s+"#, options: [.caseInsensitive])
private let kTrailPunctRe = LastaRegex(#"[.!?]+$"#)

private let kVolSetRe = LastaRegex(#"^(?:set|turn|put)?\s*(?:the\s+)?volume\s+(?:to\s+)?(\d{1,3})\s*%?$"#, options: [.caseInsensitive])
private let kVolUpRe = LastaRegex(
    #"^(?:turn\s+)?(?:the\s+)?volume\s+up(?:\s+a\s+(?:bit|little))?$|^(?:turn\s+it\s+up|louder|volume\s+louder|raise\s+(?:the\s+)?volume)$"#,
    options: [.caseInsensitive]
)
private let kVolDownRe = LastaRegex(
    #"^(?:turn\s+)?(?:the\s+)?volume\s+down(?:\s+a\s+(?:bit|little))?$|^(?:turn\s+it\s+down|quieter|softer|lower\s+(?:the\s+)?volume)$"#,
    options: [.caseInsensitive]
)
private let kMuteRe = LastaRegex(#"^(?:mute|mute\s+(?:the\s+)?(?:volume|sound|audio))$"#, options: [.caseInsensitive])
private let kUnmuteRe = LastaRegex(#"^(?:unmute|unmute\s+(?:the\s+)?(?:volume|sound|audio))$"#, options: [.caseInsensitive])
private let kPlayPauseRe = LastaRegex(
    #"^(?:pause|play|resume|play\s+pause|toggle\s+playback|(?:pause|resume|play)\s+(?:the\s+)?(?:video|music|song|track|audio|media|playback))$"#,
    options: [.caseInsensitive]
)
private let kNextTrackRe = LastaRegex(#"^(?:next\s+(?:track|song)|skip\s+(?:this\s+)?(?:track|song))$"#, options: [.caseInsensitive])
private let kPrevTrackRe = LastaRegex(#"^(?:previous\s+(?:track|song)|last\s+(?:track|song))$"#, options: [.caseInsensitive])

private let kCaptionsStartRe = LastaRegex(
    #"^(?:start|turn\s+on|enable|show|open)\s+(?:live\s+)?(?:captions|subtitles|transcription)$|^(?:live\s+(?:captions|subtitles|transcribe)|transcribe\s+(?:this\s+)?live)$"#,
    options: [.caseInsensitive]
)
private let kCaptionsStopRe = LastaRegex(
    #"^(?:stop|turn\s+off|disable|hide|close)\s+(?:live\s+)?(?:captions|subtitles|translation|translating|transcription)$"#,
    options: [.caseInsensitive]
)
private let kTranslateLiveRe = LastaRegex(
    #"^(?:(?:start\s+)?(?:live\s+)?translate(?:\s+this)?(?:\s+live)?|(?:start\s+)?(?:live\s+)?(?:captions|subtitles)\s+in|translate\s+(?:this\s+)?(?:video|audio|stream)?\s*live)(?:\s+(?:to|into|in)\s+([a-zA-Z]+))?$"#,
    options: [.caseInsensitive]
)
private let kBilingualLiveRe = LastaRegex(
    #"^(?:start\s+)?bilingual\s+(?:live\s+)?(?:captions|subtitles|translation)(?:\s+(?:to|into|in)\s+([a-zA-Z]+))?$"#,
    options: [.caseInsensitive]
)
private let kHandsFreeStopRe = LastaRegex(
    #"^(?:stop\s+listening|stop\s+always\s+listening|turn\s+off\s+(?:always\s+)?listening|disable\s+(?:always\s+)?listening|exit\s+hands[\s-]?free(?:\s+mode)?|hands[\s-]?free\s+off)$"#,
    options: [.caseInsensitive]
)
private let kHandsFreeStartRe = LastaRegex(
    #"^(?:always\s+listen|start\s+always\s+listening|turn\s+on\s+always\s+listening|enable\s+always\s+listening|hands[\s-]?free(?:\s+mode)?(?:\s+on)?)$"#,
    options: [.caseInsensitive]
)
private let kWindowExitFullscreenRe = LastaRegex(
    #"^(?:exit|leave|un|close)\s+full[\s-]?screen(?:\s+mode)?$"#,
    options: [.caseInsensitive]
)
private let kWindowFullscreenRe = LastaRegex(
    #"^(?:(?:make\s+(?:it|this(?:\s+window)?)|enter|go|put\s+(?:it|this(?:\s+window)?)\s+(?:in|into)|toggle)\s+)?full[\s-]?screen(?:\s+(?:it|this(?:\s+window)?|window|mode))?$"#,
    options: [.caseInsensitive]
)
private let kWindowFillRe = LastaRegex(
    #"^(?:maximize|fill)\s+(?:the\s+|this\s+)?(?:window|screen)$"#,
    options: [.caseInsensitive]
)
private let kWindowMinimizeRe = LastaRegex(
    #"^minimize\s+(?:the\s+|this\s+)?(?:window|it)$"#,
    options: [.caseInsensitive]
)

func matchInstant(_ text: String) -> InstantPlan? {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    var s = kPrefixStripRe.replacing(trimmed, with: "")
    s = kTrailPunctRe.replacing(s, with: "").trimmingCharacters(in: .whitespacesAndNewlines)
    if s.isEmpty || text.contains("?") || s.count > 48 {
        return nil
    }

    if let groups = kVolSetRe.firstMatchGroups(s), groups.count > 1, let numStr = groups[1], let raw = Int(numStr) {
        let lvl = max(0, min(100, raw))
        return InstantPlan(
            action: ["type": .string("media"), "action": .string("volume_set"), "level": .int(lvl)],
            reply: "Volume set to \(lvl) percent.",
            toast: "Volume \(lvl)%"
        )
    }
    if kVolUpRe.matches(s) {
        return InstantPlan(
            action: ["type": .string("media"), "action": .string("volume_up"), "delta": .int(10)],
            reply: "Volume up.",
            toast: "Volume Up"
        )
    }
    if kVolDownRe.matches(s) {
        return InstantPlan(
            action: ["type": .string("media"), "action": .string("volume_down"), "delta": .int(10)],
            reply: "Volume down.",
            toast: "Volume Down"
        )
    }
    if kMuteRe.matches(s) {
        return InstantPlan(
            action: ["type": .string("media"), "action": .string("mute")],
            reply: "Muted.",
            toast: "Muted"
        )
    }
    if kUnmuteRe.matches(s) {
        return InstantPlan(
            action: ["type": .string("media"), "action": .string("unmute")],
            reply: "Unmuted.",
            toast: "Unmuted"
        )
    }
    if kPlayPauseRe.matches(s) {
        return InstantPlan(
            action: ["type": .string("media"), "action": .string("play_pause")],
            reply: "",
            toast: "Play / Pause"
        )
    }
    if kNextTrackRe.matches(s) {
        return InstantPlan(
            action: ["type": .string("media"), "action": .string("next_track")],
            reply: "Next track.",
            toast: "Next Track"
        )
    }
    if kPrevTrackRe.matches(s) {
        return InstantPlan(
            action: ["type": .string("media"), "action": .string("prev_track")],
            reply: "Previous track.",
            toast: "Previous Track"
        )
    }

    if kHandsFreeStopRe.matches(s) {
        return InstantPlan(
            action: ["type": .string("hands_free"), "action": .string("stop")],
            reply: "Always listening off.",
            toast: "Always Listening Off"
        )
    }
    if kHandsFreeStartRe.matches(s) {
        return InstantPlan(
            action: ["type": .string("hands_free"), "action": .string("start")],
            reply: "Always listening on.",
            toast: "Always Listening · 2× ⌘ off"
        )
    }

    if kCaptionsStopRe.matches(s) {
        return InstantPlan(
            action: ["type": .string("live_audio"), "action": .string("stop")],
            reply: "Live captions stopped.",
            toast: "Captions Off"
        )
    }
    if kCaptionsStartRe.matches(s) {
        return InstantPlan(
            action: [
                "type": .string("live_audio"),
                "action": .string("start"),
                "mode": .string("transcribe"),
                "target_lang": .string("en"),
            ],
            reply: "Live captions started.",
            toast: "Live Captions On"
        )
    }
    if let mb = kBilingualLiveRe.firstMatchGroups(s) {
        let lang = normalizeInstantLang(mb.count > 1 ? mb[1] : nil, defaultCode: "en")
        return InstantPlan(
            action: [
                "type": .string("live_audio"),
                "action": .string("start"),
                "mode": .string("bilingual"),
                "target_lang": .string(lang),
            ],
            reply: "Bilingual captions started (\(lang.uppercased())).",
            toast: "Bilingual → \(lang.uppercased())"
        )
    }
    if let mt = kTranslateLiveRe.firstMatchGroups(s) {
        let lang = normalizeInstantLang(mt.count > 1 ? mt[1] : nil, defaultCode: "en")
        return InstantPlan(
            action: [
                "type": .string("live_audio"),
                "action": .string("start"),
                "mode": .string("translate"),
                "target_lang": .string(lang),
            ],
            reply: "Live translation to \(lang.uppercased()) started.",
            toast: "Translate → \(lang.uppercased())"
        )
    }

    if kWindowExitFullscreenRe.matches(s) {
        return InstantPlan(
            action: ["type": .string("app"), "action": .string("window_fullscreen"), "mode": .string("off")],
            reply: "Exited full screen.",
            toast: "Exit Full Screen"
        )
    }
    if kWindowFullscreenRe.matches(s) {
        return InstantPlan(
            action: ["type": .string("app"), "action": .string("window_fullscreen"), "mode": .string("toggle")],
            reply: "Toggled full screen.",
            toast: "Full Screen"
        )
    }
    if kWindowFillRe.matches(s) {
        return InstantPlan(
            action: ["type": .string("app"), "action": .string("window_fill")],
            reply: "Maximized window.",
            toast: "Fill Window"
        )
    }
    if kWindowMinimizeRe.matches(s) {
        return InstantPlan(
            action: ["type": .string("app"), "action": .string("window_minimize")],
            reply: "Minimized window.",
            toast: "Minimized"
        )
    }

    return nil
}
