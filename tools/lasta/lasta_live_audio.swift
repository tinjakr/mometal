// Local Lasta — Pure-Swift Real-Time Streaming Captions, Zero-KV Translation,
// Native Accelerate Speech-Band VAD & Always-Listening Hands-Free Engine
//
// Zero Python, zero ONNX, zero Base64/JSONL pipe overhead:
//   - Receives raw `[Int16]` PCM directly in-process from `AudioBusHub` (Bus B & Bus A AEC3).
//   - `SwiftSpeechVad` uses `Accelerate` (`vDSP.FFT` 512-pt Hann real FFT) for <0.1ms speech-band
//     (300–3400 Hz) energy ratio + ZCR + adaptive noise floor gating.
//   - `LiveAudioEngine`: Growing-Window LocalAgreement-2 on Parakeet ANE (`:8091`) with 200ms zero
//     padding + 15ms cosine fade, 2-hour Transcript Ring (O(1) instant reads for `hear_audio`),
//     and Two-Track Zero-KV-Collision Translation on `mometal` `completeStateless` (`slots[1..8]`).
//   - `AlwaysListenEngine`: continuous hands-free multi-turn voice over Bus A AEC3 (`2× Right ⌘`)
//     with 480ms pre-roll, anti-click onset, and punctuation-aware turn endpointing.

import Accelerate
import AppKit
import Foundation

// MARK: - Native Accelerate Speech-Band VAD (<0.1 ms per chunk, Zero Dependencies)

final class SwiftSpeechVad: @unchecked Sendable {
    private let frameSize = 512
    private let halfSize = 256
    private let fft: vDSP.FFT<DSPSplitComplex>
    private let hannWindow: [Float]
    private var remainder: [Float] = []
    private var noiseFloor: Float = 0.0025

    // Reusable scratch buffers (non-RT serial access on actor/engine)
    private var windowed: [Float]
    private var inReal: [Float]
    private var inImag: [Float]
    private var outReal: [Float]
    private var outImag: [Float]

    init() {
        self.fft = vDSP.FFT(log2n: 9, radix: .radix2, ofType: DSPSplitComplex.self)!
        self.hannWindow = vDSP.window(ofType: Float.self, usingSequence: .hanningNormalized, count: 512, isHalfWindow: false)
        self.windowed = [Float](repeating: 0, count: 512)
        self.inReal = [Float](repeating: 0, count: 256)
        self.inImag = [Float](repeating: 0, count: 256)
        self.outReal = [Float](repeating: 0, count: 256)
        self.outImag = [Float](repeating: 0, count: 256)
    }

    func reset() {
        remainder.removeAll(keepingCapacity: true)
        noiseFloor = 0.0025
    }

    /// Returns max speech probability [0.0 ... 1.0] across 512-sample (32ms @ 16kHz) frames.
    func speechProb(samples: [Int16], rms: Float) -> Float {
        if rms < 0.0018 {
            noiseFloor = max(0.0010, min(0.018, 0.92 * noiseFloor + 0.08 * rms))
            return 0.0
        }
        guard !samples.isEmpty else { return 0.0 }

        // Convert Int16 -> Float32 [-1, 1] using vDSP
        var floats = [Float](repeating: 0, count: samples.count)
        samples.withUnsafeBufferPointer { src in
            floats.withUnsafeMutableBufferPointer { dst in
                vDSP_vflt16(src.baseAddress!, 1, dst.baseAddress!, 1, vDSP_Length(samples.count))
            }
        }
        var scale: Float = 1.0 / 32768.0
        vDSP_vsmul(floats, 1, &scale, &floats, 1, vDSP_Length(floats.count))

        if !remainder.isEmpty {
            floats = remainder + floats
            remainder.removeAll(keepingCapacity: true)
        }

        let nFrames = floats.count / frameSize
        if nFrames == 0 {
            remainder = floats
            return fallbackEnergyProb(rms: rms)
        }

        var maxProb: Float = 0.0
        for fIdx in 0..<nFrames {
            let base = fIdx * frameSize
            let p = scoreFrame(floats, offset: base)
            if p > maxProb { maxProb = p }
        }
        let leftover = floats.count - nFrames * frameSize
        if leftover > 0 {
            remainder = Array(floats[(nFrames * frameSize)...])
        }
        return maxProb
    }

    func hasSpeech(samples: [Int16], rms: Float) -> Bool {
        speechProb(samples: samples, rms: rms) >= 0.38
    }

    private func fallbackEnergyProb(rms: Float) -> Float {
        let thresh = max(0.0042, min(0.025, noiseFloor * 2.4))
        if rms >= thresh {
            return min(1.0, 0.55 + 0.45 * min(1.0, (rms - thresh) / max(0.01, thresh)))
        }
        noiseFloor = max(0.0010, min(0.018, 0.94 * noiseFloor + 0.06 * rms))
        return 0.0
    }

    private func scoreFrame(_ floats: [Float], offset: Int) -> Float {
        // 1. Frame RMS via vDSP
        var frameRms: Float = 0.0
        floats.withUnsafeBufferPointer { buf in
            vDSP_rmsqv(buf.baseAddress!.advanced(by: offset), 1, &frameRms, vDSP_Length(frameSize))
        }
        if frameRms < 0.0018 {
            noiseFloor = max(0.0010, min(0.018, 0.94 * noiseFloor + 0.06 * frameRms))
            return 0.0
        }

        // 2. Zero-crossing rate (speech typically 0.015 .. 0.42; DC/low hum < 0.012; ultrasonic/hiss > 0.48)
        var zc = 0
        var prev = floats[offset]
        for i in 1..<frameSize {
            let cur = floats[offset + i]
            if (prev >= 0 && cur < 0) || (prev < 0 && cur >= 0) {
                zc += 1
            }
            prev = cur
        }
        let zcr = Float(zc) / Float(frameSize - 1)

        // 3. Apply Hann window & run 512-point real FFT (31.25 Hz / bin @ 16 kHz)
        floats.withUnsafeBufferPointer { buf in
            hannWindow.withUnsafeBufferPointer { win in
                windowed.withUnsafeMutableBufferPointer { dst in
                    vDSP_vmul(buf.baseAddress!.advanced(by: offset), 1, win.baseAddress!, 1, dst.baseAddress!, 1, vDSP_Length(frameSize))
                }
            }
        }
        for k in 0..<halfSize {
            inReal[k] = windowed[2 * k]
            inImag[k] = windowed[2 * k + 1]
        }

        var totalEnergy: Float = 0.0
        var speechEnergy: Float = 0.0
        inReal.withUnsafeMutableBufferPointer { ir in
            inImag.withUnsafeMutableBufferPointer { ii in
                outReal.withUnsafeMutableBufferPointer { or in
                    outImag.withUnsafeMutableBufferPointer { oi in
                        let inSplit = DSPSplitComplex(realp: ir.baseAddress!, imagp: ii.baseAddress!)
                        var outSplit = DSPSplitComplex(realp: or.baseAddress!, imagp: oi.baseAddress!)
                        fft.forward(input: inSplit, output: &outSplit)
                        // Bins 1..255 (exclude DC bin 0 and Nyquist packed in outImag[0])
                        // Speech band: 300 Hz .. 3400 Hz -> bins 10 .. 109 (312.5 Hz .. 3406.25 Hz)
                        for k in 1..<halfSize {
                            let r = or[k]
                            let im = oi[k]
                            let pwr = r * r + im * im
                            totalEnergy += pwr
                            if k >= 10 && k <= 109 {
                                speechEnergy += pwr
                            }
                        }
                    }
                }
            }
        }

        let speechBandRatio = speechEnergy / max(totalEnergy, 1e-12)
        let thresh = max(0.0040, min(0.024, noiseFloor * 2.3))

        // Reject out-of-band noise (60 Hz hum, 6 kHz whine, pure broadband hiss)
        let inSpeechBand = speechBandRatio >= 0.42
        let validZcr = (zcr >= 0.012 && zcr <= 0.46)

        if frameRms < thresh || !inSpeechBand || !validZcr {
            if frameRms < thresh * 1.4 {
                noiseFloor = max(0.0010, min(0.018, 0.95 * noiseFloor + 0.05 * frameRms))
            }
            if !inSpeechBand {
                return min(0.22, speechBandRatio * 0.45)
            }
            return 0.0
        }

        let snrNorm = min(1.0, (frameRms - thresh) / max(0.009, thresh * 1.8))
        let bandNorm = min(1.0, max(0.0, (speechBandRatio - 0.35) / 0.45))
        let prob = 0.45 + 0.35 * snrNorm + 0.20 * bandNorm
        return min(1.0, max(0.0, prob))
    }
}

// MARK: - LocalAgreement-2 Word-Level Stitcher

private let kWordNormRe = LastaRegex(#"[^\w']+"#)

func normalizeStitchWord(_ w: String) -> String {
    kWordNormRe.replacing(w, with: "").lowercased()
}

func dedupSuffixPrefix(_ prevWords: [String], _ newWords: [String], maxOverlap: Int = 12) -> [String] {
    guard !prevWords.isEmpty, !newWords.isEmpty else { return newWords }
    let pNorm = prevWords.suffix(maxOverlap).map { normalizeStitchWord($0) }
    let nNorm = newWords.prefix(maxOverlap).map { normalizeStitchWord($0) }
    var best = 0
    let limit = min(pNorm.count, nNorm.count)
    if limit >= 1 {
        for k in stride(from: limit, through: 1, by: -1) {
            if Array(pNorm.suffix(k)) == Array(nNorm.prefix(k)) {
                best = k
                break
            }
        }
    }
    return Array(newWords.dropFirst(best))
}

struct LocalAgreementStitcher: Sendable {
    var prevWords: [String] = []
    var committedWords: [String] = []
    var provisionalWords: [String] = []
    private var rotationAnchorWords: [String] = []

    mutating func reset() {
        prevWords.removeAll()
        committedWords.removeAll()
        provisionalWords.removeAll()
        rotationAnchorWords.removeAll()
    }

    mutating func update(_ hypothesis: String, flush: Bool = false) -> (newlyCommitted: [String], committed: String, provisional: String) {
        var rawWords = hypothesis.trimmingCharacters(in: .whitespacesAndNewlines)
            .split(whereSeparator: \.isWhitespace)
            .map { String($0) }
        if !rotationAnchorWords.isEmpty {
            rawWords = dedupSuffixPrefix(rotationAnchorWords, rawWords)
        }
        if rawWords.isEmpty {
            return ([], committedWords.joined(separator: " "), "")
        }

        if flush {
            var tail: [String]
            if committedWords.isEmpty {
                tail = rawWords
            } else {
                var matchN = 0
                for (a, b) in zip(committedWords, rawWords) {
                    if normalizeStitchWord(a) == normalizeStitchWord(b) {
                        matchN += 1
                    } else {
                        break
                    }
                }
                if matchN == committedWords.count {
                    tail = Array(rawWords.dropFirst(matchN))
                } else {
                    let cNorm = committedWords.map { normalizeStitchWord($0) }
                    let rNorm = rawWords.map { normalizeStitchWord($0) }
                    tail = dedupSuffixPrefix(committedWords, rawWords, maxOverlap: 24)
                    if tail == rawWords && cNorm.count >= 2 && rNorm.count >= 2 {
                        let needle = Array(cNorm.suffix(2))
                        for i in stride(from: rNorm.count - 2, through: 0, by: -1) {
                            if rNorm[i] == needle[0] && rNorm[i + 1] == needle[1] {
                                tail = Array(rawWords.dropFirst(i + 2))
                                break
                            }
                        }
                    }
                }
            }
            if !tail.isEmpty {
                committedWords.append(contentsOf: tail)
            }
            prevWords.removeAll()
            provisionalWords.removeAll()
            return (tail, committedWords.joined(separator: " "), "")
        }

        var agreeN = 0
        for (a, b) in zip(prevWords, rawWords) {
            if normalizeStitchWord(a) == normalizeStitchWord(b) {
                agreeN += 1
            } else {
                break
            }
        }

        var newlyCommitted: [String] = []
        if agreeN > committedWords.count {
            newlyCommitted = Array(rawWords[committedWords.count..<agreeN])
            committedWords.append(contentsOf: newlyCommitted)
        }

        let provStart = min(committedWords.count, rawWords.count)
        provisionalWords = Array(rawWords[provStart...])
        prevWords = rawWords
        return (newlyCommitted, committedWords.joined(separator: " "), provisionalWords.joined(separator: " "))
    }

    mutating func rotateWindow() -> String {
        let archived = committedWords.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        rotationAnchorWords = Array(committedWords.suffix(10))
        committedWords.removeAll()
        provisionalWords.removeAll()
        prevWords.removeAll()
        return archived
    }
}

func findEnergyValleySample(_ samples: [Int16], sampleRate: Int = 16000, minS: Double = 11.5, maxS: Double = 17.2) -> Int {
    let n = samples.count
    let lo = min(n, max(0, Int(minS * Double(sampleRate))))
    let hi = min(n, max(lo + 1, Int(maxS * Double(sampleRate))))
    let win = max(1, (50 * sampleRate) / 1000) // 800 samples = 50ms
    if hi - lo <= win {
        return min(n, (lo + hi) / 2)
    }
    var bestPos = hi
    var bestEnergy = Double.infinity
    let step = max(1, win / 2)
    var pos = lo
    while pos < hi - win {
        var e = 0.0
        for i in pos..<(pos + win) {
            let v = Double(samples[i])
            e += v * v
        }
        if e < bestEnergy {
            bestEnergy = e
            bestPos = pos + win / 2
        }
        pos += step
    }
    return bestPos
}

// MARK: - Fast Local Language Detection & Pretty App Names

private let kLangStopwords: [String: Set<String>] = [
    "en": ["the", "and", "is", "are", "was", "to", "of", "in", "that", "this", "for", "with", "you", "we", "have", "it"],
    "de": ["der", "die", "das", "und", "ist", "ich", "nicht", "mit", "ein", "eine", "auf", "für", "wir", "sie", "zu", "den"],
    "bs": ["je", "su", "sam", "da", "ne", "za", "na", "se", "ali", "kako", "što", "sto", "ovo", "to", "nije", "smo"],
    "es": ["el", "la", "los", "las", "que", "de", "en", "es", "por", "para", "con", "una", "como", "pero", "más", "esto"],
    "fr": ["le", "la", "les", "de", "des", "est", "et", "que", "dans", "pour", "pas", "une", "avec", "nous", "vous", "sur"],
]

func looksAlreadyTargetLang(_ text: String, targetLang: String) -> Bool {
    let tl = targetLang.lowercased()
    let words = text.split(whereSeparator: \.isWhitespace)
        .map { normalizeStitchWord(String($0)) }
        .filter { $0.count >= 2 }
    guard words.count >= 5, let targetSW = kLangStopwords[tl] else { return false }
    let targetHits = words.reduce(0) { $0 + (targetSW.contains($1) ? 1 : 0) }
    var otherBest = 0
    for (code, sw) in kLangStopwords where code != tl {
        let hits = words.reduce(0) { $0 + (sw.contains($1) ? 1 : 0) }
        if hits > otherBest { otherBest = hits }
    }
    return targetHits >= 3 && (Double(targetHits) / Double(words.count)) >= 0.22 && targetHits >= otherBest * 2
}

func prettyAudioAppNames(_ rawApps: [String]) -> [String] {
    let ignore: Set<String> = ["com.apple.corespeech", "com.apple.audio.coreaudiod", "com.apple.systemuiserver"]
    var out: [String] = []
    var seen: Set<String> = []
    for raw in rawApps {
        let s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.isEmpty || ignore.contains(s.lowercased()) { continue }
        let low = s.lowercased()
        let name: String
        if low.contains("chrome") { name = "Chrome" }
        else if low.contains("safari") || low.contains("webkit") { name = "Safari" }
        else if low.contains("firefox") { name = "Firefox" }
        else if low.contains("arc") && low.contains("company") { name = "Arc" }
        else if low.contains("spotify") { name = "Spotify" }
        else if low.contains("music") && low.contains("apple") { name = "Music" }
        else if low.contains("vlc") { name = "VLC" }
        else if low.contains("zoom") { name = "Zoom" }
        else if low.contains("discord") { name = "Discord" }
        else if low.contains("slack") { name = "Slack" }
        else if s.contains(".") {
            let skip: Set<String> = ["com", "org", "net", "app", "helper", "renderer", "gpu"]
            let parts = s.split(separator: ".").map(String.init).filter { !$0.isEmpty && !skip.contains($0.lowercased()) }
            name = parts.last ?? s
        } else {
            name = s
        }
        if !name.isEmpty && !seen.contains(name) {
            seen.insert(name)
            out.append(name)
        }
    }
    return out
}

// MARK: - Fast Raw-WAV Parakeet Helper (Falls back cleanly to Multipart /v1/audio/transcriptions)

private func deriveFastParakeetURL(_ speechURL: String) -> String {
    let trimmed = speechURL.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: "/+$", with: "", options: .regularExpression)
    let suffix = "/v1/audio/transcriptions"
    if trimmed.hasSuffix(suffix) {
        return String(trimmed.dropLast(suffix.count)) + "/transcribe?model=parakeet"
    }
    return trimmed
}

private let kLiveSttSession: URLSession = {
    let cfg = URLSessionConfiguration.ephemeral
    cfg.timeoutIntervalForRequest = 25.0
    cfg.timeoutIntervalForResource = 30.0
    cfg.httpMaximumConnectionsPerHost = 2
    return URLSession(configuration: cfg)
}()

func transcribeWavFast(_ wav: Data, speechURL: String) async throws -> (text: String, sttMs: Double) {
    let activeModel = LastaAudioPrefs.shared.sttModel
    let isMometalDirect = speechURL.contains(":8089/") || activeModel.hasPrefix("cohere")
    let fastURL: String
    if isMometalDirect {
        let trimmed = speechURL.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: "/+$", with: "", options: .regularExpression)
        if trimmed.hasSuffix("/v1/audio/transcriptions") {
            fastURL = String(trimmed.dropLast("/v1/audio/transcriptions".count)) + "/transcribe"
        } else {
            fastURL = trimmed
        }
    } else {
        fastURL = deriveFastParakeetURL(speechURL)
    }
    let t0 = DispatchTime.now().uptimeNanoseconds
    if (isMometalDirect || activeModel == "parakeet"), fastURL.contains("/transcribe"), let u = URL(string: fastURL) {
        var req = URLRequest(url: u)
        req.httpMethod = "POST"
        req.setValue("audio/wav", forHTTPHeaderField: "Content-Type")
        req.httpBody = wav
        if let (data, resp) = try? await kLiveSttSession.data(for: req),
           let http = resp as? HTTPURLResponse, http.statusCode == 200,
           let obj = (try? JSONValue.parse(data: data))?.objectValue {
            let text = (obj["text"]?.stringValue ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
            return (text, ms)
        }
    }
    return try await ParakeetHttpClient.shared.transcribeWav(wav, endpoint: speechURL, model: activeModel)
}

// MARK: - 2-Hour Rolling Transcript Ring & LiveAudioEngine

struct TranscriptEntry: Sendable {
    let ts: Double
    let source: String
    let translated: String
    let apps: [String]
}

private let kHasWordCharRe = LastaRegex(#"\w"#)
private let kSentenceEndRe = LastaRegex(#"[.!?]+(?:\s|$)"#)

@available(macOS 14.0, *)
actor LiveAudioEngine: LiveAudioControlProtocol {
    static let ringTtlS: Double = 7200.0
    static let windowMaxS: Double = 18.0
    static let tickIntervalS: Double = 0.85
    static let silenceFlushS: Double = 0.75
    static let draftDebounceS: Double = 0.65

    private let llm: LLMClientProtocol
    private let speechURL: String
    private let logFn: @Sendable (String) -> Void
    private let onCaptionConfig: @Sendable (Bool, String, String, Bool, [String]) -> Void

    private(set) var active = false
    private(set) var paused = false
    private(set) var mode = "transcribe" // transcribe | translate | bilingual
    private(set) var targetLang = "en"
    private(set) var activeApps: [String] = []

    private var pttSttBusy = false
    private var agentBusy = false

    private let vad = SwiftSpeechVad()
    private var stitcher = LocalAgreementStitcher()
    private var preroll: [Int16] = []
    private var windowPcm: [Int16] = []
    private var inSpeech = false
    private var silentChunks = 0
    private var lastTickNs: UInt64 = 0
    private var sttInflight = false
    private var sttTask: Task<Void, Never>?

    private var committedSourceWindow = ""
    private var provisionalSourceWindow = ""
    private var translatedClauseCursor = 0
    private var frozenTranslations: [String] = []
    private var draftTranslation = ""
    private var lastDraftSrc = ""
    private var lastDraftNs: UInt64 = 0
    private var translateInflight = false
    private var translateTask: Task<Void, Never>?

    private var ring: [TranscriptEntry] = []
    private var lastActivityPushNs: UInt64 = 0

    init(
        llm: LLMClientProtocol,
        speechURL: String = "http://127.0.0.1:8091/v1/audio/transcriptions",
        logFn: @escaping @Sendable (String) -> Void = { _ in },
        onCaptionConfig: @escaping @Sendable (Bool, String, String, Bool, [String]) -> Void = { visible, mode, targetLang, paused, apps in
            Task { @MainActor in
                CaptionManager.shared.configure(visible: visible, mode: mode, targetLang: targetLang, paused: paused, apps: apps)
            }
        }
    ) {
        self.llm = llm
        self.speechURL = speechURL
        self.logFn = logFn
        self.onCaptionConfig = onCaptionConfig
    }

    func setPttBusy(_ busy: Bool) { pttSttBusy = busy }
    func setAgentBusy(_ busy: Bool) { agentBusy = busy }
    func lastApps() -> [String] { activeApps }

    func modeLabel() -> String {
        if !active { return "off" }
        if paused { return "paused" }
        return mode == "transcribe" ? "transcribe" : "\(mode):\(targetLang)"
    }

    func statusSummary() -> String? {
        guard active else { return nil }
        let st = paused ? "paused" : (mode == "transcribe" ? "transcribe" : "\(mode)->\(targetLang)")
        let appsStr = activeApps.isEmpty ? "" : " (\(activeApps.prefix(2).joined(separator: ", ")))"
        return "\(st)\(appsStr)"
    }

    func statusText() -> String {
        guard active else { return "Live captions are currently off." }
        let appsStr = activeApps.isEmpty ? "system audio" : activeApps.prefix(3).joined(separator: ", ")
        let st = paused ? "paused" : "active"
        if mode == "transcribe" {
            return "Live captions \(st) (original transcription, source: \(appsStr))."
        }
        return "Live captions \(st) (mode=\(mode), target=\(targetLang.uppercased()), source: \(appsStr))."
    }

    func start(mode: String = "transcribe", targetLang: String = "en") async -> [String: JSONValue] {
        let m = (mode == "transcribe" || mode == "translate" || mode == "bilingual") ? mode : "transcribe"
        let tl = normalizeLiveLangCode(targetLang, defaultCode: "en")
        let modeChanged = (m != self.mode) || (tl != self.targetLang)

        self.mode = m
        self.targetLang = tl
        self.paused = false

        if modeChanged {
            frozenTranslations.removeAll()
            draftTranslation = ""
            lastDraftSrc = ""
            translatedClauseCursor = 0
        }

        if !active {
            active = true
            resetWindowState()
            activeApps = prettyAudioAppNames(activeExternalOutputApps())
            AudioBusHub.shared.setLiveCaptionStreaming(true)
        }

        onCaptionConfig(true, self.mode, self.targetLang, self.paused, self.activeApps)
        logFn("[live_audio] started mode=\(self.mode) target_lang=\(self.targetLang) apps=\(self.activeApps)")
        return [
            "ok": .bool(true),
            "active": .bool(true),
            "mode": .string(self.mode),
            "target_lang": .string(self.targetLang),
            "apps": .array(self.activeApps.map { .string($0) }),
        ]
    }

    func stop() async -> [String: JSONValue] {
        active = false
        paused = false
        sttTask?.cancel(); sttTask = nil
        translateTask?.cancel(); translateTask = nil
        sttInflight = false
        translateInflight = false
        flushWindowToRing()
        resetWindowState()
        AudioBusHub.shared.setLiveCaptionStreaming(false)
        onCaptionConfig(false, mode, targetLang, false, [])
        logFn("[live_audio] stopped")
        return ["ok": .bool(true), "active": .bool(false)]
    }

    func toggle() async -> [String: JSONValue] {
        if active { return await stop() }
        return await start(mode: mode, targetLang: targetLang)
    }

    func setMode(_ newMode: String, targetLang newLang: String? = nil) async -> [String: JSONValue] {
        let tl = newLang ?? targetLang
        if !active {
            return await start(mode: newMode, targetLang: tl)
        }
        if newMode == "transcribe" || newMode == "translate" || newMode == "bilingual" {
            self.mode = newMode
        }
        self.targetLang = normalizeLiveLangCode(tl, defaultCode: "en")
        frozenTranslations.removeAll()
        draftTranslation = ""
        lastDraftSrc = ""
        translatedClauseCursor = 0
        onCaptionConfig(true, self.mode, self.targetLang, self.paused, self.activeApps)
        await pushCaptionRender()
        logFn("[live_audio] mode switched -> \(self.mode) (\(self.targetLang))")
        return ["ok": .bool(true), "active": .bool(true), "mode": .string(self.mode), "target_lang": .string(self.targetLang)]
    }

    func setPaused(_ p: Bool) async -> [String: JSONValue] {
        paused = p
        if paused {
            windowPcm.removeAll(keepingCapacity: true)
            inSpeech = false
            silentChunks = 0
        }
        let appsCopy = activeApps
        await MainActor.run {
            CaptionManager.shared.updateActivity(apps: appsCopy, paused: p)
        }
        logFn("[live_audio] paused=\(paused)")
        return ["ok": .bool(true), "paused": .bool(paused)]
    }

    func copyRecentToClipboard(seconds: Double = 300.0) async -> String {
        var text = recentTranscript(seconds: seconds, preferTranslated: mode != "transcribe")
        if text.isEmpty {
            text = [committedSourceWindow, provisionalSourceWindow].filter { !$0.isEmpty }.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if !text.isEmpty {
            let finalCopy = text
            await MainActor.run {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(finalCopy, forType: .string)
            }
        }
        return text
    }

    func recentTranscript(seconds: Double = 30.0, preferTranslated: Bool = false) -> String {
        let now = Date().timeIntervalSince1970
        let cutoff = now - max(1.0, min(Self.ringTtlS, seconds))
        pruneRing(now: now)
        var parts: [String] = []
        for entry in ring where entry.ts >= cutoff {
            if preferTranslated && !entry.translated.isEmpty {
                parts.append(entry.translated)
            } else if !entry.source.isEmpty {
                parts.append(entry.source)
            }
        }
        let liveTail = [committedSourceWindow, provisionalSourceWindow].filter { !$0.isEmpty }.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        if !liveTail.isEmpty {
            if preferTranslated && (!frozenTranslations.isEmpty || !draftTranslation.isEmpty) {
                var trParts = frozenTranslations
                if !draftTranslation.isEmpty { trParts.append(draftTranslation) }
                let tTail = trParts.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
                if !tTail.isEmpty { parts.append(tTail) }
            } else {
                parts.append(liveTail)
            }
        }
        return parts.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func pruneRing(now: Double) {
        let cutoff = now - Self.ringTtlS
        if let firstValid = ring.firstIndex(where: { $0.ts >= cutoff }) {
            if firstValid > 0 { ring.removeFirst(firstValid) }
        } else {
            ring.removeAll(keepingCapacity: true)
        }
        if ring.count > 2400 {
            ring.removeFirst(ring.count - 2400)
        }
    }

    private func appendRing(source: String, translated: String = "") {
        let s = source.trimmingCharacters(in: .whitespacesAndNewlines)
        let t = translated.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !s.isEmpty || !t.isEmpty else { return }
        let now = Date().timeIntervalSince1970
        pruneRing(now: now)
        ring.append(TranscriptEntry(ts: now, source: s, translated: t, apps: activeApps))
    }

    private func flushWindowToRing() {
        let src = [committedSourceWindow, provisionalSourceWindow].filter { !$0.isEmpty }.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        var trParts = frozenTranslations
        if !draftTranslation.isEmpty { trParts.append(draftTranslation) }
        let tr = trParts.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        if !src.isEmpty || !tr.isEmpty {
            appendRing(source: src, translated: tr)
        }
    }

    private func resetWindowState() {
        vad.reset()
        stitcher.reset()
        preroll.removeAll(keepingCapacity: true)
        windowPcm.removeAll(keepingCapacity: true)
        inSpeech = false
        silentChunks = 0
        lastTickNs = 0
        committedSourceWindow = ""
        provisionalSourceWindow = ""
        translatedClauseCursor = 0
        frozenTranslations.removeAll(keepingCapacity: true)
        draftTranslation = ""
        lastDraftSrc = ""
    }

    // MARK: - Direct In-Process Bus B 200ms PCM Ingest

    func feedPcm(_ samples: [Int16], rms: Float, apps: [String]) {
        guard active && !paused else { return }
        let cleanApps = prettyAudioAppNames(apps)
        let nowNs = DispatchTime.now().uptimeNanoseconds
        if cleanApps != activeApps {
            activeApps = cleanApps
            if nowNs &- lastActivityPushNs > 1_000_000_000 {
                lastActivityPushNs = nowNs
                let pausedCopy = paused
                Task { @MainActor in
                    CaptionManager.shared.updateActivity(apps: cleanApps, paused: pausedCopy)
                }
            }
        }

        let speech = vad.hasSpeech(samples: samples, rms: rms)
        if speech {
            if !inSpeech {
                inSpeech = true
                if !preroll.isEmpty {
                    windowPcm.append(contentsOf: preroll)
                    preroll.removeAll(keepingCapacity: true)
                }
            }
            silentChunks = 0
            windowPcm.append(contentsOf: samples)
        } else {
            if inSpeech {
                silentChunks += 1
                windowPcm.append(contentsOf: samples)
                if Double(silentChunks) * 0.2 >= Self.silenceFlushS {
                    inSpeech = false
                    silentChunks = 0
                    scheduleSttTick(flush: true, rotate: false)
                    return
                }
            } else {
                preroll.append(contentsOf: samples)
                if preroll.count > 4000 {
                    preroll.removeFirst(preroll.count - 4000)
                }
                return
            }
        }

        let winS = Double(windowPcm.count) / 16000.0
        if winS >= Self.windowMaxS {
            scheduleSttTick(flush: false, rotate: true)
            return
        }
        let elapsedS = Double(nowNs &- lastTickNs) / 1e9
        if winS >= 0.6 && (lastTickNs == 0 || elapsedS >= Self.tickIntervalS) {
            scheduleSttTick(flush: false, rotate: false)
        }
    }

    private func scheduleSttTick(flush: Bool, rotate: Bool) {
        guard active && !paused && !pttSttBusy else { return }
        if sttInflight && !flush && !rotate { return }
        guard windowPcm.count >= 3200 else { return }

        lastTickNs = DispatchTime.now().uptimeNanoseconds
        var pcmCopy = windowPcm
        if flush {
            windowPcm.removeAll(keepingCapacity: true)
        } else if rotate {
            let cut = findEnergyValleySample(windowPcm)
            let tail = Array(windowPcm[cut...])
            pcmCopy = Array(windowPcm[..<cut])
            windowPcm = tail
        }

        sttInflight = true
        sttTask = Task { [weak self] in
            await self?.runSttTick(pcmCopy, flush: flush, rotate: rotate)
        }
    }

    private func runSttTick(_ pcm: [Int16], flush: Bool, rotate: Bool) async {
        defer { sttInflight = false }
        guard active && !paused && !pttSttBusy else { return }
        do {
            let wav = encodeWav16kMono(pcm, padMs: 200, fadeMs: 15)
            let (hyp, _) = try await transcribeWavFast(wav, speechURL: speechURL)
            guard active && !paused else { return }

            if flush || rotate {
                let (_, committed, _) = stitcher.update(hyp, flush: true)
                committedSourceWindow = committed
                provisionalSourceWindow = ""
                if mode != "transcribe" && !committed.isEmpty {
                    await runTranslationPass(forceCommitAll: true)
                }
                flushWindowToRing()
                _ = stitcher.rotateWindow()
                committedSourceWindow = ""
                provisionalSourceWindow = ""
                translatedClauseCursor = 0
                draftTranslation = ""
                await pushCaptionRender()
                return
            }

            if hyp.isEmpty { return }
            let (_, committed, prov) = stitcher.update(hyp, flush: false)
            committedSourceWindow = committed
            provisionalSourceWindow = prov

            await pushCaptionRender()
            if mode != "transcribe" && !translateInflight {
                translateTask = Task { [weak self] in
                    await self?.runTranslationPass(forceCommitAll: false)
                }
            }
        } catch is CancellationError {
            return
        } catch {
            logFn("[live_audio] stt tick error: \(error.localizedDescription)")
        }
    }

    private func translateClause(_ text: String, context: String = "") async -> String {
        let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty, kHasWordCharRe.matches(clean) else { return "" }
        if looksAlreadyTargetLang(clean, targetLang: targetLang) {
            return clean
        }
        let langName = kLastaLangNames[targetLang] ?? targetLang
        let sysMsg = "You are a literal subtitle translator to \(langName). Output ONLY the final \(langName) text. If the input is already in \(langName), output it verbatim. Never explain or comment."
        let userMsg = context.isEmpty ? clean : "Previous context (do NOT repeat): \(String(context.suffix(180)))\nSegment:\n\(clean)"
        let wordCount = clean.split(whereSeparator: \.isWhitespace).count
        let maxTok = max(48, min(128, wordCount * 3 + 16))
        do {
            var out = try await llm.completeStateless(
                messages: [
                    ["role": .string("system"), "content": .string(sysMsg)],
                    ["role": .string("user"), "content": .string(userMsg)],
                ],
                maxTokens: maxTok,
                temperature: 0.0,
                timeout: 6.0
            )
            out = out.trimmingCharacters(in: .whitespacesAndNewlines)
            if out.contains("\n\n") {
                let lines = out.components(separatedBy: .newlines).map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
                if let last = lines.last { out = last }
            }
            return out.trimmingCharacters(in: CharacterSet(charactersIn: "\"")).trimmingCharacters(in: .whitespacesAndNewlines)
        } catch {
            logFn("[live_audio] translate error: \(error.localizedDescription)")
            return ""
        }
    }

    private func runTranslationPass(forceCommitAll: Bool) async {
        guard active && !paused && mode != "transcribe" else { return }
        if translateInflight && !forceCommitAll { return }
        translateInflight = true
        defer { translateInflight = false }

        let committedSrc = committedSourceWindow
        let provSrc = provisionalSourceWindow
        let ctx = frozenTranslations.suffix(2).joined(separator: " ")

        let safeCursor = min(translatedClauseCursor, committedSrc.count)
        let startIdx = committedSrc.index(committedSrc.startIndex, offsetBy: safeCursor)
        var rawRem = String(committedSrc[startIdx...])
        let trimmedLead = rawRem.drop(while: { $0.isWhitespace })
        let leadWs = rawRem.count - trimmedLead.count
        if leadWs > 0 {
            translatedClauseCursor = min(committedSrc.count, safeCursor + leadWs)
            rawRem = String(trimmedLead)
        }
        if !rawRem.isEmpty && !kHasWordCharRe.matches(rawRem) {
            translatedClauseCursor = committedSrc.count
            rawRem = ""
        }

        let untranslated = rawRem.trimmingCharacters(in: .whitespacesAndNewlines)
        if !untranslated.isEmpty {
            var shouldFreeze = forceCommitAll
            var splitCharCount = rawRem.count
            if !shouldFreeze {
                let matches = kSentenceEndRe.allMatches(rawRem)
                if let lastMatch = matches.last {
                    let ns = rawRem as NSString
                    let prefix = ns.substring(to: lastMatch.range.location + lastMatch.range.length)
                    splitCharCount = prefix.count
                    shouldFreeze = true
                } else if untranslated.split(whereSeparator: \.isWhitespace).count >= 12 {
                    shouldFreeze = true
                }
            }
            if shouldFreeze {
                let chunk = String(rawRem.prefix(splitCharCount)).trimmingCharacters(in: .whitespacesAndNewlines)
                if !chunk.isEmpty && kHasWordCharRe.matches(chunk) && !agentBusy {
                    let tr = await translateClause(chunk, context: ctx)
                    if !tr.isEmpty {
                        frozenTranslations.append(tr)
                        if frozenTranslations.count > 12 { frozenTranslations.removeFirst(frozenTranslations.count - 12) }
                        translatedClauseCursor = min(committedSrc.count, translatedClauseCursor + splitCharCount)
                        draftTranslation = ""
                        await pushCaptionRender()
                    }
                }
            }
        }

        if forceCommitAll || agentBusy { return }
        let postCursor = min(translatedClauseCursor, committedSrc.count)
        let remAfter = String(committedSrc.dropFirst(postCursor)).trimmingCharacters(in: .whitespacesAndNewlines)
        let tailSrc = [remAfter, provSrc].filter { !$0.isEmpty }.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        let nowNs = DispatchTime.now().uptimeNanoseconds
        let elapsedS = Double(nowNs &- lastDraftNs) / 1e9
        if !tailSrc.isEmpty
            && tailSrc != lastDraftSrc
            && tailSrc.split(whereSeparator: \.isWhitespace).count >= 2
            && (lastDraftNs == 0 || elapsedS >= Self.draftDebounceS) {
            lastDraftSrc = tailSrc
            lastDraftNs = nowNs
            let trDraft = await translateClause(tailSrc, context: frozenTranslations.suffix(2).joined(separator: " "))
            if !trDraft.isEmpty && active {
                draftTranslation = trDraft
                await pushCaptionRender()
            }
        }
    }

    private func pushCaptionRender() async {
        guard active else { return }
        let recentRingSrc = ring.suffix(3).map { $0.source }.filter { !$0.isEmpty }.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        let srcCommitted = [recentRingSrc, committedSourceWindow].filter { !$0.isEmpty }.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        let srcProv = provisionalSourceWindow.trimmingCharacters(in: .whitespacesAndNewlines)
        let fullSrc = [srcCommitted, srcProv].filter { !$0.isEmpty }.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)

        let modeCopy = mode
        let langCopy = targetLang

        if modeCopy == "transcribe" {
            await MainActor.run {
                CaptionManager.shared.updateText(committed: srcCommitted, provisional: srcProv, source: "", mode: modeCopy, targetLang: langCopy)
            }
            return
        }

        let recentRingTr = ring.suffix(3).map { $0.translated }.filter { !$0.isEmpty }.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        let frozenJoined = frozenTranslations.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        let trCommitted = [recentRingTr, frozenJoined].filter { !$0.isEmpty }.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        var trProv = draftTranslation.trimmingCharacters(in: .whitespacesAndNewlines)
        if trCommitted.isEmpty && trProv.isEmpty && !fullSrc.isEmpty {
            trProv = fullSrc
        }
        let finalSrc = (modeCopy == "bilingual") ? fullSrc : ""
        let finalProv = trProv
        await MainActor.run {
            CaptionManager.shared.updateText(committed: trCommitted, provisional: finalProv, source: finalSrc, mode: modeCopy, targetLang: langCopy)
        }
    }
}

// MARK: - Continuous Always-Listening Hands-Free Engine (Bus A AEC3 -> SwiftSpeechVad -> Parakeet)

private let kTrailConjRe = LastaRegex(
    #"\b(?:and|or|but|so|because|that|which|to|of|in|on|for|with|from|the|a|an|uh|um|like|if|when)\s*$"#,
    options: [.caseInsensitive]
)
private let kNoiseOnlyRe = LastaRegex(#"^(?:uh+|um+|hm+|mm+|ah+|oh+|eh+|shh+|[\W_]+)$"#, options: [.caseInsensitive])
private let kEndPunctStripRe = LastaRegex(#"[.!?]+$"#)

private let kConfirmQuickWords: Set<String> = [
    "yes", "yeah", "yep", "allow", "approve", "go ahead", "sure", "ok", "okay", "no", "nope", "deny", "cancel", "stop",
]
private let kQuickControlWords: Set<String> = [
    "stop", "cancel", "stop listening", "turn off always listening", "mute", "unmute", "pause", "play", "resume", "volume up", "volume down",
]

func looksCompleteTurn(_ text: String, confirming: Bool = false) -> Bool {
    let s = text.trimmingCharacters(in: .whitespacesAndNewlines)
    if s.isEmpty { return true }
    let low = kEndPunctStripRe.replacing(s, with: "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    if confirming && kConfirmQuickWords.contains(low) { return true }
    if kQuickControlWords.contains(low) { return true }
    if kTrailConjRe.matches(s) { return false }
    if let last = s.last, last == "." || last == "?" || last == "!" {
        return true
    }
    return false
}

struct AlwaysListenMeta: Sendable {
    let sttMs: Double
    let audioS: Double
    let peakRms: Float
    let mic: String
    let aecActive: Bool
    let aecErleDb: Float
}

actor AlwaysListenEngine {
    static let prerollSamples = 7680        // 480ms @ 16kHz
    static let maxUttSamples = 16000 * 45   // 45s safety cap
    static let chunkS: Double = 0.16        // 2560 samples
    static let shortPauseS: Double = 0.64   // 4 silent chunks
    static let longPauseS: Double = 1.85    // max hold on unfinished fragment

    private let speechURL: String
    private let onSpeechStart: (@Sendable () async -> Void)?
    private let onSpeechAbort: (@Sendable () async -> Void)?
    private let onUtterance: (@Sendable (String, AlwaysListenMeta) async -> Void)?
    private let onSttBusy: (@Sendable (Bool) async -> Void)?
    private let logFn: @Sendable (String) -> Void

    private let vad = SwiftSpeechVad()
    private var vadOverride: (@Sendable ([Int16], Float) -> Float)?
    private var sttOverride: (@Sendable (Data) async throws -> (String, Double))?

    private(set) var active = false
    private(set) var confirming = false
    private var preroll: [Int16] = []
    private var uttPcm: [Int16] = []
    private var onsetBuf: [Int16] = []
    private var inSpeech = false
    private var onsetStreak = 0
    private var silentChunks = 0
    private var peakRms: Float = 0.0
    private var lastMic = ""
    private var lastAecActive = false
    private var lastAecErleDb: Float = 0.0
    private var checkedShortPause = false
    private var sttInflight = false
    private var sttTask: Task<Void, Never>?
    private var utteranceGen = 0
    private var suppressedByPtt = false

    init(
        speechURL: String = "http://127.0.0.1:8091/v1/audio/transcriptions",
        onSpeechStart: (@Sendable () async -> Void)? = nil,
        onSpeechAbort: (@Sendable () async -> Void)? = nil,
        onUtterance: (@Sendable (String, AlwaysListenMeta) async -> Void)? = nil,
        onSttBusy: (@Sendable (Bool) async -> Void)? = nil,
        logFn: @escaping @Sendable (String) -> Void = { _ in }
    ) {
        self.speechURL = speechURL
        self.onSpeechStart = onSpeechStart
        self.onSpeechAbort = onSpeechAbort
        self.onUtterance = onUtterance
        self.onSttBusy = onSttBusy
        self.logFn = logFn
    }

    func setTestOverrides(
        vad: (@Sendable ([Int16], Float) -> Float)?,
        stt: (@Sendable (Data) async throws -> (String, Double))?
    ) {
        self.vadOverride = vad
        self.sttOverride = stt
    }

    func setConfirming(_ c: Bool) { confirming = c }

    func setSuppressedByPtt(_ suppressed: Bool) {
        suppressedByPtt = suppressed
        if suppressed {
            resetUtterance()
        }
    }

    func setActive(_ a: Bool) {
        active = a
        if !a { suppressedByPtt = false }
        resetUtterance()
        logFn("[always_listen] active=\(active)")
    }

    func resetUtterance() {
        utteranceGen &+= 1
        sttTask?.cancel(); sttTask = nil
        sttInflight = false
        vad.reset()
        preroll.removeAll(keepingCapacity: true)
        uttPcm.removeAll(keepingCapacity: true)
        onsetBuf.removeAll(keepingCapacity: true)
        inSpeech = false
        onsetStreak = 0
        silentChunks = 0
        peakRms = 0.0
        checkedShortPause = false
    }

    /// Direct in-process 160ms AEC3-cleaned mic chunk ingestion from `AudioBusHub`.
    func feedPcm(_ samples: [Int16], rms: Float, aecActive: Bool, aecErleDb: Float, micName: String) {
        guard active && !suppressedByPtt else { return }
        if !micName.isEmpty { lastMic = micName }
        lastAecActive = aecActive
        lastAecErleDb = aecErleDb

        let prob = vadOverride?(samples, rms) ?? vad.speechProb(samples: samples, rms: rms)
        let isSpeech = (rms >= 0.0028 && prob >= 0.55) || (rms >= 0.0042 && prob >= 0.50)
        let strongOnset = (rms >= 0.0065 && prob >= 0.72)

        if !inSpeech {
            if isSpeech {
                onsetStreak += 1
                onsetBuf.append(contentsOf: samples)
                if rms > peakRms { peakRms = rms }
                if strongOnset || onsetStreak >= 2 {
                    inSpeech = true
                    silentChunks = 0
                    checkedShortPause = false
                    uttPcm = preroll
                    uttPcm.append(contentsOf: onsetBuf)
                    preroll.removeAll(keepingCapacity: true)
                    onsetBuf.removeAll(keepingCapacity: true)
                    onsetStreak = 0
                    if let cb = onSpeechStart { Task { await cb() } }
                }
                return
            }
            if !onsetBuf.isEmpty {
                preroll.append(contentsOf: onsetBuf)
                onsetBuf.removeAll(keepingCapacity: true)
            }
            onsetStreak = 0
            peakRms = 0.0
            preroll.append(contentsOf: samples)
            if preroll.count > Self.prerollSamples {
                preroll.removeFirst(preroll.count - Self.prerollSamples)
            }
            return
        }

        uttPcm.append(contentsOf: samples)
        if rms > peakRms { peakRms = rms }

        if uttPcm.count >= Self.maxUttSamples {
            dispatchEndpoint(forceCommit: true)
            return
        }

        if isSpeech {
            silentChunks = 0
            checkedShortPause = false
            if let t = sttTask {
                t.cancel()
                sttTask = nil
                sttInflight = false
            }
            return
        }

        silentChunks += 1
        let silS = Double(silentChunks) * Self.chunkS
        if silS >= Self.longPauseS {
            dispatchEndpoint(forceCommit: true)
        } else if silS >= Self.shortPauseS && !checkedShortPause && !sttInflight {
            checkedShortPause = true
            dispatchEndpoint(forceCommit: false)
        }
    }

    private func dispatchEndpoint(forceCommit: Bool) {
        if sttInflight && !forceCommit { return }
        sttTask?.cancel()

        let pcmSnap = uttPcm
        let peakSnap = peakRms
        let durS = Double(pcmSnap.count) / 16000.0
        let gen = utteranceGen

        if forceCommit {
            inSpeech = false
            silentChunks = 0
            checkedShortPause = false
            uttPcm.removeAll(keepingCapacity: true)
            peakRms = 0.0
        }

        if durS < 0.25 || peakSnap < 0.0026 {
            if forceCommit, let cb = onSpeechAbort { Task { await cb() } }
            return
        }

        sttInflight = true
        sttTask = Task { [weak self] in
            await self?.runEndpointStt(pcmSnap, durS: durS, peakRms: peakSnap, forceCommit: forceCommit, gen: gen)
        }
    }

    private func runEndpointStt(_ pcm: [Int16], durS: Double, peakRms: Float, forceCommit: Bool, gen: Int) async {
        if let busyCb = onSttBusy { await busyCb(true) }
        defer {
            sttInflight = false
            if let busyCb = onSttBusy { Task { await busyCb(false) } }
        }
        do {
            let leveled = normalizePcmForStt(pcm)
            let wav = encodeWav16kMono(leveled, padMs: 0, fadeMs: 10)
            let (text, sttMs): (String, Double)
            if let ov = sttOverride {
                (text, sttMs) = try await ov(wav)
            } else {
                (text, sttMs) = try await transcribeWavFast(wav, speechURL: speechURL)
            }
            guard active && gen == utteranceGen else { return }

            let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if clean.isEmpty || kNoiseOnlyRe.matches(clean) {
                if forceCommit, let cb = onSpeechAbort { Task { await cb() } }
                return
            }

            if !forceCommit {
                if silentChunks == 0 { return }
                if !looksCompleteTurn(clean, confirming: confirming) {
                    return
                }
                inSpeech = false
                silentChunks = 0
                checkedShortPause = false
                uttPcm.removeAll(keepingCapacity: true)
                self.peakRms = 0.0
            }

            let meta = AlwaysListenMeta(
                sttMs: (sttMs * 10.0).rounded() / 10.0,
                audioS: (durS * 100.0).rounded() / 100.0,
                peakRms: peakRms,
                mic: lastMic,
                aecActive: lastAecActive,
                aecErleDb: (lastAecErleDb * 10.0).rounded() / 10.0
            )
            if let cb = onUtterance {
                Task { await cb(clean, meta) }
            }
        } catch is CancellationError {
            return
        } catch {
            logFn("[always_listen] stt error: \(error.localizedDescription)")
            if forceCommit, let cb = onSpeechAbort { Task { await cb() } }
        }
    }
}
