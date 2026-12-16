// Lasta — Push-to-Talk & Ergonomic Trigger Engine (Backed by Unified 2-Bus AudioBusHub)
//
// Triggers (zero macOS / international keyboard layout conflicts):
//   - Hold Right ⌘ (kVK_RightCommand = 54, bit 0x10): chord-safe PTT (any other key cancels silently)
//   - Double-Tap Right ⌘ (<=260ms tap, <=480ms gap): Toggle Continuous Always-Listening Mode ON/OFF
//       (Bus A WebRTC AEC3 stays active, auto-detects speech & sends turn after turn hands-free!)
//   - ⌥Space (Carbon.RegisterEventHotKey, swallows \u00A0, works in Secure Input):
//       Tap <200ms -> Quick-Type bar (with ↑ last-transcript edit)
//       Hold >=200ms -> Push-to-Talk
//   - Context-Smart Vim-Safe Single Esc: cancels active recording / streaming / confirming / drawings,
//       passes 100% straight through to Vim / Ghostty when idle or viewing a settled card / live captions!

import AppKit
import Carbon
import CoreGraphics
import Foundation

// MARK: - Shared Carbon HotKey Hub (Single App Event Handler)

@MainActor
final class CarbonHotKeyHub {
    static let shared = CarbonHotKeyHub()

    private struct Binding {
        let ref: EventHotKeyRef
        let onPress: @MainActor () -> Void
        let onRelease: (@MainActor () -> Void)?
    }

    private var handlerRef: EventHandlerRef?
    private var bindings: [UInt32: Binding] = [:]
    private let signature: OSType = 0x534B5944 // 'SKYD'

    private init() {}

    private func installHandlerIfNeeded() {
        guard handlerRef == nil else { return }
        var specs = [
            EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed)),
            EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyReleased))
        ]
        let cb: EventHandlerUPP = { _, eventRef, _ in
            guard let eventRef else { return noErr }
            var hkID = EventHotKeyID()
            let st = GetEventParameter(
                eventRef,
                EventParamName(kEventParamDirectObject),
                EventParamType(typeEventHotKeyID),
                nil,
                MemoryLayout<EventHotKeyID>.size,
                nil,
                &hkID
            )
            guard st == noErr else { return noErr }
            let kind = GetEventKind(eventRef)
            let id = hkID.id
            Task { @MainActor in
                CarbonHotKeyHub.shared.dispatch(id: id, pressed: kind == UInt32(kEventHotKeyPressed))
            }
            return noErr
        }
        InstallEventHandler(GetApplicationEventTarget(), cb, 2, &specs, nil, &handlerRef)
    }

    private func dispatch(id: UInt32, pressed: Bool) {
        guard let b = bindings[id] else { return }
        if pressed { b.onPress() } else { b.onRelease?() }
    }

    @discardableResult
    func register(
        id: UInt32,
        keyCode: UInt32,
        modifiers: UInt32,
        onPress: @escaping @MainActor () -> Void,
        onRelease: (@MainActor () -> Void)? = nil
    ) -> Bool {
        unregister(id: id)
        installHandlerIfNeeded()
        var ref: EventHotKeyRef?
        let hkID = EventHotKeyID(signature: signature, id: id)
        let st = RegisterEventHotKey(keyCode, modifiers, hkID, GetApplicationEventTarget(), 0, &ref)
        guard st == noErr, let validRef = ref else { return false }
        bindings[id] = Binding(ref: validRef, onPress: onPress, onRelease: onRelease)
        return true
    }

    func unregister(id: UInt32) {
        if let b = bindings.removeValue(forKey: id) {
            UnregisterEventHotKey(b.ref)
        }
    }

    func unregisterAll() {
        for (_, b) in bindings { UnregisterEventHotKey(b.ref) }
        bindings.removeAll()
    }
}

// MARK: - Keep-Alive Parakeet ANE Client (Supports /v1/audio/transcriptions & Raw /transcribe)

final class ParakeetHttpClient: @unchecked Sendable {
    static let shared = ParakeetHttpClient()
    private let session: URLSession

    init() {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 25.0
        cfg.timeoutIntervalForResource = 30.0
        cfg.httpMaximumConnectionsPerHost = 2
        self.session = URLSession(configuration: cfg)
    }

    static var defaultModel: String {
        LastaAudioPrefs.shared.sttModel
    }

    func transcribeWav(_ wav: Data, endpoint: String, model: String? = nil) async throws -> (text: String, sttMs: Double) {
        let activeModel = model ?? Self.defaultModel
        guard let url = URL(string: endpoint) else {
            throw NSError(domain: "stt", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid STT URL"])
        }
        let boundary = "LastaBoundary\(UUID().uuidString.replacingOccurrences(of: "-", with: ""))"
        var body = Data(capacity: wav.count + 256)
        let head = "--\(boundary)\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n\(activeModel)\r\n" +
                   "--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        body.append(contentsOf: head.utf8)
        body.append(wav)
        body.append(contentsOf: "\r\n--\(boundary)--\r\n".utf8)

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        req.httpBody = body

        let t0 = DispatchTime.now().uptimeNanoseconds
        let respData: Data
        let resp: URLResponse
        do {
            (respData, resp) = try await session.data(for: req)
        } catch let urlErr as URLError where urlErr.code == .timedOut {
            throw NSError(domain: "stt", code: -2, userInfo: [
                NSLocalizedDescriptionKey: "Local STT timed out at \(endpoint) (model may still be loading)"
            ])
        } catch {
            throw NSError(domain: "stt", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "Local STT server unreachable at \(endpoint) (\(error.localizedDescription))"
            ])
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6

        guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
            let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
            throw NSError(domain: "stt", code: code, userInfo: [NSLocalizedDescriptionKey: "STT server HTTP \(code)"])
        }
        guard let obj = (try? JSONSerialization.jsonObject(with: respData)) as? [String: Any] else {
            throw NSError(domain: "stt", code: 2, userInfo: [NSLocalizedDescriptionKey: "Invalid JSON from STT server"])
        }
        let text = ((obj["text"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        return (text, ms)
    }

    func transcribeSamples(_ samples: [Int16], endpoint: String, model: String? = nil, padMs: Int = 0) async throws -> (text: String, sttMs: Double) {
        let leveled = normalizePcmForStt(samples)
        let wav = encodeWav16kMono(leveled, padMs: padMs, fadeMs: 10)
        return try await transcribeWav(wav, endpoint: endpoint, model: model)
    }
}

// MARK: - Split Keyboard-Only .defaultTap + PTT Controller

private let kRightCommandKeyCode: CGKeyCode = 54
private let kRightCommandDeviceMask: UInt64 = 0x10 // NX_DEVICERCMDKEYMASK
private let kOptSpaceHotKeyID: UInt32 = 1

@available(macOS 14.0, *)
@MainActor
final class PttController {
    static let shared = PttController()

    private let audio = AudioBusHub.shared
    private let stt = ParakeetHttpClient.shared

    private var enabled = false
    private(set) var speechURL = "http://127.0.0.1:8091/v1/audio/transcriptions"

    // Lock-protected keyboard tap & state (non-isolated @unchecked Sendable, <5us O(1) in tap callback)
    private final class KbTapBox: @unchecked Sendable {
        let lock = NSLock()
        var enabled = false
        var rightCmdHeld = false
        var rightCmdChordAborted = false
        var rightCmdDownNs: UInt64 = 0
        var swallowTrailingSpace = false
        var optSpaceHeld = false
        var tap: CFMachPort?
        var source: CFRunLoopSource?
        var runLoop: CFRunLoop?
        var thread: Thread?

        func setEnabled(_ v: Bool) { lock.lock(); enabled = v; lock.unlock() }
        func setRightCmdHeld(_ v: Bool) { lock.lock(); rightCmdHeld = v; lock.unlock() }
        func setOptSpaceHeld(_ v: Bool) { lock.lock(); optSpaceHeld = v; lock.unlock() }

        func startIfNeeded() -> Bool {
            lock.lock()
            if tap != nil { lock.unlock(); return true }
            lock.unlock()

            let mask: CGEventMask = (1 << CGEventType.keyDown.rawValue)
                | (1 << CGEventType.keyUp.rawValue)
                | (1 << CGEventType.flagsChanged.rawValue)
            let refcon = Unmanaged.passUnretained(self).toOpaque()
            let cb: CGEventTapCallBack = { _, type, event, rawRef in
                guard let rawRef else { return Unmanaged.passUnretained(event) }
                let box = Unmanaged<KbTapBox>.fromOpaque(rawRef).takeUnretainedValue()
                if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                    box.lock.lock()
                    let port = box.tap
                    box.lock.unlock()
                    if let port { CGEvent.tapEnable(tap: port, enable: true) }
                    return Unmanaged.passUnretained(event)
                }
                if gSynthetic.isSyntheticEvent(event) { return Unmanaged.passUnretained(event) }

                let kc = CGKeyCode(event.getIntegerValueField(.keyboardEventKeycode))
                let flags = event.flags
                let rawFlags = flags.rawValue

                box.lock.lock()
                let isOn = box.enabled
                let rHeld = box.rightCmdHeld
                let swallowSp = box.swallowTrailingSpace
                let optSpHeld = box.optSpaceHeld
                box.lock.unlock()

                guard isOn else { return Unmanaged.passUnretained(event) }

                // 1. Context-Smart Vim-Safe Single Esc (consumed ONLY when ephemeral Lasta state is active!)
                if type == .keyDown && kc == 53 && flags.intersection([.maskCommand, .maskControl, .maskAlternate, .maskShift]).isEmpty {
                    if gOwnWindows.shouldConsumeSingleEsc() {
                        Task { @MainActor in PttController.shared.handleSmartEscape() }
                        return nil
                    }
                    return Unmanaged.passUnretained(event)
                }

                // 2. Swallow trailing Space autorepeat/keyUp if Option lifted before Space during ⌥Space
                if kc == 49 && (swallowSp || optSpHeld) {
                    if type == .keyUp {
                        box.lock.lock()
                        box.swallowTrailingSpace = false
                        box.optSpaceHeld = false
                        box.lock.unlock()
                        Task { @MainActor in PttController.shared.onOptSpaceReleased() }
                        return nil
                    }
                    if type == .keyDown { return nil }
                }

                // 3. If user lifts Option while holding ⌥Space, stop PTT and arm trailing-Space swallow
                if type == .flagsChanged && optSpHeld && !flags.contains(.maskAlternate) {
                    box.lock.lock()
                    box.optSpaceHeld = false
                    box.swallowTrailingSpace = true
                    box.lock.unlock()
                    Task { @MainActor in PttController.shared.onOptSpaceReleased() }
                    return Unmanaged.passUnretained(event)
                }

                // 4. Solo Right ⌘ (kVK_RightCommand = 54, device bit 0x10)
                if type == .flagsChanged && kc == kRightCommandKeyCode {
                    let rightDown = (rawFlags & kRightCommandDeviceMask) != 0
                    let otherMods = !flags.intersection([.maskControl, .maskAlternate, .maskShift]).isEmpty
                        || (rawFlags & 0x08) != 0
                    if rightDown && !rHeld && !otherMods {
                        let downNs = DispatchTime.now().uptimeNanoseconds
                        box.lock.lock()
                        box.rightCmdHeld = true
                        box.rightCmdChordAborted = false
                        box.rightCmdDownNs = downNs
                        box.lock.unlock()
                        Task { @MainActor in PttController.shared.onRightCmdDown(downNs: downNs) }
                    } else if !rightDown && rHeld {
                        let upNs = DispatchTime.now().uptimeNanoseconds
                        box.lock.lock()
                        box.rightCmdHeld = false
                        let aborted = box.rightCmdChordAborted
                        let downNs = box.rightCmdDownNs
                        box.rightCmdChordAborted = false
                        box.lock.unlock()
                        let heldSec = Double(upNs >= downNs ? (upNs - downNs) : 0) / 1e9
                        Task { @MainActor in PttController.shared.onRightCmdUp(chordAborted: aborted, heldSeconds: heldSec, upNs: upNs) }
                    }
                    return Unmanaged.passUnretained(event)
                }

                // 5. Chord protection: any other keyDown/modifier while Right ⌘ is held cancels PTT silently!
                if rHeld && (type == .keyDown || (type == .flagsChanged && kc != kRightCommandKeyCode)) {
                    box.lock.lock()
                    box.rightCmdChordAborted = true
                    box.lock.unlock()
                    Task { @MainActor in PttController.shared.onRightCmdChordCancelled() }
                }

                return Unmanaged.passUnretained(event)
            }

            guard let port = CGEvent.tapCreate(
                tap: .cgSessionEventTap,
                place: .headInsertEventTap,
                options: .defaultTap,
                eventsOfInterest: mask,
                callback: cb,
                userInfo: refcon
            ) else {
                return false
            }
            let src = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, port, 0)
            lock.lock()
            self.tap = port
            self.source = src
            lock.unlock()

            let thr = Thread { [weak self] in
                guard let self else { return }
                self.lock.lock()
                let srcLocal = self.source
                let portLocal = self.tap
                self.lock.unlock()
                guard let srcLocal, let portLocal else { return }
                let rl = CFRunLoopGetCurrent()
                self.lock.lock()
                self.runLoop = rl
                self.lock.unlock()
                CFRunLoopAddSource(rl, srcLocal, .commonModes)
                CGEvent.tapEnable(tap: portLocal, enable: true)
                CFRunLoopRun()
            }
            thr.name = "lasta.ptt.kbtap"
            lock.lock()
            self.thread = thr
            lock.unlock()
            thr.start()
            return true
        }

        func stop() {
            lock.lock()
            let port = tap
            let rl = runLoop
            tap = nil; source = nil; runLoop = nil; thread = nil
            lock.unlock()
            if let port { CGEvent.tapEnable(tap: port, enable: false) }
            if let rl { CFRunLoopStop(rl) }
        }
    }
    private let kbBox = KbTapBox()

    // MainActor PTT state machine
    private enum PttSource { case none, rightCmd, optSpace }
    private var activeSource: PttSource = .none
    private(set) var alwaysListening = false
    private var lastSoloRightCmdTapNs: UInt64 = 0
    private var pillShowTimer: Timer?
    private var optSpaceHoldTimer: Timer?
    private var watchdogTimer: Timer?
    private var activeTranscribeTask: Task<Void, Never>?
    var onAlwaysListeningChanged: ((Bool) -> Void)?

    private init() {
        audio.onMicLevel = { rms in
            Task { @MainActor in
                HudManager.shared.updateAudioLevel(rms)
            }
        }
    }

    func configure(enabled: Bool, speechURL: String?, autoSystemTap: Bool = true) -> [String: Any] {
        if let u = speechURL, !u.isEmpty { self.speechURL = u }
        self.enabled = enabled
        kbBox.setEnabled(enabled)
        audio.configure(autoSystemTap: enabled && autoSystemTap)

        if enabled {
            let tapOK = kbBox.startIfNeeded()
            let hkOK = CarbonHotKeyHub.shared.register(
                id: kOptSpaceHotKeyID,
                keyCode: UInt32(kVK_Space),
                modifiers: UInt32(optionKey),
                onPress: { [weak self] in self?.onOptSpacePressed() },
                onRelease: { [weak self] in self?.onOptSpaceReleased() }
            )
            let outInfo = readOutputRouteInfo()
            return [
                "ok": true,
                "enabled": true,
                "kb_tap": tapOK,
                "opt_space_hotkey": hkOK,
                "clamshell_closed": isClamshellClosed(),
                "selected_mic": selectBestInputDevice()?.name ?? "none",
                "output_name": outInfo?.name ?? "none",
                "aec_engine": "webrtc-aec3-stereo-miso"
            ]
        } else {
            stop()
            return ["ok": true, "enabled": false]
        }
    }

    func stop() {
        setAlwaysListening(false, announce: false)
        cancelActivePtt(hideHud: false)
        enabled = false
        kbBox.setEnabled(false)
        CarbonHotKeyHub.shared.unregister(id: kOptSpaceHotKeyID)
        kbBox.stop()
        audio.stopAll()
    }

    func setAlwaysListening(_ active: Bool, announce: Bool = true) {
        guard active != alwaysListening else { return }
        alwaysListening = active
        if active {
            cancelActivePtt(hideHud: false)
            audio.setAlwaysListening(true)
            if announce {
                HudManager.shared.showToast("Always Listening · 2× Right ⌘ off", icon: "waveform.circle.fill", duration: 2.2)
            }
        } else {
            audio.setAlwaysListening(false)
            if announce {
                HudManager.shared.showToast("Always Listening Off", icon: "mic.slash.circle", duration: 1.6)
            }
        }
        onAlwaysListeningChanged?(active)
        gOut.write(["event": "hands_free_mode", "active": active])
    }

    /// Live diagnostic & acoustic benchmark probe (captures raw_mic, aec_mic, sys_ref tracks simultaneously!).
    func probe(recordSeconds: Double, transcribe: Bool, savePrefix: String? = nil) async -> [String: Any] {
        let closed = isClamshellClosed()
        let mic = selectBestInputDevice()
        let outInfo = readOutputRouteInfo()
        var out: [String: Any] = [
            "ok": mic != nil,
            "clamshell_closed": closed,
            "mic_name": mic?.name ?? "",
            "mic_uid": mic?.uid ?? "",
            "mic_bluetooth": mic?.isBluetooth ?? false,
            "mic_internal": mic?.isInternalMic ?? false,
            "output_name": outInfo?.name ?? "",
            "output_volume_db": Double(outInfo?.volumeDb ?? 0),
            "output_muted": outInfo?.isMuted ?? false,
            "aec_engine": "webrtc-aec3-stereo-miso"
        ]
        if recordSeconds > 0, mic != nil {
            let wantDebug = (savePrefix != nil && !savePrefix!.isEmpty) || true
            let startedMic = audio.beginRecordingSync(captureDebug: wantDebug)
            out["started_mic"] = startedMic?.name ?? ""
            try? await Task.sleep(nanoseconds: UInt64(max(0.1, min(15.0, recordSeconds)) * 1_000_000_000))
            let res: UtteranceCaptureResult = await withCheckedContinuation { cont in
                audio.finishRecording(tailMs: 30) { r in cont.resume(returning: r) }
            }
            out["samples"] = res.cleanPcm.count
            out["duration_s"] = Double(res.cleanPcm.count) / 16000.0
            out["peak_rms"] = Double(res.peakRMS)
            out["raw_peak_rms"] = Double(res.rawPeakRMS)
            out["ref_peak_rms"] = Double(res.refPeakRMS)
            out["aec_active"] = res.aecActive
            out["aec_erle_db"] = Double(res.aecErleDb)

            // Compute exact measured ERLE across active second half of clip (after convergence)
            if res.rawPcm.count == res.cleanPcm.count && res.rawPcm.count > 3200 {
                let half = res.rawPcm.count / 2
                var rawPow: Double = 0, cleanPow: Double = 0
                for i in half..<res.rawPcm.count {
                    let rv = Double(res.rawPcm[i]) / 32768.0
                    let cv = Double(res.cleanPcm[i]) / 32768.0
                    rawPow += rv * rv
                    cleanPow += cv * cv
                }
                let erleMeas = 10.0 * log10(max(1e-12, rawPow) / max(1e-12, cleanPow))
                out["measured_erle_db"] = (erleMeas * 10.0).rounded() / 10.0
            }

            if let prefix = savePrefix, !prefix.isEmpty {
                let cleanWav = encodeWav16kMono(res.cleanPcm, padMs: 150, fadeMs: 10)
                let rawWav = encodeWav16kMono(res.rawPcm, padMs: 150, fadeMs: 10)
                let refWav = encodeWav16kMono(res.refPcm, padMs: 150, fadeMs: 10)
                try? cleanWav.write(to: URL(fileURLWithPath: "\(prefix)_clean.wav"))
                try? rawWav.write(to: URL(fileURLWithPath: "\(prefix)_raw.wav"))
                try? refWav.write(to: URL(fileURLWithPath: "\(prefix)_ref.wav"))
                out["saved_prefix"] = prefix
            }

            if transcribe && !res.cleanPcm.isEmpty {
                do {
                    let sttRes = try await stt.transcribeSamples(res.cleanPcm, endpoint: speechURL)
                    out["stt_ok"] = true
                    out["stt_ms"] = (sttRes.sttMs * 10.0).rounded() / 10.0
                    out["text"] = sttRes.text
                } catch {
                    out["stt_ok"] = false
                    out["stt_error"] = error.localizedDescription
                }
                if !res.rawPcm.isEmpty && res.aecActive {
                    if let rawStt = try? await stt.transcribeSamples(res.rawPcm, endpoint: speechURL) {
                        out["raw_text"] = rawStt.text
                    }
                }
            }
        }
        return out
    }

    // MARK: - Trigger State Machine (MainActor)

    fileprivate func onRightCmdDown(downNs: UInt64) {
        guard enabled else { return }
        guard activeSource == .none else { return }

        // Double-tap Right ⌘ (<=480ms gap after a short solo tap): toggle Continuous Always-Listening ON/OFF!
        if lastSoloRightCmdTapNs > 0 && downNs >= lastSoloRightCmdTapNs {
            let gapSec = Double(downNs - lastSoloRightCmdTapNs) / 1e9
            if gapSec <= 0.48 {
                lastSoloRightCmdTapNs = 0
                setAlwaysListening(!alwaysListening, announce: true)
                return
            }
        }

        // Start provisional Right ⌘ PTT (deferred pill at 240ms so quick single/double taps stay silent!)
        activeSource = .rightCmd
        startCapture(showPillImmediately: false, handsFree: false)
    }

    fileprivate func onRightCmdChordCancelled() {
        guard activeSource == .rightCmd else { return }
        lastSoloRightCmdTapNs = 0
        cancelActivePtt(hideHud: HudManager.shared.mode == .pill)
    }

    fileprivate func onRightCmdUp(chordAborted: Bool, heldSeconds: Double, upNs: UInt64) {
        guard activeSource == .rightCmd else { return }
        if chordAborted {
            cancelActivePtt(hideHud: HudManager.shared.mode == .pill)
            return
        }
        if heldSeconds < 0.26 {
            lastSoloRightCmdTapNs = upNs
            cancelActivePtt(hideHud: false)
            return
        }
        lastSoloRightCmdTapNs = 0
        commitRecording()
    }

    private func onOptSpacePressed() {
        guard enabled else { return }
        guard activeSource == .none else { return }
        activeSource = .optSpace
        kbBox.setOptSpaceHeld(true)

        optSpaceHoldTimer?.invalidate()
        optSpaceHoldTimer = Timer.scheduledTimer(withTimeInterval: 0.20, repeats: false) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, self.activeSource == .optSpace else { return }
                self.startCapture(showPillImmediately: true, handsFree: false)
            }
        }
    }

    fileprivate func onOptSpaceReleased() {
        guard activeSource == .optSpace else { return }
        kbBox.setOptSpaceHeld(false)

        if let t = optSpaceHoldTimer, t.isValid {
            t.invalidate()
            optSpaceHoldTimer = nil
            activeSource = .none
            HudManager.shared.showQuickType()
            return
        }
        optSpaceHoldTimer = nil
        commitRecording()
    }

    private func startCapture(showPillImmediately: Bool, handsFree: Bool) {
        activeTranscribeTask?.cancel()
        activeTranscribeTask = nil
        gOut.write(["event": "ptt_start"])
        audio.beginRecordingAsync(captureDebug: false)
        gOwnWindows.setPttActive(true)

        pillShowTimer?.invalidate()
        if showPillImmediately {
            HudManager.shared.showListening(handsFree: handsFree)
        } else {
            pillShowTimer = Timer.scheduledTimer(withTimeInterval: 0.26, repeats: false) { [weak self] _ in
                Task { @MainActor [weak self] in
                    guard let self, self.activeSource != .none else { return }
                    HudManager.shared.showListening(handsFree: false)
                }
            }
        }

        watchdogTimer?.invalidate()
        if activeSource == .rightCmd {
            watchdogTimer = Timer.scheduledTimer(withTimeInterval: 0.10, repeats: true) { [weak self] _ in
                Task { @MainActor [weak self] in
                    guard let self, self.activeSource == .rightCmd else { return }
                    let hidFlags = CGEventSource.flagsState(.hidSystemState)
                    if !hidFlags.contains(.maskCommand) {
                        self.kbBox.setRightCmdHeld(false)
                        let nowNs = DispatchTime.now().uptimeNanoseconds
                        self.onRightCmdUp(chordAborted: false, heldSeconds: 0.5, upNs: nowNs)
                    }
                }
            }
        }
    }

    private func commitRecording() {
        pillShowTimer?.invalidate(); pillShowTimer = nil
        watchdogTimer?.invalidate(); watchdogTimer = nil
        optSpaceHoldTimer?.invalidate(); optSpaceHoldTimer = nil
        activeSource = .none
        gOwnWindows.setPttActive(false)

        HudManager.shared.showWorking(state: "TRANSCRIBING", chip: "Transcribing…")
        let endpoint = self.speechURL
        let sttClient = self.stt

        // Notify Python immediately so any background live-caption STT polls yield to PTT!
        gOut.write(["event": "ptt_stt_start"])

        audio.finishRecording(tailMs: 50) { res in
            let durS = Double(res.cleanPcm.count) / 16000.0
            if durS < 0.18 || res.peakRMS < 0.0015 {
                gOut.write(["event": "ptt_stt_end"])
                Task { @MainActor in HudManager.shared.hide() }
                return
            }
            // Piggyback frontmostAppInfo() in parallel with the ~100ms Parakeet call (-4ms latency win!)
            let frontApp = frontmostAppInfo().name
            Task { @MainActor in
                PttController.shared.activeTranscribeTask = Task {
                    defer { gOut.write(["event": "ptt_stt_end"]) }
                    do {
                        let (text, sttMs) = try await sttClient.transcribeSamples(res.cleanPcm, endpoint: endpoint, padMs: 0)
                        guard !Task.isCancelled else { return }
                        if text.isEmpty {
                            HudManager.shared.hide()
                            return
                        }
                        HudManager.shared.recordPromptHistory(text)
                        HudManager.shared.showWorking(state: "THINKING", chip: "Thinking…")
                        gOut.write([
                            "event": "ptt_transcript",
                            "text": text,
                            "stt_ms": (sttMs * 10.0).rounded() / 10.0,
                            "stt_model": ParakeetHttpClient.defaultModel,
                            "audio_s": (durS * 100.0).rounded() / 100.0,
                            "peak_rms": (Double(res.peakRMS) * 10000.0).rounded() / 10000.0,
                            "mic": res.micName,
                            "aec_active": res.aecActive,
                            "aec_erle_db": (Double(res.aecErleDb) * 10.0).rounded() / 10.0,
                            "front_app": frontApp
                        ])
                    } catch {
                        guard !Task.isCancelled else { return }
                        HudManager.shared.showToast("Speech server offline", isError: true, duration: 2.8)
                        gOut.write([
                            "event": "ptt_error",
                            "error": error.localizedDescription
                        ])
                    }
                }
            }
        }
    }

    func cancelActivePtt(hideHud: Bool) {
        pillShowTimer?.invalidate(); pillShowTimer = nil
        watchdogTimer?.invalidate(); watchdogTimer = nil
        optSpaceHoldTimer?.invalidate(); optSpaceHoldTimer = nil
        activeTranscribeTask?.cancel(); activeTranscribeTask = nil
        activeSource = .none
        gOwnWindows.setPttActive(false)
        audio.cancelRecording()
        gOut.write(["event": "ptt_cancel"])
        if hideHud {
            HudManager.shared.hide()
        }
    }

    func handleSmartEscape() {
        if activeSource != .none || activeTranscribeTask != nil {
            cancelActivePtt(hideHud: true)
            return
        }
        if gOwnWindows.isConfirming() {
            HudManager.shared.handleSmartEscape()
            return
        }
        if gOwnWindows.hasAnnotations() {
            DrawManager.shared.clearAnnotations(animated: true)
        }
        HudManager.shared.handleSmartEscape()
    }
}
