// Local Lasta Native macOS Helper (vNext)
// Lean, deterministic macOS automation & capture daemon:
//   - On-demand ScreenCaptureKit (SCScreenshotManager, ~21ms) + cached SCContentFilter per display
//   - MIVF Mode B raw BGRA (~2ms transport + full-pixel cryptographic SHA-256 = 0% stale frames)
//   - Hardware Retina zoom_box via SCStreamConfiguration.sourceRect
//   - Bounded Accessibility inspector (0.15s timeout on every child node + 150ms hard wall cutoff)
//   - Isolated-source CGEvent HID (no stuck modifiers, real physical keycodes + Shift, focus checks)
//   - Fast NSWorkspace / CoreAudio / Media keys / MenuBar NSStatusItem / permissions CLI
//
// Build:
//   swiftc -O -parse-as-library \
//     -framework AppKit -framework Carbon -framework CoreAudio -framework AudioToolbox \
//     -framework ScreenCaptureKit -framework CoreGraphics -framework CoreMedia -framework CoreVideo \
//     -framework ImageIO -framework UniformTypeIdentifiers -framework ApplicationServices \
//     tools/lasta/lasta_native.swift -o tools/lasta/lasta-native

import AppKit
import ApplicationServices
import AudioToolbox
import AVFoundation
import Carbon
import CoreAudio
import CoreGraphics
import CoreMedia
import CoreVideo
import Darwin
import Foundation
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers

// MARK: - Thread-Safe JSONL Output

final class JsonlWriter: @unchecked Sendable {
    private let lock = NSLock()
    private var eventSink: (@Sendable (UnsafeSendableBox<[String: Any]>) -> Void)?

    func setEventSink(_ sink: (@Sendable (UnsafeSendableBox<[String: Any]>) -> Void)?) {
        lock.lock()
        eventSink = sink
        lock.unlock()
    }

    func write(_ obj: [String: Any]) {
        lock.lock()
        let sink = eventSink
        lock.unlock()
        if let sink {
            sink(UnsafeSendableBox(value: obj))
            return
        }
        guard let data = try? JSONSerialization.data(withJSONObject: obj, options: []),
              var line = String(data: data, encoding: .utf8) else { return }
        line.append("\n")
        lock.lock()
        if let out = line.data(using: .utf8) {
            FileHandle.standardOutput.write(out)
        }
        lock.unlock()
    }
}

let gOut = JsonlWriter()

struct UnsafeSendableBox<T>: @unchecked Sendable { let value: T }

// MARK: - Own Windows Registry (Capture Exclusion, Click-Dodge & Vim-Safe Smart Esc)

final class OwnWindowsRegistry: @unchecked Sendable {
    private let lock = NSLock()
    private var windowIDs: Set<UInt32> = []
    private var interactivePanels: [UInt32: (rect: CGRect, dodge: @Sendable (Bool) -> Void)] = [:]
    private var legacyHudID: UInt32 = 1
    private var legacyDodge: (@Sendable (Bool) -> Void)? = nil
    private var escActive = false
    private var pttActive = false
    private var confirming = false
    private var annotationsActive = false

    func registerWindowID(_ id: UInt32) {
        guard id > 0 else { return }
        lock.lock(); windowIDs.insert(id); lock.unlock()
    }

    func unregisterWindowID(_ id: UInt32) {
        lock.lock()
        windowIDs.remove(id)
        interactivePanels.removeValue(forKey: id)
        lock.unlock()
    }

    func allWindowIDs() -> Set<UInt32> {
        lock.lock(); defer { lock.unlock() }; return windowIDs
    }

    func setInteractivePanel(windowID: UInt32, rect: CGRect?, dodge: (@Sendable (Bool) -> Void)? = nil) {
        guard windowID > 0 else { return }
        lock.lock()
        if let r = rect {
            let noop: @Sendable (Bool) -> Void = { _ in }
            let fn: @Sendable (Bool) -> Void = dodge ?? interactivePanels[windowID]?.dodge ?? noop
            interactivePanels[windowID] = (r, fn)
        } else {
            interactivePanels.removeValue(forKey: windowID)
        }
        lock.unlock()
    }

    func setInteractiveHudFrame(_ rect: CGRect?) {
        lock.lock()
        if let r = rect {
            let fn = legacyDodge ?? { _ in }
            interactivePanels[legacyHudID] = (r, fn)
        } else {
            interactivePanels.removeValue(forKey: legacyHudID)
        }
        lock.unlock()
    }

    func setHudDodgeHandler(_ handler: @escaping @Sendable (Bool) -> Void) {
        lock.lock()
        legacyDodge = handler
        if let cur = interactivePanels[legacyHudID] {
            interactivePanels[legacyHudID] = (cur.rect, handler)
        }
        lock.unlock()
    }

    func hudFrameIntersects(_ pt: CGPoint) -> Bool {
        lock.lock(); defer { lock.unlock() }
        for (_, entry) in interactivePanels {
            if entry.rect.insetBy(dx: -4, dy: -4).contains(pt) { return true }
        }
        return false
    }

    func withHudDodgedIfNeeded<T>(pt: CGPoint, _ body: () -> T) -> T {
        lock.lock()
        var handlers: [@Sendable (Bool) -> Void] = []
        for (_, entry) in interactivePanels where entry.rect.insetBy(dx: -4, dy: -4).contains(pt) {
            handlers.append(entry.dodge)
        }
        lock.unlock()
        guard !handlers.isEmpty else { return body() }
        for h in handlers { h(true) }
        usleep(6_000)
        defer { for h in handlers { h(false) } }
        return body()
    }

    func setEscActive(_ v: Bool) { lock.lock(); escActive = v; lock.unlock() }
    func setPttActive(_ v: Bool) { lock.lock(); pttActive = v; lock.unlock() }
    func setConfirming(_ v: Bool) { lock.lock(); confirming = v; lock.unlock() }
    func setHasAnnotations(_ v: Bool) { lock.lock(); annotationsActive = v; lock.unlock() }

    func isConfirming() -> Bool { lock.lock(); defer { lock.unlock() }; return confirming }
    func hasAnnotations() -> Bool { lock.lock(); defer { lock.unlock() }; return annotationsActive }

    func shouldConsumeSingleEsc() -> Bool {
        lock.lock(); defer { lock.unlock() }
        return pttActive || confirming || escActive || annotationsActive
    }
}

let gOwnWindows = OwnWindowsRegistry()

// MARK: - Accessibility Timeout Helpers

private let kAxMessagingTimeout: Float = 0.15

@inline(__always)
private func withAxTimeout(_ el: AXUIElement) -> AXUIElement {
    AXUIElementSetMessagingTimeout(el, kAxMessagingTimeout)
    return el
}

@inline(__always)
private func makeAxApp(_ pid: pid_t) -> AXUIElement {
    withAxTimeout(AXUIElementCreateApplication(pid))
}

@inline(__always)
private func makeAxSystemWide() -> AXUIElement {
    withAxTimeout(AXUIElementCreateSystemWide())
}

// MARK: - Display Geometry & Multi-Display Helpers

struct DisplayGeometry: Sendable {
    let displayID: CGDirectDisplayID
    let bounds: CGRect
    let scale: CGFloat

    func clampGlobal(_ pt: CGPoint) -> CGPoint {
        CGPoint(
            x: max(bounds.minX + 1.0, min(bounds.maxX - 2.0, pt.x)),
            y: max(bounds.minY + 1.0, min(bounds.maxY - 2.0, pt.y))
        )
    }
}

func displayGeometry(for did: CGDirectDisplayID) -> DisplayGeometry {
    let bounds = CGDisplayBounds(did)
    var scale: CGFloat = 2.0
    if let mode = CGDisplayCopyDisplayMode(did), bounds.width > 0 {
        scale = CGFloat(mode.pixelWidth) / bounds.width
    }
    return DisplayGeometry(displayID: did, bounds: bounds, scale: max(1.0, scale))
}

func activeDisplayIDs() -> [CGDirectDisplayID] {
    var count: UInt32 = 0
    guard CGGetActiveDisplayList(0, nil, &count) == .success, count > 0 else {
        return [CGMainDisplayID()]
    }
    var ids = [CGDirectDisplayID](repeating: 0, count: Int(count))
    guard CGGetActiveDisplayList(count, &ids, &count) == .success, count > 0 else {
        return [CGMainDisplayID()]
    }
    return Array(ids.prefix(Int(count)))
}

func displayGeometry(containing pt: CGPoint) -> DisplayGeometry {
    for did in activeDisplayIDs() where CGDisplayBounds(did).contains(pt) {
        return displayGeometry(for: did)
    }
    return displayGeometry(for: CGMainDisplayID())
}

func currentCursorTopLeft() -> CGPoint {
    if let ev = CGEvent(source: nil) { return ev.location }
    return CGPoint(x: 0, y: 0)
}

func activeDisplayGeometry() -> DisplayGeometry {
    let ids = activeDisplayIDs()
    if ids.count <= 1 {
        return displayGeometry(for: ids.first ?? CGMainDisplayID())
    }
    if let app = NSWorkspace.shared.frontmostApplication, AXIsProcessTrusted() {
        let axApp = makeAxApp(app.processIdentifier)
        var winRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(axApp, kAXFocusedWindowAttribute as CFString, &winRef) == .success ||
           AXUIElementCopyAttributeValue(axApp, kAXMainWindowAttribute as CFString, &winRef) == .success,
           let w = winRef {
            let winEl = withAxTimeout(w as! AXUIElement)
            if let rect = axRect(winEl), rect.width >= 40, rect.height >= 40 {
                let center = CGPoint(x: rect.midX, y: rect.midY)
                for did in ids where CGDisplayBounds(did).contains(center) {
                    return displayGeometry(for: did)
                }
            }
        }
    }
    return displayGeometry(containing: currentCursorTopLeft())
}

func nsScreen(for displayID: CGDirectDisplayID) -> NSScreen? {
    for scr in NSScreen.screens {
        if let num = scr.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber,
           CGDirectDisplayID(num.uint32Value) == displayID {
            return scr
        }
    }
    return NSScreen.main ?? NSScreen.screens.first
}

func frontmostAppInfo() -> (name: String, bundleID: String, pid: pid_t, windowTitle: String, windowRect: CGRect?) {
    guard let app = NSWorkspace.shared.frontmostApplication else {
        return ("", "", 0, "", nil)
    }
    let name = app.localizedName ?? ""
    let bid = app.bundleIdentifier ?? ""
    let pid = app.processIdentifier
    var title = ""
    var rect: CGRect? = nil
    if AXIsProcessTrusted() {
        let axApp = makeAxApp(pid)
        var winRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(axApp, kAXFocusedWindowAttribute as CFString, &winRef) == .success,
           let w = winRef {
            let winEl = withAxTimeout(w as! AXUIElement)
            title = axString(winEl, kAXTitleAttribute) ?? ""
            rect = axRect(winEl)
        }
    }
    return (name, bid, pid, title, rect)
}

func qwenAlignedSize(srcW: Double, srcH: Double, maxEdge: Int) -> (Int, Int) {
    let factor = 32
    let clampedEdge = max(256, min(2048, (maxEdge / factor) * factor))
    let w = max(1.0, srcW)
    let h = max(1.0, srcH)
    let scale = min(1.0, Double(clampedEdge) / max(w, h))
    var outW = max(factor, Int((w * scale / Double(factor)).rounded()) * factor)
    var outH = max(factor, Int((h * scale / Double(factor)).rounded()) * factor)
    outW = min(outW, clampedEdge)
    outH = min(outH, clampedEdge)
    while outW * outH < 65536 {
        if outW <= outH && outW + factor <= clampedEdge { outW += factor }
        else if outH + factor <= clampedEdge { outH += factor }
        else { break }
    }
    return (outW, outH)
}

func encodeJPEGFromPixelBuffer(_ pb: CVPixelBuffer, quality: Double) -> Data? {
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
    let w = CVPixelBufferGetWidth(pb)
    let h = CVPixelBufferGetHeight(pb)
    let bpr = CVPixelBufferGetBytesPerRow(pb)
    guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
    let cs = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
    let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
    guard let ctx = CGContext(data: base, width: w, height: h, bitsPerComponent: 8, bytesPerRow: bpr, space: cs, bitmapInfo: info.rawValue),
          let img = ctx.makeImage() else { return nil }
    let data = NSMutableData()
    guard let dest = CGImageDestinationCreateWithData(data as CFMutableData, UTType.jpeg.identifier as CFString, 1, nil) else { return nil }
    CGImageDestinationAddImage(dest, img, [kCGImageDestinationLossyCompressionQuality: max(0.3, min(0.95, quality))] as CFDictionary)
    guard CGImageDestinationFinalize(dest) else { return nil }
    return data as Data
}

// MARK: - Persistent MIVF Mode B Unix Socket Client (Exact Full-Pixel SHA-256)

final class VisionSocketClient: @unchecked Sendable {
    private let lock = NSLock()
    private var fd: Int32 = -1
    private var sockPath: String = ""

    private func closeLocked() {
        if fd >= 0 { Darwin.close(fd); fd = -1 }
    }

    private func ensureConnectedLocked(_ path: String) throws {
        if fd >= 0 && sockPath == path { return }
        closeLocked()
        let s = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard s >= 0 else { throw NSError(domain: "mivf", code: Int(errno), userInfo: [NSLocalizedDescriptionKey: "socket failed"]) }
        var nosig: Int32 = 1
        _ = setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &nosig, socklen_t(MemoryLayout<Int32>.size))
        var tv = timeval(tv_sec: 15, tv_usec: 0)
        _ = setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
        _ = setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        _ = path.withCString { cstr in
            strncpy(&addr.sun_path.0, cstr, MemoryLayout.size(ofValue: addr.sun_path) - 1)
        }
        let rc = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(s, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard rc == 0 else {
            let e = errno
            Darwin.close(s)
            throw NSError(domain: "mivf", code: Int(e), userInfo: [NSLocalizedDescriptionKey: "connect \(path) failed: \(e)"])
        }
        fd = s
        sockPath = path
    }

    private func sendAll(_ fd: Int32, ptr: UnsafeRawPointer, count: Int) -> Bool {
        var sent = 0
        while sent < count {
            let n = Darwin.send(fd, ptr.advanced(by: sent), count - sent, 0)
            if n <= 0 {
                if n < 0 && errno == EINTR { continue }
                return false
            }
            sent += n
        }
        return true
    }

    private func recvExact(_ fd: Int32, ptr: UnsafeMutableRawPointer, count: Int) -> Bool {
        var got = 0
        while got < count {
            let n = Darwin.recv(fd, ptr.advanced(by: got), count - got, 0)
            if n <= 0 {
                if n < 0 && errno == EINTR { continue }
                return false
            }
            got += n
        }
        return true
    }

    /// Sends raw BGRA pixel buffer over MIVF v1 Mode B (`flags=1`, zero IOSurfaceIsGlobal, exact CC_SHA256 in mometal).
    func sendRawBGRA(path: String, pixelBuffer pb: CVPixelBuffer, targetMaxEdge: UInt32) throws -> [String: Any] {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = UInt32(CVPixelBufferGetWidth(pb))
        let h = UInt32(CVPixelBufferGetHeight(pb))
        let bpr = UInt32(CVPixelBufferGetBytesPerRow(pb))
        let frameBytes = Int(bpr) * Int(h)
        guard let base = CVPixelBufferGetBaseAddress(pb), frameBytes > 0 else {
            throw NSError(domain: "mivf", code: 2, userInfo: [NSLocalizedDescriptionKey: "empty pixel buffer"])
        }

        var hdr = [UInt32](repeating: 0, count: 12)
        hdr[0] = 0x4656494D // 'MIVF' LE
        hdr[1] = 1          // version
        hdr[2] = 1          // flags: bit0=is_bgra, bit1=0 (Mode B raw bytes)
        hdr[3] = targetMaxEdge
        hdr[4] = 0          // iosurface_id0
        hdr[5] = 0          // iosurface_id1
        hdr[6] = w          // src_width
        hdr[7] = h          // src_height
        hdr[8] = bpr        // row_bytes0
        hdr[9] = 0          // row_bytes1
        hdr[10] = UInt32(frameBytes)
        hdr[11] = 0

        lock.lock()
        defer { lock.unlock() }

        for attempt in 0..<2 {
            do {
                try ensureConnectedLocked(path)
                let okHdr = hdr.withUnsafeBytes { raw in
                    sendAll(fd, ptr: raw.baseAddress!, count: 48)
                }
                let okBody = okHdr && sendAll(fd, ptr: base, count: frameBytes)
                var replyLenLE: UInt32 = 0
                let okLen = okBody && withUnsafeMutableBytes(of: &replyLenLE) { raw in
                    recvExact(fd, ptr: raw.baseAddress!, count: 4)
                }
                let replyLen = Int(UInt32(littleEndian: replyLenLE))
                guard okLen, replyLen > 0, replyLen < 1_048_576 else {
                    closeLocked()
                    if attempt == 0 { continue }
                    throw NSError(domain: "mivf", code: 3, userInfo: [NSLocalizedDescriptionKey: "vision socket io failed"])
                }
                var replyBuf = Data(count: replyLen)
                let okResp = replyBuf.withUnsafeMutableBytes { raw in
                    recvExact(fd, ptr: raw.baseAddress!, count: replyLen)
                }
                guard okResp,
                      let obj = (try? JSONSerialization.jsonObject(with: replyBuf)) as? [String: Any] else {
                    closeLocked()
                    if attempt == 0 { continue }
                    throw NSError(domain: "mivf", code: 4, userInfo: [NSLocalizedDescriptionKey: "invalid mivf reply"])
                }
                return obj
            } catch {
                closeLocked()
                if attempt == 1 { throw error }
            }
        }
        throw NSError(domain: "mivf", code: 5, userInfo: [NSLocalizedDescriptionKey: "mivf unreachable"])
    }
}

// MARK: - On-Demand ScreenCaptureKit Capturer (Cached Filter per Display, ~21ms)

final class DisplayReconfigNotifier: @unchecked Sendable {
    static let shared = DisplayReconfigNotifier()
    private let lock = NSLock()
    private var generation: UInt64 = 1

    private init() {
        CGDisplayRegisterReconfigurationCallback({ _, flags, _ in
            if flags.contains(.beginConfigurationFlag) { return }
            DisplayReconfigNotifier.shared.bump()
        }, nil)
    }

    func bump() {
        lock.lock(); generation &+= 1; lock.unlock()
    }

    func currentGeneration() -> UInt64 {
        lock.lock(); defer { lock.unlock() }; return generation
    }
}

@available(macOS 14.0, *)
actor OnDemandCapturer {
    private var cachedGen: UInt64 = 0
    private var filtersByDisplay: [CGDirectDisplayID: (SCDisplay, SCContentFilter)] = [:]
    private let visionClient = VisionSocketClient()

    private func filterForDisplay(_ did: CGDirectDisplayID) async throws -> (SCDisplay, SCContentFilter) {
        let gen = DisplayReconfigNotifier.shared.currentGeneration()
        if gen == cachedGen, let entry = filtersByDisplay[did] {
            return entry
        }
        // onScreenWindowsOnly: false ensures ownApps is ALWAYS populated even before HUD/Draw panels appear!
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
        let ownPid = ProcessInfo.processInfo.processIdentifier
        let ownApps = content.applications.filter { $0.processID == ownPid }
        let ownWinIDs = gOwnWindows.allWindowIDs()
        let ownSCWindows = content.windows.filter {
            ownWinIDs.contains($0.windowID) || $0.owningApplication?.processID == ownPid
        }
        var map: [CGDirectDisplayID: (SCDisplay, SCContentFilter)] = [:]
        for d in content.displays {
            let f: SCContentFilter
            if !ownApps.isEmpty {
                f = SCContentFilter(display: d, excludingApplications: ownApps, exceptingWindows: [])
            } else {
                f = SCContentFilter(display: d, excludingWindows: ownSCWindows)
            }
            map[d.displayID] = (d, f)
        }
        filtersByDisplay = map
        cachedGen = gen
        if let entry = map[did] { return entry }
        if let first = map.values.first { return first }
        throw NSError(domain: "capture", code: 1, userInfo: [NSLocalizedDescriptionKey: "No active SCDisplay found"])
    }

    private struct UnsafeSendable<T>: @unchecked Sendable { let value: T }

    private func captureSampleBufferWithTimeout(filter: SCContentFilter, cfg: SCStreamConfiguration, timeoutSec: Double = 4.0) async throws -> CMSampleBuffer {
        let fBox = UnsafeSendable(value: filter)
        let cBox = UnsafeSendable(value: cfg)
        let wrapped = try await withThrowingTaskGroup(of: UnsafeSendable<CMSampleBuffer>.self) { group in
            group.addTask {
                let sb = try await SCScreenshotManager.captureSampleBuffer(contentFilter: fBox.value, configuration: cBox.value)
                return UnsafeSendable(value: sb)
            }
            group.addTask {
                try await Task.sleep(nanoseconds: UInt64(timeoutSec * 1_000_000_000))
                throw NSError(domain: "capture", code: 2, userInfo: [NSLocalizedDescriptionKey: "Screen capture timed out (display asleep/locked?)"])
            }
            let first = try await group.next()!
            group.cancelAll()
            return first
        }
        return wrapped.value
    }

    func capture(visionSock: String?, maxEdge: Int, zoomRectGlobal: CGRect?, requestedDisplayID: CGDirectDisplayID?) async -> [String: Any] {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let geom: DisplayGeometry
        if let z = zoomRectGlobal {
            geom = displayGeometry(containing: CGPoint(x: z.midX, y: z.midY))
        } else if let reqDid = requestedDisplayID, activeDisplayIDs().contains(reqDid) {
            geom = displayGeometry(for: reqDid)
        } else {
            geom = activeDisplayGeometry()
        }

        do {
            let (_, filter) = try await filterForDisplay(geom.displayID)
            let cfg = SCStreamConfiguration()
            cfg.pixelFormat = kCVPixelFormatType_32BGRA
            cfg.showsCursor = true
            cfg.capturesAudio = false
            cfg.scalesToFit = true

            let effectiveBounds: CGRect
            let isZoom: Bool
            if let z = zoomRectGlobal {
                let clipped = z.intersection(geom.bounds)
                if clipped.width >= 24, clipped.height >= 24 {
                    // sourceRect is in display-local top-left points!
                    cfg.sourceRect = CGRect(
                        x: clipped.origin.x - geom.bounds.origin.x,
                        y: clipped.origin.y - geom.bounds.origin.y,
                        width: clipped.width,
                        height: clipped.height
                    )
                    effectiveBounds = clipped
                    isZoom = true
                } else {
                    effectiveBounds = geom.bounds
                    isZoom = false
                }
            } else {
                effectiveBounds = geom.bounds
                isZoom = false
            }

            let srcPxW = Double(effectiveBounds.width * geom.scale)
            let srcPxH = Double(effectiveBounds.height * geom.scale)
            let (tw, th) = qwenAlignedSize(srcW: srcPxW, srcH: srcPxH, maxEdge: maxEdge)
            cfg.width = tw
            cfg.height = th

            let sb = try await captureSampleBufferWithTimeout(filter: filter, cfg: cfg)
            let capMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
            guard let pb = CMSampleBufferGetImageBuffer(sb) else {
                return ["ok": false, "error": "Capture produced no CVPixelBuffer"]
            }

            let front = frontmostAppInfo()
            var resp: [String: Any] = [
                "ok": true,
                "display_id": Int(geom.displayID),
                "display_bounds": [Double(geom.bounds.origin.x), Double(geom.bounds.origin.y), Double(geom.bounds.width), Double(geom.bounds.height)],
                "bounds": [Double(effectiveBounds.origin.x), Double(effectiveBounds.origin.y), Double(effectiveBounds.width), Double(effectiveBounds.height)],
                "is_zoom": isZoom,
                "width": tw,
                "height": th,
                "scale": Double(geom.scale),
                "cap_ms": (capMs * 10.0).rounded() / 10.0,
                "front_app": front.name,
                "bundle_id": front.bundleID,
                "pid": Int(front.pid),
                "window_title": front.windowTitle
            ]

            if let sock = visionSock, !sock.isEmpty {
                let m0 = DispatchTime.now().uptimeNanoseconds
                let mivf = try visionClient.sendRawBGRA(path: sock, pixelBuffer: pb, targetMaxEdge: UInt32(maxEdge))
                let mivfMs = Double(DispatchTime.now().uptimeNanoseconds - m0) / 1e6
                guard (mivf["ok"] as? Bool) == true, let url = mivf["url"] as? String else {
                    return ["ok": false, "error": (mivf["error"] as? String) ?? "MIVF ingest failed"]
                }
                resp["url"] = url
                resp["tokens"] = (mivf["tokens"] as? Int) ?? 0
                resp["cache_hit"] = (mivf["cache_hit"] as? Bool) ?? false
                resp["vis_ms"] = (mivf["vis_ms"] as? Double) ?? mivfMs
                resp["mivf_ms"] = (mivfMs * 10.0).rounded() / 10.0
            } else {
                guard let jpeg = encodeJPEGFromPixelBuffer(pb, quality: 0.85) else {
                    return ["ok": false, "error": "JPEG encode failed"]
                }
                resp["url"] = "data:image/jpeg;base64," + jpeg.base64EncodedString()
                resp["vis_ms"] = 0.0
            }
            return resp
        } catch {
            // Invalidate cached SCContentFilter on error in case display/app state changed
            cachedGen = 0
            return ["ok": false, "error": error.localizedDescription]
        }
    }
}

// MARK: - Bounded Accessibility Inspector (0.15s Child Timeouts + 150ms Hard Wall Cap)

private func axString(_ el: AXUIElement, _ attr: String) -> String? {
    var val: CFTypeRef?
    guard AXUIElementCopyAttributeValue(el, attr as CFString, &val) == .success else { return nil }
    if let s = val as? String { return s }
    if let n = val as? NSNumber { return n.stringValue }
    return nil
}

private func axRect(_ el: AXUIElement) -> CGRect? {
    var posRef: CFTypeRef?
    var szRef: CFTypeRef?
    guard AXUIElementCopyAttributeValue(el, kAXPositionAttribute as CFString, &posRef) == .success,
          AXUIElementCopyAttributeValue(el, kAXSizeAttribute as CFString, &szRef) == .success,
          let pVal = posRef, let sVal = szRef,
          CFGetTypeID(pVal) == AXValueGetTypeID(), CFGetTypeID(sVal) == AXValueGetTypeID() else {
        return nil
    }
    var pt = CGPoint.zero
    var sz = CGSize.zero
    guard AXValueGetValue(pVal as! AXValue, .cgPoint, &pt),
          AXValueGetValue(sVal as! AXValue, .cgSize, &sz) else { return nil }
    return CGRect(origin: pt, size: sz)
}

private func axMultiAttrs(_ el: AXUIElement) -> (role: String, title: String, desc: String, val: String, rect: CGRect?, enabled: Bool, focused: Bool) {
    let keys: [CFString] = [
        kAXRoleAttribute as CFString,
        kAXTitleAttribute as CFString,
        kAXDescriptionAttribute as CFString,
        kAXValueAttribute as CFString,
        kAXPositionAttribute as CFString,
        kAXSizeAttribute as CFString,
        kAXEnabledAttribute as CFString,
        kAXFocusedAttribute as CFString
    ]
    var arrRef: CFArray?
    guard AXUIElementCopyMultipleAttributeValues(el, keys as CFArray, [], &arrRef) == .success,
          let arr = arrRef as? [Any], arr.count == keys.count else {
        return ("", "", "", "", nil, true, false)
    }
    func strAt(_ i: Int) -> String {
        if let s = arr[i] as? String { return s }
        if let n = arr[i] as? NSNumber { return n.stringValue }
        return ""
    }
    var rect: CGRect? = nil
    let pAny = arr[4] as AnyObject
    let sAny = arr[5] as AnyObject
    if CFGetTypeID(pAny) == AXValueGetTypeID() && CFGetTypeID(sAny) == AXValueGetTypeID() {
        var pt = CGPoint.zero
        var sz = CGSize.zero
        if AXValueGetValue(pAny as! AXValue, .cgPoint, &pt) && AXValueGetValue(sAny as! AXValue, .cgSize, &sz) {
            rect = CGRect(origin: pt, size: sz)
        }
    }
    let enabled = (arr[6] as? Bool) ?? true
    let focused = (arr[7] as? Bool) ?? false
    return (strAt(0), strAt(1), strAt(2), strAt(3), rect, enabled, focused)
}

struct CachedAxElement: Sendable {
    let id: Int
    let pid: pid_t
    let role: String
    let label: String
    let rect: CGRect
}

final class AxElementCache: @unchecked Sendable {
    private let lock = NSLock()
    private var byID: [Int: CachedAxElement] = [:]

    func replace(_ items: [CachedAxElement]) {
        var m: [Int: CachedAxElement] = [:]
        for it in items { m[it.id] = it }
        lock.lock(); byID = m; lock.unlock()
    }

    func lookup(_ id: Int) -> CachedAxElement? {
        lock.lock(); defer { lock.unlock() }; return byID[id]
    }
}

let gAxCache = AxElementCache()

private let kInteractiveAxRoles: Set<String> = [
    "AXButton", "AXLink", "AXTextField", "AXTextArea", "AXSearchField", "AXSecureTextField",
    "AXComboBox", "AXPopUpButton", "AXMenuButton", "AXMenuItem", "AXCheckBox", "AXRadioButton",
    "AXTab", "AXTabGroup", "AXSlider", "AXSwitch", "AXRow", "AXCell", "AXOutlineRow"
]

private func collectAxSnapshotSync(bounds: CGRect, maxElements: Int, budgetMs: Int) -> [String: Any] {
    guard AXIsProcessTrusted() else {
        return ["ok": false, "error": "Accessibility permission not granted", "elements": []]
    }
    let front = frontmostAppInfo()
    guard front.pid > 0 else {
        return ["ok": true, "app": "", "elements": []]
    }
    let axApp = makeAxApp(front.pid)
    let deadline = DispatchTime.now().uptimeNanoseconds + UInt64(max(30, budgetMs)) * 1_000_000

    // Focused element info (always tiny & critical for typing!)
    var focusedInfo: [String: Any] = [:]
    var focRef: CFTypeRef?
    if AXUIElementCopyAttributeValue(axApp, kAXFocusedUIElementAttribute as CFString, &focRef) == .success, let f = focRef {
        let fEl = withAxTimeout(f as! AXUIElement)
        let fa = axMultiAttrs(fEl)
        focusedInfo = [
            "role": fa.role,
            "label": String((fa.title.isEmpty ? fa.desc : fa.title).prefix(60)),
            "secure": fa.role == "AXSecureTextField"
        ]
    }

    var roots: [AXUIElement] = []
    var winRef: CFTypeRef?
    if AXUIElementCopyAttributeValue(axApp, kAXFocusedWindowAttribute as CFString, &winRef) == .success, let w = winRef {
        roots.append(withAxTimeout(w as! AXUIElement))
    } else if AXUIElementCopyAttributeValue(axApp, kAXMainWindowAttribute as CFString, &winRef) == .success, let w = winRef {
        roots.append(withAxTimeout(w as! AXUIElement))
    }

    var queue: [(AXUIElement, Int)] = roots.map { ($0, 0) }
    var qIdx = 0
    var results: [[String: Any]] = []
    var cached: [CachedAxElement] = []
    var visited = 0

    while qIdx < queue.count && results.count < maxElements && visited < 420 {
        if DispatchTime.now().uptimeNanoseconds >= deadline { break }
        let (el, depth) = queue[qIdx]
        qIdx += 1
        visited += 1

        let a = axMultiAttrs(el)
        if let r = a.rect, r.width >= 6, r.height >= 6, r.intersects(bounds),
           kInteractiveAxRoles.contains(a.role) && a.enabled {
            let rawLbl = !a.title.isEmpty ? a.title : (!a.desc.isEmpty ? a.desc : (a.role == "AXSecureTextField" ? "" : a.val))
            let lbl = rawLbl.replacingOccurrences(of: "\n", with: " ").trimmingCharacters(in: .whitespacesAndNewlines)
            // Skip gigantic empty containers
            let areaFrac = (r.width * r.height) / max(1.0, bounds.width * bounds.height)
            if (!lbl.isEmpty || a.role.contains("TextField") || a.role.contains("Search") || a.role == "AXTextArea") && areaFrac < 0.65 {
                let id = results.count + 1
                let nx = max(0, min(1000, Int(((r.midX - bounds.origin.x) / max(1.0, bounds.width) * 1000.0).rounded())))
                let ny = max(0, min(1000, Int(((r.midY - bounds.origin.y) / max(1.0, bounds.height) * 1000.0).rounded())))
                let nw = max(1, min(1000, Int((r.width / max(1.0, bounds.width) * 1000.0).rounded())))
                let nh = max(1, min(1000, Int((r.height / max(1.0, bounds.height) * 1000.0).rounded())))
                let shortRole = a.role.hasPrefix("AX") ? String(a.role.dropFirst(2)) : a.role
                let cleanLbl = String(lbl.prefix(64))
                results.append([
                    "id": id,
                    "role": shortRole,
                    "label": cleanLbl,
                    "x": nx, "y": ny, "w": nw, "h": nh,
                    "focused": a.focused,
                    "secure": a.role == "AXSecureTextField"
                ])
                cached.append(CachedAxElement(id: id, pid: front.pid, role: a.role, label: cleanLbl, rect: r))
            }
        }

        if depth < 12 {
            var chRef: CFTypeRef?
            let gotVisible = AXUIElementCopyAttributeValue(el, "AXVisibleChildren" as CFString, &chRef) == .success
            if !gotVisible {
                _ = AXUIElementCopyAttributeValue(el, kAXChildrenAttribute as CFString, &chRef)
            }
            if let children = chRef as? [AXUIElement] {
                for c in children.prefix(40) {
                    queue.append((withAxTimeout(c), depth + 1))
                }
            }
        }
    }
    gAxCache.replace(cached)
    return [
        "ok": true,
        "app": front.name,
        "bundle_id": front.bundleID,
        "pid": Int(front.pid),
        "window_title": front.windowTitle,
        "focused": focusedInfo,
        "elements": results
    ]
}

private let kAxBgQueue = DispatchQueue(label: "lasta.ax.bg", qos: .userInitiated)

/// Compute the exact capture bounds before ScreenCaptureKit runs so AX traversal can execute concurrently.
func expectedCaptureBounds(zoomRectGlobal: CGRect?, requestedDisplayID: CGDirectDisplayID?) -> CGRect {
    let geom: DisplayGeometry
    if let z = zoomRectGlobal {
        geom = displayGeometry(containing: CGPoint(x: z.midX, y: z.midY))
    } else if let reqDid = requestedDisplayID, activeDisplayIDs().contains(reqDid) {
        geom = displayGeometry(for: reqDid)
    } else {
        geom = activeDisplayGeometry()
    }
    if let z = zoomRectGlobal {
        let clipped = z.intersection(geom.bounds)
        if clipped.width >= 24, clipped.height >= 24 {
            return clipped
        }
    }
    return geom.bounds
}

/// Hard wall-clock bounded AX snapshot: never stalls capture even if an app freezes.
func collectAxSnapshotBounded(bounds: CGRect, maxElements: Int = 18, hardTimeoutMs: Int = 120) -> [String: Any] {
    let box = ResultBox<[String: Any]>()
    let sem = DispatchSemaphore(value: 0)
    kAxBgQueue.async {
        let res = collectAxSnapshotSync(bounds: bounds, maxElements: maxElements, budgetMs: max(35, hardTimeoutMs - 20))
        box.set(res)
        sem.signal()
    }
    if sem.wait(timeout: .now() + .milliseconds(hardTimeoutMs)) == .timedOut {
        return ["ok": false, "timeout": true, "elements": []]
    }
    return box.get() ?? ["ok": false, "elements": []]
}

private final class OnceContinuation<T: Sendable>: @unchecked Sendable {
    private let lock = NSLock()
    private var cont: CheckedContinuation<T, Never>?

    init(_ cont: CheckedContinuation<T, Never>) {
        self.cont = cont
    }

    func resumeOnce(returning value: T) {
        lock.lock()
        let c = cont
        cont = nil
        lock.unlock()
        c?.resume(returning: value)
    }
}

/// Non-blocking async AX snapshot for concurrent `async let` execution alongside ScreenCaptureKit + MIVF.
func collectAxSnapshotBoundedAsync(
    bounds: CGRect,
    maxElements: Int = 18,
    hardTimeoutMs: Int = 120
) async -> UnsafeSendableBox<[String: Any]> {
    await withCheckedContinuation { cont in
        let once = OnceContinuation(cont)
        kAxBgQueue.async {
            let res = collectAxSnapshotSync(
                bounds: bounds,
                maxElements: maxElements,
                budgetMs: max(35, hardTimeoutMs - 20)
            )
            once.resumeOnce(returning: UnsafeSendableBox(value: res))
        }
        DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + .milliseconds(hardTimeoutMs)) {
            once.resumeOnce(returning: UnsafeSendableBox(value: ["ok": false, "timeout": true, "elements": []]))
        }
    }
}

final class ResultBox<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var val: T?
    func set(_ v: T) { lock.lock(); val = v; lock.unlock() }
    func get() -> T? { lock.lock(); defer { lock.unlock() }; return val }
}

func inspectPointAt(gx: Double, gy: Double) -> [String: Any] {
    guard AXIsProcessTrusted() else { return ["ok": false, "error": "no_ax"] }
    return gOwnWindows.withHudDodgedIfNeeded(pt: CGPoint(x: gx, y: gy)) {
        let sys = makeAxSystemWide()
        var elRef: AXUIElement?
        guard AXUIElementCopyElementAtPosition(sys, Float(gx), Float(gy), &elRef) == .success, let rawEl = elRef else {
            return ["ok": false, "error": "no_element"]
        }
        let el = withAxTimeout(rawEl)
        let a = axMultiAttrs(el)
        var pid: pid_t = 0
        AXUIElementGetPid(el, &pid)
        let appName = NSRunningApplication(processIdentifier: pid)?.localizedName ?? ""

        // Walk up up to 6 ancestors to capture any modal/sheet/dialog context text
        var dialogParts: [String] = []
        var cur: AXUIElement? = el
        for _ in 0..<6 {
            guard let node = cur else { break }
            var pRef: CFTypeRef?
            guard AXUIElementCopyAttributeValue(node, kAXParentAttribute as CFString, &pRef) == .success, let p = pRef else { break }
            let pEl = withAxTimeout(p as! AXUIElement)
            let role = axString(pEl, kAXRoleAttribute) ?? ""
            let sub = axString(pEl, kAXSubroleAttribute) ?? ""
            if role == "AXSheet" || sub == "AXDialog" || sub == "AXSystemDialog" || sub == "AXSheet" {
                if let t = axString(pEl, kAXTitleAttribute), !t.isEmpty { dialogParts.append(t) }
                var chRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(pEl, kAXChildrenAttribute as CFString, &chRef) == .success,
                   let kids = chRef as? [AXUIElement] {
                    for k in kids.prefix(12) {
                        let kt = axString(withAxTimeout(k), kAXValueAttribute) ?? axString(withAxTimeout(k), kAXTitleAttribute) ?? ""
                        if !kt.isEmpty { dialogParts.append(String(kt.prefix(120))) }
                    }
                }
                break
            }
            cur = pEl
        }

        let lbl = !a.title.isEmpty ? a.title : (!a.desc.isEmpty ? a.desc : (a.role == "AXSecureTextField" ? "" : a.val))
        var out: [String: Any] = [
            "ok": true,
            "pid": Int(pid),
            "app": appName,
            "role": a.role,
            "label": String(lbl.prefix(100)),
            "secure": a.role == "AXSecureTextField",
            "dialog_context": dialogParts.joined(separator: " | ")
        ]
        if let r = a.rect, r.width >= 4, r.height >= 4 {
            out["rect"] = [Double(r.origin.x), Double(r.origin.y), Double(r.width), Double(r.height)]
        }
        return out
    }
}

/// Fast live check for active modal/sheet dialog context on the frontmost app (used before Return/Space/submit).
func frontDialogContext() -> [String: Any] {
    guard AXIsProcessTrusted() else { return ["ok": false, "dialog_context": ""] }
    let front = frontmostAppInfo()
    guard front.pid > 0 else { return ["ok": true, "app": "", "dialog_context": ""] }
    let axApp = makeAxApp(front.pid)
    var winRef: CFTypeRef?
    guard AXUIElementCopyAttributeValue(axApp, kAXFocusedWindowAttribute as CFString, &winRef) == .success, let w = winRef else {
        return ["ok": true, "app": front.name, "dialog_context": ""]
    }
    let win = withAxTimeout(w as! AXUIElement)
    let role = axString(win, kAXRoleAttribute) ?? ""
    let sub = axString(win, kAXSubroleAttribute) ?? ""
    var parts: [String] = []

    func collectDialogTexts(_ container: AXUIElement) {
        if let t = axString(container, kAXTitleAttribute), !t.isEmpty { parts.append(t) }
        var chRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(container, kAXChildrenAttribute as CFString, &chRef) == .success,
           let kids = chRef as? [AXUIElement] {
            for k in kids.prefix(16) {
                let ke = withAxTimeout(k)
                let kr = axString(ke, kAXRoleAttribute) ?? ""
                if kr == "AXStaticText" || kr == "AXButton" || kr == "AXSheet" {
                    let s = axString(ke, kAXValueAttribute) ?? axString(ke, kAXTitleAttribute) ?? ""
                    if !s.isEmpty { parts.append(String(s.prefix(120))) }
                    if kr == "AXSheet" { collectDialogTexts(ke) }
                }
            }
        }
    }

    if role == "AXSheet" || sub == "AXDialog" || sub == "AXSystemDialog" || sub == "AXSheet" {
        collectDialogTexts(win)
    } else {
        var chRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(win, kAXChildrenAttribute as CFString, &chRef) == .success,
           let kids = chRef as? [AXUIElement] {
            for k in kids.prefix(12) {
                let ke = withAxTimeout(k)
                if (axString(ke, kAXRoleAttribute) ?? "") == "AXSheet" {
                    collectDialogTexts(ke)
                    break
                }
            }
        }
    }
    return [
        "ok": true,
        "app": front.name,
        "bundle_id": front.bundleID,
        "window_title": front.windowTitle,
        "dialog_context": parts.joined(separator: " | ")
    ]
}

// MARK: - Window Scene List (ALL Displays) & Fuzzy App Matching

func collectVisibleWindowsAllDisplays(maxWindows: Int = 30) -> [[String: Any]] {
    guard let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
        return []
    }
    var out: [[String: Any]] = []
    for item in list {
        let layer = (item[kCGWindowLayer as String] as? Int) ?? 0
        if layer != 0 { continue }
        guard let bDict = item[kCGWindowBounds as String] as? [String: Any],
              let x = bDict["X"] as? Double, let y = bDict["Y"] as? Double,
              let w = bDict["Width"] as? Double, let h = bDict["Height"] as? Double,
              w >= 60, h >= 40 else { continue }
        let app = (item[kCGWindowOwnerName as String] as? String) ?? ""
        if app.isEmpty || app == "Window Server" || app == "Control Center" { continue }
        let title = (item[kCGWindowName as String] as? String) ?? ""
        let pid = (item[kCGWindowOwnerPID as String] as? Int) ?? 0
        let wid = (item[kCGWindowNumber as String] as? Int) ?? 0
        let disp = displayGeometry(containing: CGPoint(x: x + w * 0.5, y: y + h * 0.5))
        out.append([
            "wid": wid, "pid": pid, "app": app, "title": String(title.prefix(80)),
            "display_id": Int(disp.displayID),
            "bounds": [Int(x.rounded()), Int(y.rounded()), Int(w.rounded()), Int(h.rounded())]
        ])
        if out.count >= maxWindows { break }
    }
    return out
}

func collectOtherSpaceRunningApps(excludingPids: Set<Int>) -> [String] {
    let ownPid = ProcessInfo.processInfo.processIdentifier
    var seen = Set<String>()
    var out: [String] = []
    for app in NSWorkspace.shared.runningApplications {
        guard app.activationPolicy == .regular,
              !app.isTerminated,
              app.processIdentifier != ownPid else { continue }
        let pid = Int(app.processIdentifier)
        if excludingPids.contains(pid) { continue }
        guard let name = app.localizedName, !name.isEmpty else { continue }
        if seen.insert(name).inserted {
            out.append(name)
        }
    }
    return out.sorted()
}

private func normName(_ s: String) -> String {
    s.lowercased().filter { $0.isLetter || $0.isNumber }
}

private func editDistance(_ a: String, _ b: String) -> Int {
    let ac = Array(a), bc = Array(b)
    if ac.isEmpty { return bc.count }
    if bc.isEmpty { return ac.count }
    var prev = Array(0...bc.count)
    var cur = [Int](repeating: 0, count: bc.count + 1)
    for i in 1...ac.count {
        cur[0] = i
        for j in 1...bc.count {
            let cost = ac[i - 1] == bc[j - 1] ? 0 : 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        }
        swap(&prev, &cur)
    }
    return prev[bc.count]
}

private func scoreAppMatch(query: String, candidate: String) -> Int {
    let q = normName(query), c = normName(candidate)
    if q.isEmpty || c.isEmpty { return 0 }
    if q == c { return 100 }
    if c.hasPrefix(q) { return 85 }
    if c.contains(q) || q.contains(c) { return 70 }
    let d = editDistance(q, c)
    if q.count >= 4 && d <= 1 { return 60 }
    if q.count >= 6 && d <= 2 { return 50 }
    return 0
}

private func findAppURL(named query: String) -> URL? {
    let fm = FileManager.default
    let dirs = ["/Applications", "/System/Applications", "/System/Applications/Utilities",
                (NSHomeDirectory() as NSString).appendingPathComponent("Applications")]
    var bestScore = 0
    var bestURL: URL? = nil
    for dir in dirs {
        guard let items = try? fm.contentsOfDirectory(atPath: dir) else { continue }
        for item in items where item.hasSuffix(".app") {
            let base = String(item.dropLast(4))
            let sc = scoreAppMatch(query: query, candidate: base)
            if sc > bestScore {
                bestScore = sc
                bestURL = URL(fileURLWithPath: (dir as NSString).appendingPathComponent(item))
            }
        }
    }
    return bestScore >= 60 ? bestURL : nil
}

private func findRunningApp(named query: String) -> NSRunningApplication? {
    var bestScore = 0
    var bestApp: NSRunningApplication? = nil
    for app in NSWorkspace.shared.runningApplications where app.activationPolicy == .regular {
        let name = app.localizedName ?? ""
        let sc = scoreAppMatch(query: query, candidate: name)
        if sc > bestScore { bestScore = sc; bestApp = app }
    }
    return bestScore >= 60 ? bestApp : nil
}

// MARK: - Synthetic Input Tracker, Private Event Source & Keyboard Layout Table

private let kLastaEventTag: Int64 = 0x534B5944_49564502

@inline(__always)
private func makePrivateEventSource() -> CGEventSource? {
    CGEventSource(stateID: .privateState)
}

final class SyntheticTracker: @unchecked Sendable {
    private let lock = NSLock()
    private var overrideArmed = false
    private var heldMouseButton: CGMouseButton? = nil
    private var mouseDownOrigin: CGPoint? = nil
    private var lastSyntheticPos: CGPoint? = nil

    func isSyntheticEvent(_ ev: CGEvent) -> Bool {
        ev.getIntegerValueField(.eventSourceUserData) == kLastaEventTag
    }

    func post(_ ev: CGEvent?) {
        guard let ev else { return }
        ev.setIntegerValueField(.eventSourceUserData, value: kLastaEventTag)
        ev.post(tap: .cghidEventTap)
    }

    func setOverrideArmed(_ armed: Bool) {
        lock.lock(); overrideArmed = armed; lock.unlock()
    }

    func isOverrideArmed() -> Bool {
        lock.lock(); defer { lock.unlock() }; return overrideArmed
    }

    func recordSyntheticCursor(_ pt: CGPoint) {
        lock.lock(); lastSyntheticPos = pt; lock.unlock()
    }

    func consumeSyntheticCursor() -> CGPoint? {
        lock.lock(); defer { lock.unlock() }
        let p = lastSyntheticPos
        lastSyntheticPos = nil
        return p
    }

    func recordMouseDown(button: CGMouseButton, origin: CGPoint) {
        lock.lock(); heldMouseButton = button; mouseDownOrigin = origin; lock.unlock()
    }

    func recordMouseUp() {
        lock.lock(); heldMouseButton = nil; mouseDownOrigin = nil; lock.unlock()
    }

    func emergencyReleaseHeld() {
        lock.lock()
        let btn = heldMouseButton
        let origin = mouseDownOrigin
        heldMouseButton = nil
        mouseDownOrigin = nil
        overrideArmed = false
        lock.unlock()

        let src = makePrivateEventSource()
        if let btn {
            let pt = origin ?? currentCursorTopLeft()
            if let orig = origin {
                let mv = CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: orig, mouseButton: btn)
                mv?.flags = []
                post(mv)
            }
            let upT: CGEventType = (btn == .right) ? .rightMouseUp : ((btn == .center) ? .otherMouseUp : .leftMouseUp)
            let up = CGEvent(mouseEventSource: src, mouseType: upT, mouseCursorPosition: pt, mouseButton: btn)
            up?.flags = []
            post(up)
        }
        if let rst = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: false) {
            rst.type = .flagsChanged
            rst.flags = []
            post(rst)
        }
    }
}

let gSynthetic = SyntheticTracker()

private let kNamedKeyCodes: [String: CGKeyCode] = [
    "return": 36, "enter": 36, "tab": 48, "space": 49,
    "backspace": 51, "delete": 51, "esc": 53, "escape": 53,
    "forwarddelete": 117, "home": 115, "end": 119, "pageup": 116, "pagedown": 121,
    "left": 123, "right": 124, "down": 125, "up": 126,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97,
    "f7": 98, "f8": 100, "f9": 101, "f10": 109, "f11": 103, "f12": 111
]

final class KeyboardLayoutMap: @unchecked Sendable {
    static let shared = KeyboardLayoutMap()
    private let lock = NSLock()
    private var charToKey: [Character: (CGKeyCode, Bool)] = [:]
    private var loaded = false

    func buildOnMain() {
        var map: [Character: (CGKeyCode, Bool)] = [:]
        let srcObj: TISInputSource? =
            TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue()
            ?? TISCopyCurrentASCIICapableKeyboardLayoutInputSource()?.takeRetainedValue()
        if let src = srcObj,
           let rawPtr = TISGetInputSourceProperty(src, kTISPropertyUnicodeKeyLayoutData) {
            let dataRef = unsafeBitCast(rawPtr, to: CFData.self)
            if let bytePtr = CFDataGetBytePtr(dataRef) {
                let layoutPtr = bytePtr.withMemoryRebound(to: UCKeyboardLayout.self, capacity: 1) { $0 }
                let kbdType = UInt32(LMGetKbdType())
                // Unshifted pass first so unshifted characters never claim shift=true
                for (modState, needsShift) in [(UInt32(0), false), (UInt32(shiftKey >> 8) & 0xFF, true)] {
                    for kc: UInt16 in 0..<128 {
                        var deadKeyState: UInt32 = 0
                        var chars = [UniChar](repeating: 0, count: 4)
                        var actualLen = 0
                        let st = UCKeyTranslate(
                            layoutPtr, kc, UInt16(kUCKeyActionDisplay), modState, kbdType,
                            OptionBits(kUCKeyTranslateNoDeadKeysMask), &deadKeyState, chars.count, &actualLen, &chars
                        )
                        if st == noErr && actualLen == 1 {
                            let s = String(utf16CodeUnits: chars, count: 1)
                            if let ch = s.first, map[ch] == nil {
                                map[ch] = (CGKeyCode(kc), needsShift)
                            }
                        }
                    }
                }
            }
        }
        lock.lock()
        charToKey = map
        loaded = true
        lock.unlock()
    }

    func lookup(_ ch: Character) -> (CGKeyCode, Bool)? {
        lock.lock()
        let isLoaded = loaded
        let hit = charToKey[ch]
        lock.unlock()
        if isLoaded { return hit }
        if Thread.isMainThread { buildOnMain() } else { DispatchQueue.main.sync { self.buildOnMain() } }
        lock.lock(); defer { lock.unlock() }; return charToKey[ch]
    }
}

private let kTerminalBundleIDs: Set<String> = [
    "com.mitchellh.ghostty", "com.apple.Terminal", "com.googlecode.iterm2",
    "dev.warp.Warp-Stable", "org.alacritty", "net.kovidgoyal.kitty", "com.github.wez.wezterm"
]

// MARK: - CoreAudio Volume & Native Media Keys

private func defaultOutputAudioDevice() -> AudioDeviceID {
    var devID = AudioDeviceID(0)
    var size = UInt32(MemoryLayout<AudioDeviceID>.size)
    var addr = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyDefaultOutputDevice,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
    return AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &devID) == noErr ? devID : 0
}

private func executeMediaAction(_ action: [String: Any]) -> [String: Any] {
    let op = (action["action"] as? String ?? "").lowercased()
    switch op {
    case "volume_up", "volume_down", "volume_set", "mute", "unmute", "toggle_mute":
        let dev = defaultOutputAudioDevice()
        guard dev != 0 else { return ["ok": false, "error": "No default audio output device"] }
        var volAddr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwareServiceDeviceProperty_VirtualMainVolume,
            mScope: kAudioDevicePropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain
        )
        var muteAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyMute,
            mScope: kAudioDevicePropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain
        )
        guard AudioObjectHasProperty(dev, &volAddr) else {
            return ["ok": false, "error": "Output device does not support scalar volume control"]
        }
        let hasMute = AudioObjectHasProperty(dev, &muteAddr)
        func getVol() -> Float32? {
            var v: Float32 = 0; var sz = UInt32(MemoryLayout<Float32>.size)
            return AudioObjectGetPropertyData(dev, &volAddr, 0, nil, &sz, &v) == noErr ? v : nil
        }
        func setVol(_ v: Float32) -> Bool {
            var val = max(Float32(0.0), min(Float32(1.0), v))
            return AudioObjectSetPropertyData(dev, &volAddr, 0, nil, UInt32(MemoryLayout<Float32>.size), &val) == noErr
        }
        func getMute() -> Bool {
            guard hasMute else { return false }
            var m: UInt32 = 0; var sz = UInt32(MemoryLayout<UInt32>.size)
            return AudioObjectGetPropertyData(dev, &muteAddr, 0, nil, &sz, &m) == noErr && m != 0
        }
        func setMute(_ muted: Bool) {
            guard hasMute else { return }
            var m: UInt32 = muted ? 1 : 0
            _ = AudioObjectSetPropertyData(dev, &muteAddr, 0, nil, UInt32(MemoryLayout<UInt32>.size), &m)
        }
        guard let curV = getVol() else { return ["ok": false, "error": "Could not read volume"] }
        let delta = Float32((action["delta"] as? Int) ?? 10) / 100.0
        switch op {
        case "volume_up":
            setMute(false)
            let nv = min(Float32(1.0), curV + delta)
            _ = setVol(nv)
            return ["ok": true, "action": op, "volume": Int((nv * 100.0).rounded())]
        case "volume_down":
            setMute(false)
            let nv = max(Float32(0.0), curV - delta)
            _ = setVol(nv)
            return ["ok": true, "action": op, "volume": Int((nv * 100.0).rounded())]
        case "volume_set":
            let lvl = max(0, min(100, (action["level"] as? Int) ?? 50))
            setMute(false)
            _ = setVol(Float32(lvl) / 100.0)
            return ["ok": true, "action": op, "volume": lvl]
        case "mute":
            if hasMute { setMute(true) } else { _ = setVol(0.0) }
            return ["ok": true, "action": op, "volume": 0]
        case "unmute":
            setMute(false)
            return ["ok": true, "action": op, "volume": Int((curV * 100.0).rounded())]
        default:
            let nextM = !getMute()
            setMute(nextM)
            return ["ok": true, "action": op, "muted": nextM, "volume": nextM ? 0 : Int((curV * 100.0).rounded())]
        }

    case "play_pause", "next_track", "prev_track":
        // NX_KEYTYPE_PLAY = 16, NX_KEYTYPE_NEXT = 17, NX_KEYTYPE_PREVIOUS = 18
        let keyType: Int = (op == "play_pause") ? 16 : ((op == "next_track") ? 17 : 18)
        for stateFlags in [0xa00, 0xb00] {
            let data1 = (keyType << 16) | stateFlags
            if let nsEv = NSEvent.otherEvent(
                with: .systemDefined, location: .zero, modifierFlags: NSEvent.ModifierFlags(rawValue: UInt(stateFlags)),
                timestamp: 0, windowNumber: 0, context: nil, subtype: 8, data1: data1, data2: -1
            ), let cgEv = nsEv.cgEvent {
                gSynthetic.post(cgEv)
            }
            usleep(12_000)
        }
        return ["ok": true, "action": op]

    default:
        return ["ok": false, "error": "Unknown media action '\(op)'"]
    }
}

// MARK: - App & Window Actions

private func executeAppAction(_ action: [String: Any]) -> [String: Any] {
    let op = (action["action"] as? String ?? "").lowercased()
    let target = (action["target"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
    let urlStr = (action["url"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)

    switch op {
    case "open", "focus":
        guard !target.isEmpty else { return ["ok": false, "error": "Missing target app name"] }
        if let running = findRunningApp(named: target) {
            running.unhide()
            running.activate(options: [.activateAllWindows])
            return ["ok": true, "action": op, "app": running.localizedName ?? target, "pid": Int(running.processIdentifier)]
        }
        if op == "focus" {
            return ["ok": false, "error": "App '\(target)' is not running"]
        }
        if let appURL = findAppURL(named: target) {
            let cfg = NSWorkspace.OpenConfiguration()
            cfg.activates = true
            let sem = DispatchSemaphore(value: 0)
            let errBox = ResultBox<String>()
            NSWorkspace.shared.openApplication(at: appURL, configuration: cfg) { _, err in
                if let err { errBox.set(err.localizedDescription) }
                sem.signal()
            }
            _ = sem.wait(timeout: .now() + .seconds(3))
            if let e = errBox.get() { return ["ok": false, "error": e] }
            return ["ok": true, "action": "open", "app": appURL.deletingPathExtension().lastPathComponent]
        }
        return ["ok": false, "error": "App '\(target)' not found"]

    case "quit":
        guard !target.isEmpty else { return ["ok": false, "error": "Missing target app name"] }
        guard let running = findRunningApp(named: target) else {
            return ["ok": false, "error": "App '\(target)' is not running"]
        }
        let ok = running.terminate()
        return ["ok": ok, "action": "quit", "app": running.localizedName ?? target]

    case "open_url":
        let raw = !urlStr.isEmpty ? urlStr : target
        guard let u = URL(string: raw), u.scheme != nil else {
            return ["ok": false, "error": "Invalid URL '\(raw)'"]
        }
        let ok = NSWorkspace.shared.open(u)
        return ["ok": ok, "action": "open_url", "url": u.absoluteString]

    case "window_list":
        let wins = collectVisibleWindowsAllDisplays()
        let visiblePids = Set(wins.compactMap { $0["pid"] as? Int })
        let otherApps = collectOtherSpaceRunningApps(excludingPids: visiblePids)
        return ["ok": true, "action": "window_list", "windows": wins, "other_running_apps": otherApps]

    case "window_focus", "window_close", "window_minimize", "window_fill", "window_fullscreen":
        let wins = collectVisibleWindowsAllDisplays()
        var matched: [String: Any]? = nil
        if !target.isEmpty {
            var bestWin: [String: Any]? = nil
            var bestScore = 0
            for w in wins {
                let appS = (w["app"] as? String) ?? ""
                let titleS = (w["title"] as? String) ?? ""
                let sc = max(
                    scoreAppMatch(query: target, candidate: appS),
                    scoreAppMatch(query: target, candidate: appS + " " + titleS)
                )
                if sc > bestScore {
                    bestScore = sc
                    bestWin = w
                }
            }
            if bestScore >= 50 {
                matched = bestWin
            } else if let running = findRunningApp(named: target) {
                running.unhide()
                running.activate(options: [.activateAllWindows])
                if op == "window_focus" {
                    return [
                        "ok": true,
                        "action": op,
                        "app": running.localizedName ?? target,
                        "pid": Int(running.processIdentifier),
                        "switched_space": true
                    ]
                }
                matched = ["pid": Int(running.processIdentifier), "app": running.localizedName ?? target]
            } else {
                return ["ok": false, "error": "No running window or app matching '\(target)'"]
            }
        } else {
            let fp = Int(frontmostAppInfo().pid)
            matched = wins.first { ($0["pid"] as? Int) == fp } ?? wins.first
        }
        guard let winInfo = matched, let pid = winInfo["pid"] as? Int else {
            if op == "window_fullscreen" && target.isEmpty {
                let hk = postHotkey(keys: ["ctrl", "cmd", "f"])
                return ["ok": (hk["ok"] as? Bool) == true, "action": op, "app": frontmostAppInfo().name, "via": "hotkey"]
            }
            return ["ok": false, "error": "No matching window found"]
        }
        guard AXIsProcessTrusted() else { return ["ok": false, "error": "Accessibility permission required"] }
        let app = NSRunningApplication(processIdentifier: pid_t(pid))
        app?.unhide()
        app?.activate(options: [.activateAllWindows])

        let axApp = makeAxApp(pid_t(pid))
        var wRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(axApp, kAXFocusedWindowAttribute as CFString, &wRef) == .success ||
              AXUIElementCopyAttributeValue(axApp, kAXMainWindowAttribute as CFString, &wRef) == .success,
              let rawW = wRef else {
            if op == "window_fullscreen" {
                usleep(40_000)
                let hk = postHotkey(keys: ["ctrl", "cmd", "f"])
                return ["ok": (hk["ok"] as? Bool) == true, "action": op, "app": (winInfo["app"] as? String) ?? "", "via": "hotkey"]
            }
            return ["ok": op == "window_focus", "action": op, "app": (winInfo["app"] as? String) ?? ""]
        }
        let axWin = withAxTimeout(rawW as! AXUIElement)
        if op == "window_focus" {
            AXUIElementPerformAction(axWin, kAXRaiseAction as CFString)
            return ["ok": true, "action": op, "app": (winInfo["app"] as? String) ?? ""]
        }
        if op == "window_minimize" {
            let st = AXUIElementSetAttributeValue(axWin, kAXMinimizedAttribute as CFString, kCFBooleanTrue)
            return ["ok": st == .success, "action": op, "app": (winInfo["app"] as? String) ?? ""]
        }
        if op == "window_close" {
            var btnRef: CFTypeRef?
            if AXUIElementCopyAttributeValue(axWin, kAXCloseButtonAttribute as CFString, &btnRef) == .success, let b = btnRef {
                let st = AXUIElementPerformAction(withAxTimeout(b as! AXUIElement), kAXPressAction as CFString)
                return ["ok": st == .success, "action": op, "app": (winInfo["app"] as? String) ?? ""]
            }
            return ["ok": false, "error": "Window has no close button"]
        }
        if op == "window_fullscreen" {
            let mode = (action["mode"] as? String ?? "toggle").lowercased()
            var fsRef: CFTypeRef?
            if AXUIElementCopyAttributeValue(axWin, "AXFullScreen" as CFString, &fsRef) == .success,
               let curFS = (fsRef as? NSNumber)?.boolValue {
                if (mode == "on" && curFS) || (mode == "off" && !curFS) {
                    return ["ok": true, "action": op, "app": (winInfo["app"] as? String) ?? "", "fullscreen": curFS]
                }
                let wantFS = (mode == "on") ? true : ((mode == "off") ? false : !curFS)
                let nextFS: CFBoolean = wantFS ? kCFBooleanTrue : kCFBooleanFalse
                if AXUIElementSetAttributeValue(axWin, "AXFullScreen" as CFString, nextFS) == .success {
                    return ["ok": true, "action": op, "app": (winInfo["app"] as? String) ?? "", "fullscreen": wantFS]
                }
            }
            var fsBtnRef: CFTypeRef?
            if AXUIElementCopyAttributeValue(axWin, "AXFullScreenButton" as CFString, &fsBtnRef) == .success, let b = fsBtnRef {
                if AXUIElementPerformAction(withAxTimeout(b as! AXUIElement), kAXPressAction as CFString) == .success {
                    return ["ok": true, "action": op, "app": (winInfo["app"] as? String) ?? ""]
                }
            }
            usleep(40_000)
            let hk = postHotkey(keys: ["ctrl", "cmd", "f"])
            return ["ok": (hk["ok"] as? Bool) == true, "action": op, "app": (winInfo["app"] as? String) ?? "", "via": "hotkey"]
        }
        // window_fill: resize to NSScreen.visibleFrame (desktop-filling without entering macOS Spaces full screen)
        let dispID = CGDirectDisplayID((winInfo["display_id"] as? Int) ?? Int(CGMainDisplayID()))
        let geom = displayGeometry(for: dispID)
        var targetRect = geom.bounds
        if let scr = nsScreen(for: dispID) {
            let vf = scr.visibleFrame
            let primaryH = CGDisplayBounds(CGMainDisplayID()).height
            targetRect = CGRect(x: vf.origin.x, y: primaryH - vf.origin.y - vf.height, width: vf.width, height: vf.height)
        }
        var pt = targetRect.origin
        var sz = targetRect.size
        if let pVal = AXValueCreate(.cgPoint, &pt), let sVal = AXValueCreate(.cgSize, &sz) {
            _ = AXUIElementSetAttributeValue(axWin, kAXPositionAttribute as CFString, pVal)
            _ = AXUIElementSetAttributeValue(axWin, kAXSizeAttribute as CFString, sVal)
        }
        return ["ok": true, "action": op, "app": (winInfo["app"] as? String) ?? ""]

    default:
        return ["ok": false, "error": "Unknown app action '\(op)'"]
    }
}

// MARK: - Hardened Isolated-Source HID Executor

private func postHotkey(keys: [String]) -> [String: Any] {
    var mods: CGEventFlags = []
    var mainKeyName: String? = nil
    for raw in keys {
        let k = raw.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        switch k {
        case "cmd", "command", "meta", "super": mods.insert(.maskCommand)
        case "ctrl", "control": mods.insert(.maskControl)
        case "opt", "option", "alt": mods.insert(.maskAlternate)
        case "shift": mods.insert(.maskShift)
        case "fn": mods.insert(.maskSecondaryFn)
        default:
            if mainKeyName != nil {
                return ["ok": false, "error": "Multiple non-modifier keys in hotkey: \(keys)"]
            }
            mainKeyName = raw
        }
    }
    guard let mk = mainKeyName else {
        return ["ok": false, "error": "Hotkey requires a non-modifier key"]
    }
    let keyCode: CGKeyCode
    if let named = kNamedKeyCodes[mk.lowercased()] {
        keyCode = named
    } else if mk.count == 1, let ch = mk.first, let (kc, needsShift) = KeyboardLayoutMap.shared.lookup(ch) {
        keyCode = kc
        if needsShift { mods.insert(.maskShift) }
    } else {
        return ["ok": false, "error": "Unknown key '\(mk)'. Use a single character or one of: return, tab, space, escape, delete, up, down, left, right, f1..f12, home, end, pageup, pagedown."]
    }

    let src = makePrivateEventSource()
    if !mods.isEmpty, let modDown = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: true) {
        modDown.type = .flagsChanged
        modDown.flags = mods
        gSynthetic.post(modDown)
        usleep(6_000)
    }
    let kd = CGEvent(keyboardEventSource: src, virtualKey: keyCode, keyDown: true)
    let ku = CGEvent(keyboardEventSource: src, virtualKey: keyCode, keyDown: false)
    kd?.flags = mods
    ku?.flags = mods
    gSynthetic.post(kd)
    usleep(12_000)
    gSynthetic.post(ku)
    usleep(6_000)
    // ALWAYS reset flags cleanly so modifiers can NEVER stick on subsequent clicks/keys!
    if !mods.isEmpty, let modUp = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: false) {
        modUp.type = .flagsChanged
        modUp.flags = []
        gSynthetic.post(modUp)
        usleep(4_000)
    }
    return ["ok": true, "keys": keys]
}

func pasteLongTextSafely(_ text: String) -> Bool {
    // Archive ALL pasteboard items and types (preserving images, files, RTF!)
    let pb = NSPasteboard.general
    var savedItems: [[(NSPasteboard.PasteboardType, Data)]] = []
    for item in pb.pasteboardItems ?? [] {
        var pairs: [(NSPasteboard.PasteboardType, Data)] = []
        for t in item.types {
            if let d = item.data(forType: t) { pairs.append((t, d)) }
        }
        if !pairs.isEmpty { savedItems.append(pairs) }
    }

    pb.clearContents()
    let tempItem = NSPasteboardItem()
    tempItem.setString(text, forType: .string)
    tempItem.setData(Data(), forType: NSPasteboard.PasteboardType("org.nspasteboard.TransientType"))
    tempItem.setData(Data(), forType: NSPasteboard.PasteboardType("org.nspasteboard.AutoGeneratedType"))
    pb.writeObjects([tempItem])
    usleep(20_000)

    _ = postHotkey(keys: ["cmd", "v"])
    usleep(120_000)

    // Restore original clipboard intact
    pb.clearContents()
    if !savedItems.isEmpty {
        let restored: [NSPasteboardItem] = savedItems.map { pairs in
            let it = NSPasteboardItem()
            for (t, d) in pairs { it.setData(d, forType: t) }
            return it
        }
        pb.writeObjects(restored)
    }
    return true
}

private func executeTypeText(text: String, submit: Bool, clear: Bool) -> [String: Any] {
    let front = frontmostAppInfo()
    var focusedRole = ""
    if AXIsProcessTrusted(), front.pid > 0 {
        let axApp = makeAxApp(front.pid)
        var fRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(axApp, kAXFocusedUIElementAttribute as CFString, &fRef) == .success, let f = fRef {
            focusedRole = axString(withAxTimeout(f as! AXUIElement), kAXRoleAttribute) ?? ""
        }
    }

    if clear {
        if kTerminalBundleIDs.contains(front.bundleID) {
            _ = postHotkey(keys: ["ctrl", "e"])
            usleep(10_000)
            _ = postHotkey(keys: ["ctrl", "u"])
            usleep(25_000)
        } else {
            _ = postHotkey(keys: ["cmd", "a"])
            usleep(25_000)
            _ = postHotkey(keys: ["delete"])
            usleep(25_000)
        }
    }

    let normalized = text.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
    if normalized.count > 200 {
        _ = pasteLongTextSafely(normalized)
    } else {
        let src = makePrivateEventSource()
        for scalar in normalized.unicodeScalars {
            let ch = Character(scalar)
            if ch == "\n" {
                let kd = CGEvent(keyboardEventSource: src, virtualKey: 36, keyDown: true)
                let ku = CGEvent(keyboardEventSource: src, virtualKey: 36, keyDown: false)
                kd?.flags = []; ku?.flags = []
                gSynthetic.post(kd); usleep(4_000); gSynthetic.post(ku); usleep(4_000)
            } else if ch == "\t" {
                let kd = CGEvent(keyboardEventSource: src, virtualKey: 48, keyDown: true)
                let ku = CGEvent(keyboardEventSource: src, virtualKey: 48, keyDown: false)
                kd?.flags = []; ku?.flags = []
                gSynthetic.post(kd); usleep(4_000); gSynthetic.post(ku); usleep(4_000)
            } else if scalar.isASCII, let (kc, needsShift) = KeyboardLayoutMap.shared.lookup(ch) {
                let flags: CGEventFlags = needsShift ? .maskShift : []
                let kd = CGEvent(keyboardEventSource: src, virtualKey: kc, keyDown: true)
                let ku = CGEvent(keyboardEventSource: src, virtualKey: kc, keyDown: false)
                kd?.flags = flags; ku?.flags = flags
                gSynthetic.post(kd); usleep(4_000); gSynthetic.post(ku); usleep(4_000)
            } else {
                var utf16 = Array(String(ch).utf16)
                let kd = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: true)
                let ku = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: false)
                kd?.flags = []; ku?.flags = []
                kd?.keyboardSetUnicodeString(stringLength: utf16.count, unicodeString: &utf16)
                ku?.keyboardSetUnicodeString(stringLength: utf16.count, unicodeString: &utf16)
                gSynthetic.post(kd); usleep(5_000); gSynthetic.post(ku); usleep(5_000)
            }
        }
        // Reset flags defensively
        if let rst = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: false) {
            rst.type = .flagsChanged; rst.flags = []; gSynthetic.post(rst)
        }
    }

    if submit {
        usleep(15_000)
        _ = postHotkey(keys: ["return"])
    }
    return ["ok": true, "typed_chars": normalized.count, "submit": submit, "focused_role": focusedRole, "app": front.name]
}

private func executeClick(gx: Double?, gy: Double?, id: Int?, button: String, clicks: Int) -> [String: Any] {
    var targetPt: CGPoint
    var resolvedLabel = ""
    if let elemId = id {
        guard let item = gAxCache.lookup(elemId) else {
            return ["ok": false, "stale_target": true, "error": "AX element #\(elemId) is stale or missing; call see_screen again."]
        }
        targetPt = CGPoint(x: item.rect.midX, y: item.rect.midY)
        resolvedLabel = item.label
    } else if let x = gx, let y = gy {
        targetPt = CGPoint(x: x, y: y)
    } else {
        return ["ok": false, "error": "click requires either id or (gx, gy)"]
    }

    let geom = displayGeometry(containing: targetPt)
    targetPt = geom.clampGlobal(targetPt)

    // Deterministic 350ms click reticle feedback (0 LLM tokens!)
    let reticlePt = targetPt
    Task { @MainActor in
        DrawManager.shared.showClickReticle(at: reticlePt)
    }

    return gOwnWindows.withHudDodgedIfNeeded(pt: targetPt) {
        // If clicking an inactive window, activate its owner first so macOS doesn't swallow click 1
        let probe = inspectPointAt(gx: Double(targetPt.x), gy: Double(targetPt.y))
        let frontPid = frontmostAppInfo().pid
        if let topPid = probe["pid"] as? Int, topPid > 0, pid_t(topPid) != frontPid {
            if let targetApp = NSRunningApplication(processIdentifier: pid_t(topPid)), targetApp.activationPolicy == .regular {
                targetApp.activate(options: [])
                usleep(45_000)
            }
        }

        let btn: CGMouseButton = (button == "right") ? .right : ((button == "middle") ? .center : .left)
        let downT: CGEventType = (btn == .right) ? .rightMouseDown : ((btn == .center) ? .otherMouseDown : .leftMouseDown)
        let upT: CGEventType = (btn == .right) ? .rightMouseUp : ((btn == .center) ? .otherMouseUp : .leftMouseUp)

        let src = makePrivateEventSource()
        gSynthetic.recordSyntheticCursor(targetPt)
        let mv = CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: targetPt, mouseButton: btn)
        mv?.flags = []
        gSynthetic.post(mv)
        usleep(15_000)

        let nClicks = max(1, min(3, clicks))
        for c in 1...nClicks {
            let dn = CGEvent(mouseEventSource: src, mouseType: downT, mouseCursorPosition: targetPt, mouseButton: btn)
            let up = CGEvent(mouseEventSource: src, mouseType: upT, mouseCursorPosition: targetPt, mouseButton: btn)
            dn?.flags = []
            up?.flags = []
            dn?.setIntegerValueField(.mouseEventClickState, value: Int64(c))
            up?.setIntegerValueField(.mouseEventClickState, value: Int64(c))
            gSynthetic.recordMouseDown(button: btn, origin: targetPt)
            gSynthetic.post(dn)
            usleep(20_000)
            gSynthetic.post(up)
            gSynthetic.recordMouseUp()
            if c < nClicks { usleep(45_000) }
        }
        return ["ok": true, "gx": Int(targetPt.x.rounded()), "gy": Int(targetPt.y.rounded()), "label": resolvedLabel]
    }
}

private func executeScroll(direction: String, amount: Int, gx: Double?, gy: Double?) -> [String: Any] {
    let pt: CGPoint
    if let x = gx, let y = gy {
        pt = displayGeometry(containing: CGPoint(x: x, y: y)).clampGlobal(CGPoint(x: x, y: y))
    } else if let wr = frontmostAppInfo().windowRect, wr.width >= 60, wr.height >= 60 {
        pt = CGPoint(x: wr.midX, y: wr.midY)
    } else {
        let g = activeDisplayGeometry()
        pt = CGPoint(x: g.bounds.midX, y: g.bounds.midY)
    }

    let mag = Int32(max(1, min(25, amount)))
    var dy: Int32 = 0
    var dx: Int32 = 0
    switch direction.lowercased() {
    case "down": dy = -mag
    case "up": dy = mag
    case "right": dx = -mag
    case "left": dx = mag
    default: return ["ok": false, "error": "Invalid scroll direction '\(direction)'; use down/up/left/right"]
    }

    return gOwnWindows.withHudDodgedIfNeeded(pt: pt) {
        let src = makePrivateEventSource()
        gSynthetic.recordSyntheticCursor(pt)
        let mv = CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: pt, mouseButton: .left)
        mv?.flags = []
        gSynthetic.post(mv)
        usleep(10_000)

        if let ev = CGEvent(scrollWheelEvent2Source: src, units: .line, wheelCount: 2, wheel1: dy, wheel2: dx, wheel3: 0) {
            ev.flags = []
            gSynthetic.post(ev)
        }
        return ["ok": true, "direction": direction, "amount": Int(mag), "gx": Int(pt.x.rounded()), "gy": Int(pt.y.rounded())]
    }
}

private func executeDrag(x1: Double, y1: Double, x2: Double, y2: Double) -> [String: Any] {
    let p1 = displayGeometry(containing: CGPoint(x: x1, y: y1)).clampGlobal(CGPoint(x: x1, y: y1))
    let p2 = displayGeometry(containing: CGPoint(x: x2, y: y2)).clampGlobal(CGPoint(x: x2, y: y2))
    return gOwnWindows.withHudDodgedIfNeeded(pt: p1) {
        let src = makePrivateEventSource()

        gSynthetic.recordSyntheticCursor(p1)
        let mv1 = CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: p1, mouseButton: .left)
        mv1?.flags = []
        gSynthetic.post(mv1)
        usleep(15_000)

        let dn = CGEvent(mouseEventSource: src, mouseType: .leftMouseDown, mouseCursorPosition: p1, mouseButton: .left)
        dn?.flags = []
        gSynthetic.recordMouseDown(button: .left, origin: p1)
        gSynthetic.post(dn)
        usleep(25_000)

        let steps = 8
        for i in 1...steps {
            let t = CGFloat(i) / CGFloat(steps)
            let cur = CGPoint(x: p1.x + (p2.x - p1.x) * t, y: p1.y + (p2.y - p1.y) * t)
            gSynthetic.recordSyntheticCursor(cur)
            let dr = CGEvent(mouseEventSource: src, mouseType: .leftMouseDragged, mouseCursorPosition: cur, mouseButton: .left)
            dr?.flags = []
            gSynthetic.post(dr)
            usleep(12_000)
        }

        let up = CGEvent(mouseEventSource: src, mouseType: .leftMouseUp, mouseCursorPosition: p2, mouseButton: .left)
        up?.flags = []
        gSynthetic.post(up)
        gSynthetic.recordMouseUp()
        return ["ok": true, "from": [Int(p1.x.rounded()), Int(p1.y.rounded())], "to": [Int(p2.x.rounded()), Int(p2.y.rounded())]]
    }
}

// MARK: - Listen-Only CGEventTap Hardware Kill Switch (Fixed Anchor Tracking)

final class InputTapGuard: @unchecked Sendable {
    typealias Handler = @Sendable (CGEventType, CGPoint, CGKeyCode, CGEventFlags) -> Void
    private let handler: Handler
    private var tap: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private var runLoop: CFRunLoop?
    private var thread: Thread?

    init(handler: @escaping Handler) { self.handler = handler }

    func start() -> Bool {
        let events: [CGEventType] = [.mouseMoved, .leftMouseDown, .rightMouseDown, .scrollWheel, .keyDown]
        var mask: CGEventMask = 0
        for t in events { mask |= (1 << t.rawValue) }
        let userInfo = Unmanaged.passUnretained(self).toOpaque()
        let callback: CGEventTapCallBack = { _, type, event, refcon in
            guard let refcon else { return Unmanaged.passUnretained(event) }
            let me = Unmanaged<InputTapGuard>.fromOpaque(refcon).takeUnretainedValue()
            if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                if let t = me.tap { CGEvent.tapEnable(tap: t, enable: true) }
                return Unmanaged.passUnretained(event)
            }
            if gSynthetic.isSyntheticEvent(event) { return Unmanaged.passUnretained(event) }
            let isAnnotClearEvent = gOwnWindows.hasAnnotations() && (type == .scrollWheel || type == .leftMouseDown || type == .rightMouseDown)
            if type != .keyDown && !gSynthetic.isOverrideArmed() && !isAnnotClearEvent {
                return Unmanaged.passUnretained(event)
            }
            me.handler(type, event.location, CGKeyCode(event.getIntegerValueField(.keyboardEventKeycode)), event.flags)
            return Unmanaged.passUnretained(event)
        }
        guard let port = CGEvent.tapCreate(
            tap: .cgSessionEventTap, place: .headInsertEventTap, options: .listenOnly,
            eventsOfInterest: mask, callback: callback, userInfo: userInfo
        ) else { return false }
        self.tap = port
        let src = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, port, 0)
        self.runLoopSource = src
        let thr = Thread { [weak self] in
            guard let self, let src = self.runLoopSource, let port = self.tap else { return }
            let rl = CFRunLoopGetCurrent()
            self.runLoop = rl
            CFRunLoopAddSource(rl, src, .commonModes)
            CGEvent.tapEnable(tap: port, enable: true)
            CFRunLoopRun()
        }
        thr.name = "lasta.input.tap"
        self.thread = thr
        thr.start()
        return true
    }

    func stop() {
        if let port = tap { CGEvent.tapEnable(tap: port, enable: false) }
        if let rl = runLoop { CFRunLoopStop(rl) }
        tap = nil; runLoopSource = nil; runLoop = nil; thread = nil
    }
}

// MARK: - Serialized Action Actor

@available(macOS 14.0, *)
actor ActionSerializer {
    private let capturer = OnDemandCapturer()

    func capture(visionSock: String?, maxEdge: Int, zoomRect: CGRect?, displayID: CGDirectDisplayID?) async -> [String: Any] {
        await capturer.capture(visionSock: visionSock, maxEdge: maxEdge, zoomRectGlobal: zoomRect, requestedDisplayID: displayID)
    }

    func captureBoxed(visionSock: String?, maxEdge: Int, zoomRect: CGRect?, displayID: CGDirectDisplayID?) async -> UnsafeSendableBox<[String: Any]> {
        UnsafeSendableBox(value: await capturer.capture(visionSock: visionSock, maxEdge: maxEdge, zoomRectGlobal: zoomRect, requestedDisplayID: displayID))
    }

    func runAction(_ action: [String: Any]) -> [String: Any] {
        let kind = (action["type"] as? String ?? "").lowercased()
        switch kind {
        case "click":
            return executeClick(
                gx: action["gx"] as? Double, gy: action["gy"] as? Double,
                id: action["id"] as? Int,
                button: (action["button"] as? String ?? "left").lowercased(),
                clicks: (action["clicks"] as? Int) ?? 1
            )
        case "type_text":
            return executeTypeText(
                text: (action["text"] as? String) ?? "",
                submit: (action["submit"] as? Bool) ?? false,
                clear: (action["clear"] as? Bool) ?? false
            )
        case "hotkey":
            let keys = (action["keys"] as? [String]) ?? []
            return postHotkey(keys: keys)
        case "scroll":
            return executeScroll(
                direction: (action["direction"] as? String) ?? "down",
                amount: (action["amount"] as? Int) ?? 5,
                gx: action["gx"] as? Double, gy: action["gy"] as? Double
            )
        case "drag":
            guard let x1 = action["x1"] as? Double, let y1 = action["y1"] as? Double,
                  let x2 = action["x2"] as? Double, let y2 = action["y2"] as? Double else {
                return ["ok": false, "error": "drag requires x1, y1, x2, y2"]
            }
            return executeDrag(x1: x1, y1: y1, x2: x2, y2: y2)
        case "app":
            return executeAppAction(action)
        case "media":
            return executeMediaAction(action)
        default:
            return ["ok": false, "error": "Unknown action type '\(kind)'"]
        }
    }
}

/// Execute ScreenCaptureKit + MIVF ingest concurrently with bounded AX snapshot via Swift `async let`.
@available(macOS 14.0, *)
func captureWithOptionalAx(
    serializer: ActionSerializer,
    visionSock: String?,
    maxEdge: Int,
    zoomRect: CGRect?,
    displayID: CGDirectDisplayID?,
    includeAx: Bool
) async -> UnsafeSendableBox<[String: Any]> {
    if !includeAx {
        return await serializer.captureBoxed(
            visionSock: visionSock,
            maxEdge: maxEdge,
            zoomRect: zoomRect,
            displayID: displayID
        )
    }
    let expectedBounds = expectedCaptureBounds(zoomRectGlobal: zoomRect, requestedDisplayID: displayID)
    async let capTask = serializer.captureBoxed(
        visionSock: visionSock,
        maxEdge: maxEdge,
        zoomRect: zoomRect,
        displayID: displayID
    )
    async let axTask = collectAxSnapshotBoundedAsync(
        bounds: expectedBounds,
        maxElements: 18,
        hardTimeoutMs: 120
    )
    var res = (await capTask).value
    let axSnapshot = (await axTask).value
    if (res["ok"] as? Bool) == true, let b = res["bounds"] as? [Double], b.count == 4 {
        let actualRect = CGRect(x: b[0], y: b[1], width: b[2], height: b[3])
        let sameBounds = abs(actualRect.origin.x - expectedBounds.origin.x) < 1.0
            && abs(actualRect.origin.y - expectedBounds.origin.y) < 1.0
            && abs(actualRect.width - expectedBounds.width) < 1.0
            && abs(actualRect.height - expectedBounds.height) < 1.0
        if sameBounds {
            res["ax"] = axSnapshot
        } else {
            res["ax"] = (await collectAxSnapshotBoundedAsync(
                bounds: actualRect,
                maxElements: 18,
                hardTimeoutMs: 120
            )).value
        }
    }
    return UnsafeSendableBox(value: res)
}

// MARK: - Daemon Controller (MenuBar NSStatusItem + Stdin JSONL RPC)

@available(macOS 14.0, *)
@MainActor
final class DaemonController: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem?
    private var menuStatusHeader: NSMenuItem?
    private var menuAlwaysListenItem: NSMenuItem?
    private var menuCaptionsItem: NSMenuItem?
    private var menuMuteItem: NSMenuItem?
    private var alwaysListeningActive = false
    private var captionsActive = false
    private var isMuted = false
    private var inputTap: InputTapGuard?
    private var lastEscTime = Date.distantPast
    private var lastUserAnchor: CGPoint? = nil
    private var lastOverrideEmit = Date.distantPast
    private let serializer = ActionSerializer()
    private let showMenuBar: Bool

    init(showMenuBar: Bool) {
        self.showMenuBar = showMenuBar
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        KeyboardLayoutMap.shared.buildOnMain()
        _ = DisplayReconfigNotifier.shared
        if showMenuBar { setupMenuBarItem() }
        setupInputTap()
        CaptionManager.shared.installHotKey()
        PttController.shared.onAlwaysListeningChanged = { [weak self] active in
            self?.alwaysListeningActive = active
            self?.menuAlwaysListenItem?.state = active ? .on : .off
            self?.updateStatus(active ? "LISTENING" : "READY")
        }
        startStdinLoop()

        let hasTap = (self.inputTap != nil)
        DispatchQueue.global(qos: .userInitiated).async {
            let geom = activeDisplayGeometry()
            gOut.write([
                "event": "ready",
                "display_id": Int(geom.displayID),
                "display_count": activeDisplayIDs().count,
                "bounds": [Double(geom.bounds.origin.x), Double(geom.bounds.origin.y), Double(geom.bounds.width), Double(geom.bounds.height)],
                "scale": Double(geom.scale),
                "input_tap": hasTap,
                "screen_recording": CGPreflightScreenCaptureAccess(),
                "accessibility": AXIsProcessTrusted()
            ])
        }
    }

    private func setupMenuBarItem() {
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        self.statusItem = item
        updateStatus("READY")

        let menu = NSMenu()
        let hdr = NSMenuItem(title: "Lasta · Ready", action: nil, keyEquivalent: "")
        hdr.isEnabled = false
        menu.addItem(hdr)
        self.menuStatusHeader = hdr
        menu.addItem(.separator())

        let showLastItem = NSMenuItem(title: "Show Last Reply", action: #selector(menuShowLastReply), keyEquivalent: "")
        showLastItem.target = self
        menu.addItem(showLastItem)

        let alwaysItem = NSMenuItem(title: "Always Listening (2× Right ⌘)", action: #selector(menuToggleAlwaysListen), keyEquivalent: "")
        alwaysItem.target = self
        menu.addItem(alwaysItem)
        self.menuAlwaysListenItem = alwaysItem

        let captionsItem = NSMenuItem(title: "Live Captions (⌃⌥C)", action: #selector(menuToggleCaptions), keyEquivalent: "")
        captionsItem.target = self
        menu.addItem(captionsItem)
        self.menuCaptionsItem = captionsItem

        let clearDrawItem = NSMenuItem(title: "Clear Drawings", action: #selector(menuClearDrawings), keyEquivalent: "")
        clearDrawItem.target = self
        menu.addItem(clearDrawItem)

        let muteItem = NSMenuItem(title: "Mute Mic", action: #selector(menuToggleMute), keyEquivalent: "")
        muteItem.target = self
        menu.addItem(muteItem)
        self.menuMuteItem = muteItem

        let stopItem = NSMenuItem(title: "Stop Action (Esc×2)", action: #selector(menuAbortAction), keyEquivalent: "")
        stopItem.target = self
        menu.addItem(stopItem)

        let clearItem = NSMenuItem(title: "Reset Session", action: #selector(menuClearSession), keyEquivalent: "")
        clearItem.target = self
        menu.addItem(clearItem)

        menu.addItem(.separator())
        let quitItem = NSMenuItem(title: "Quit Lasta", action: #selector(menuQuit), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)
        item.menu = menu
    }

    private func updateStatus(_ state: String) {
        guard let btn = statusItem?.button else { return }
        let upper = (state.uppercased() == "READY" && alwaysListeningActive) ? "LISTENING" : state.uppercased()
        let sym: String
        if isMuted {
            sym = "mic.slash.circle"
        } else {
            switch upper {
            case "ACTING", "THINKING", "CAPTURING": sym = "sparkles"
            case "LISTENING", "SPEAKING": sym = "waveform.circle.fill"
            case "CONFIRMING": sym = "exclamationmark.triangle.fill"
            default: sym = "waveform.circle"
            }
        }
        if let img = NSImage(systemSymbolName: sym, accessibilityDescription: "Lasta") {
            img.isTemplate = true
            btn.image = img
        } else {
            btn.title = "SD"
        }
        let statusLabel = (state.uppercased() == "READY" && alwaysListeningActive) ? "Always Listening" : state.capitalized
        menuStatusHeader?.title = isMuted ? "Lasta · Muted" : "Lasta · \(statusLabel)"
        menuMuteItem?.title = isMuted ? "Unmute Mic" : "Mute Mic"
    }

    @objc private func menuShowLastReply() { HudManager.shared.showLastReply() }
    @objc private func menuToggleAlwaysListen() {
        PttController.shared.setAlwaysListening(!PttController.shared.alwaysListening, announce: true)
    }
    @objc private func menuToggleCaptions() { gOut.write(["event": "ui_action", "action": "toggle_captions"]) }
    @objc private func menuClearDrawings() { DrawManager.shared.clearAnnotations(animated: true) }
    @objc private func menuToggleMute() { gOut.write(["event": "ui_action", "action": "toggle_mute"]) }
    @objc private func menuAbortAction() {
        gSynthetic.emergencyReleaseHeld()
        HudManager.shared.hide()
        DrawManager.shared.clearAnnotations(animated: false)
        gOut.write(["event": "abort", "reason": "menu_stop"])
    }
    @objc private func menuClearSession() {
        HudManager.shared.hide()
        DrawManager.shared.clearAnnotations(animated: false)
        gOut.write(["event": "ui_action", "action": "clear_session"])
    }
    @objc private func menuQuit() {
        AudioBusHub.shared.setLiveCaptionStreaming(false)
        CaptionManager.shared.uninstallHotKey()
        CaptionManager.shared.hide()
        PttController.shared.stop()
        HudManager.shared.hide()
        DrawManager.shared.clearAnnotations(animated: false)
        gOut.write(["event": "ui_action", "action": "quit"])
        NSApp.terminate(nil)
    }

    private func setupInputTap() {
        let tap = InputTapGuard { [weak self] type, loc, kc, _ in
            Task { @MainActor [weak self] in
                self?.handleTapEvent(type: type, location: loc, keyCode: kc)
            }
        }
        if tap.start() { self.inputTap = tap }
    }

    private func handleTapEvent(type: CGEventType, location: CGPoint, keyCode: CGKeyCode) {
        let now = Date()
        if type == .scrollWheel || type == .leftMouseDown || type == .rightMouseDown {
            DrawManager.shared.handleUserMouseEvent(type: type, location: location)
        }
        if type == .keyDown && keyCode == 53 {
            if now.timeIntervalSince(lastEscTime) < 0.45 {
                lastEscTime = .distantPast
                DispatchQueue.global(qos: .userInteractive).async { gSynthetic.emergencyReleaseHeld() }
                HudManager.shared.hide()
                DrawManager.shared.clearAnnotations(animated: false)
                gOut.write(["event": "abort", "reason": "double_escape"])
                return
            }
            lastEscTime = now
        }
        guard gSynthetic.isOverrideArmed() else {
            lastUserAnchor = nil
            return
        }
        if now.timeIntervalSince(lastOverrideEmit) < 0.35 { return }

        var reason: String? = nil
        switch type {
        case .leftMouseDown, .rightMouseDown: reason = "mouse_click"
        case .scrollWheel: reason = "scroll"
        case .keyDown: reason = "key_press"
        case .mouseMoved:
            // Reset anchor whenever the agent just moved the cursor synthetically (prevents 1px micro-nudge aborts!)
            if let synth = gSynthetic.consumeSyntheticCursor() {
                lastUserAnchor = synth
            }
            if let anchor = lastUserAnchor {
                let dx = location.x - anchor.x
                let dy = location.y - anchor.y
                if hypot(dx, dy) >= 48.0 { reason = "mouse_move" }
            } else {
                lastUserAnchor = location
            }
        default: break
        }
        if let r = reason {
            lastOverrideEmit = now
            lastUserAnchor = nil
            DispatchQueue.global(qos: .userInteractive).async { gSynthetic.emergencyReleaseHeld() }
            gOut.write(["event": "override", "reason": r])
        }
    }

    private func startStdinLoop() {
        let ser = self.serializer
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            while let line = readLine(strippingNewline: true) {
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.isEmpty { continue }
                guard let data = trimmed.data(using: .utf8),
                      let msg = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                      let cmd = msg["cmd"] as? String else { continue }
                let reqID = msg["id"]

                func reply(_ payload: [String: Any]) {
                    // Fire-and-forget notify() omits "id" -> suppress stdout flood during 30Hz HUD streaming!
                    guard let rid = reqID else { return }
                    var out = payload
                    out["id"] = rid
                    gOut.write(out)
                }

                switch cmd {
                case "ping":
                    reply(["ok": true, "pong": true])

                case "front_app":
                    let f = frontmostAppInfo()
                    reply(["ok": true, "app": f.name, "bundle_id": f.bundleID, "pid": Int(f.pid), "window_title": f.windowTitle])

                case "capture":
                    let sock = msg["vision_sock"] as? String
                    let maxEdge = (msg["max_edge"] as? Int) ?? 768
                    let reqDid = (msg["display_id"] as? Int).map { CGDirectDisplayID($0) }
                    var zRect: CGRect? = nil
                    if let zb = msg["zoom_rect"] as? [Double], zb.count == 4 {
                        zRect = CGRect(x: zb[0], y: zb[1], width: zb[2], height: zb[3])
                    }
                    let includeAx = (msg["include_ax"] as? Bool) ?? true
                    Task.detached(priority: .userInitiated) {
                        let resBox = await captureWithOptionalAx(
                            serializer: ser,
                            visionSock: sock,
                            maxEdge: maxEdge,
                            zoomRect: zRect,
                            displayID: reqDid,
                            includeAx: includeAx
                        )
                        reply(resBox.value)
                    }

                case "ax":
                    let g = activeDisplayGeometry()
                    let bounds: CGRect
                    if let b = msg["bounds"] as? [Double], b.count == 4 {
                        bounds = CGRect(x: b[0], y: b[1], width: b[2], height: b[3])
                    } else {
                        bounds = g.bounds
                    }
                    let maxEls = (msg["max_elements"] as? Int) ?? 18
                    DispatchQueue.global(qos: .userInitiated).async {
                        reply(collectAxSnapshotBounded(bounds: bounds, maxElements: maxEls, hardTimeoutMs: 120))
                    }

                case "inspect_point":
                    let gx = (msg["gx"] as? Double) ?? 0
                    let gy = (msg["gy"] as? Double) ?? 0
                    DispatchQueue.global(qos: .userInitiated).async {
                        reply(inspectPointAt(gx: gx, gy: gy))
                    }

                case "front_dialog":
                    DispatchQueue.global(qos: .userInitiated).async {
                        reply(frontDialogContext())
                    }

                case "act":
                    let actObj = (msg["action"] as? [String: Any]) ?? msg
                    Task.detached(priority: .userInitiated) {
                        let res = await ser.runAction(actObj)
                        reply(res)
                    }

                case "arm_override":
                    let armed = (msg["armed"] as? Bool) ?? false
                    gSynthetic.setOverrideArmed(armed)
                    if !armed {
                        Task { @MainActor [weak self] in self?.lastUserAnchor = nil }
                    }
                    reply(["ok": true, "armed": armed])

                case "status":
                    let st = (msg["state"] as? String) ?? "READY"
                    let muted = msg["muted"] as? Bool
                    Task { @MainActor [weak self] in
                        if let m = muted { self?.isMuted = m }
                        self?.updateStatus(st)
                    }
                    reply(["ok": true])

                case "hud_state":
                    let st = (msg["state"] as? String) ?? "THINKING"
                    let chip = (msg["chip"] as? String) ?? ""
                    Task { @MainActor in
                        if st.uppercased() == "HIDDEN" || st.uppercased() == "READY" {
                            HudManager.shared.hide()
                        } else if st.uppercased() == "LISTENING" {
                            HudManager.shared.showListening(handsFree: (msg["hands_free"] as? Bool) ?? false)
                        } else {
                            HudManager.shared.showWorking(state: st, chip: chip)
                        }
                    }
                    reply(["ok": true])

                case "hud_stream":
                    let text = (msg["text"] as? String) ?? ""
                    let chip = (msg["chip"] as? String) ?? ""
                    Task { @MainActor in
                        HudManager.shared.updateStreamingCard(text: text, chip: chip)
                    }
                    reply(["ok": true])

                case "hud_done":
                    let text = (msg["text"] as? String) ?? ""
                    let tier = (msg["tier"] as? String) ?? "card"
                    let subtitle = (msg["subtitle"] as? String) ?? "Lasta"
                    Task { @MainActor in
                        HudManager.shared.finishCard(text: text, tier: tier, subtitle: subtitle)
                    }
                    reply(["ok": true])

                case "hud_toast":
                    let text = (msg["text"] as? String) ?? ""
                    let icon = (msg["icon"] as? String) ?? "checkmark.circle.fill"
                    let isErr = (msg["error"] as? Bool) ?? false
                    let dur = (msg["duration"] as? Double) ?? 1.7
                    Task { @MainActor in
                        HudManager.shared.showToast(text, icon: icon, isError: isErr, duration: dur)
                    }
                    reply(["ok": true])

                case "hud_confirm":
                    let ridStr = (msg["request_id"] as? String) ?? UUID().uuidString
                    let headline = (msg["headline"] as? String) ?? "Confirm Action"
                    let reason = (msg["reason"] as? String) ?? ""
                    let exactTarget = (msg["exact_target"] as? String) ?? ""
                    let risk = (msg["risk"] as? String) ?? "medium"
                    var targetRect: CGRect? = nil
                    if let r = msg["target_rect"] as? [Double], r.count == 4 {
                        targetRect = CGRect(x: r[0], y: r[1], width: r[2], height: r[3])
                    }
                    let finalTargetRect = targetRect
                    Task { @MainActor in
                        HudManager.shared.showConfirmation(
                            requestID: ridStr,
                            headline: headline,
                            reason: reason,
                            exactTarget: exactTarget,
                            risk: risk,
                            targetRectCG: finalTargetRect
                        )
                    }
                    reply(["ok": true])

                case "hud_hide":
                    Task { @MainActor in HudManager.shared.hide() }
                    reply(["ok": true])

                case "hud_prompt":
                    Task { @MainActor in HudManager.shared.showQuickType() }
                    reply(["ok": true])

                case "hud_last":
                    Task { @MainActor in HudManager.shared.showLastReply() }
                    reply(["ok": true])

                case "annotate":
                    let rawItems = (msg["items"] as? [[String: Any]]) ?? []
                    let dur = (msg["duration_s"] as? Double) ?? 12.0
                    let itemsBox = UnsafeSendableBox(value: rawItems)
                    Task { @MainActor in
                        let count = DrawManager.shared.applyAnnotations(rawItems: itemsBox.value, durationSeconds: dur)
                        reply(["ok": true, "drawn": count])
                    }

                case "annotate_clear":
                    let anim = (msg["animated"] as? Bool) ?? true
                    Task { @MainActor in
                        DrawManager.shared.clearAnnotations(animated: anim)
                        reply(["ok": true])
                    }

                case "ptt_config":
                    let enabled = (msg["enabled"] as? Bool) ?? false
                    let speechURL = msg["speech_url"] as? String
                    let autoTap = (msg["auto_system_tap"] as? Bool) ?? true
                    Task { @MainActor in
                        let res = PttController.shared.configure(enabled: enabled, speechURL: speechURL, autoSystemTap: autoTap)
                        reply(res)
                    }

                case "ptt_probe":
                    let recS = (msg["record_s"] as? Double) ?? 0.0
                    let doStt = (msg["transcribe"] as? Bool) ?? false
                    let savePrefix = msg["save_prefix"] as? String
                    Task { @MainActor in
                        let res = await PttController.shared.probe(recordSeconds: recS, transcribe: doStt, savePrefix: savePrefix)
                        reply(res)
                    }

                case "audio_status":
                    DispatchQueue.global(qos: .userInitiated).async {
                        reply(AudioBusHub.shared.statusSnapshot())
                    }

                case "audio_slice":
                    let source = (msg["source"] as? String) ?? "system"
                    let seconds = (msg["seconds"] as? Double) ?? 30.0
                    let freshListenS = (msg["fresh_listen_s"] as? Double) ?? 0.0
                    let padMs = (msg["pad_ms"] as? Int) ?? 200
                    let doTranscribe = (msg["transcribe"] as? Bool) ?? true
                    let model = (msg["model"] as? String) ?? "parakeet"
                    let speechOverride = msg["speech_url"] as? String
                    Task.detached(priority: .userInitiated) {
                        var slice = AudioBusHub.shared.exportRecentWav(source: source, seconds: seconds, padMs: padMs)
                        // Smart cold-buffer listen: if buffer is empty and external audio is actively playing, listen briefly!
                        if slice.wav == nil && source != "mic" {
                            let listenDur = freshListenS > 0 ? min(10.0, freshListenS) : (!slice.apps.isEmpty ? 3.5 : 0.0)
                            if listenDur > 0 {
                                AudioBusHub.shared.configure(autoSystemTap: true)
                                try? await Task.sleep(nanoseconds: UInt64(listenDur * 1_000_000_000))
                                slice = AudioBusHub.shared.exportRecentWav(source: source, seconds: max(seconds, listenDur), padMs: padMs)
                            }
                        }
                        guard let wav = slice.wav else {
                            reply([
                                "ok": true,
                                "silent": true,
                                "duration_s": (slice.durationS * 10.0).rounded() / 10.0,
                                "peak_rms": Double(slice.peakRMS),
                                "apps": slice.apps,
                                "text": ""
                            ])
                            return
                        }
                        if !doTranscribe {
                            reply([
                                "ok": true,
                                "silent": false,
                                "duration_s": (slice.durationS * 10.0).rounded() / 10.0,
                                "peak_rms": Double(slice.peakRMS),
                                "apps": slice.apps,
                                "wav_b64": wav.base64EncodedString()
                            ])
                            return
                        }
                        let endpoint: String
                        if let s = speechOverride, !s.isEmpty {
                            endpoint = s
                        } else {
                            endpoint = await MainActor.run { PttController.shared.speechURL }
                        }
                        do {
                            let res = try await ParakeetHttpClient.shared.transcribeWav(wav, endpoint: endpoint, model: model)
                            reply([
                                "ok": true,
                                "silent": res.text.isEmpty,
                                "duration_s": (slice.durationS * 10.0).rounded() / 10.0,
                                "peak_rms": Double(slice.peakRMS),
                                "apps": slice.apps,
                                "stt_ms": (res.sttMs * 10.0).rounded() / 10.0,
                                "text": res.text
                            ])
                        } catch {
                            reply(["ok": false, "error": error.localizedDescription, "apps": slice.apps])
                        }
                    }

                case "always_listen":
                    let enabled = (msg["enabled"] as? Bool) ?? false
                    let announce = (msg["announce"] as? Bool) ?? true
                    Task { @MainActor in
                        PttController.shared.setAlwaysListening(enabled, announce: announce)
                    }
                    reply(["ok": true, "enabled": enabled])

                case "live_audio_stream":
                    let enabled = (msg["enabled"] as? Bool) ?? false
                    AudioBusHub.shared.setLiveCaptionStreaming(enabled)
                    reply(["ok": true, "enabled": enabled])

                case "caption_config":
                    let visible = (msg["visible"] as? Bool) ?? false
                    let mode = msg["mode"] as? String
                    let targetLang = msg["target_lang"] as? String
                    let paused = msg["paused"] as? Bool
                    let apps = msg["apps"] as? [String]
                    Task { @MainActor [weak self] in
                        self?.captionsActive = visible
                        self?.menuCaptionsItem?.state = visible ? .on : .off
                        CaptionManager.shared.configure(
                            visible: visible,
                            mode: mode,
                            targetLang: targetLang,
                            paused: paused,
                            apps: apps
                        )
                    }
                    reply(["ok": true])

                case "caption_update":
                    let committed = (msg["committed"] as? String) ?? ""
                    let provisional = (msg["provisional"] as? String) ?? ""
                    let source = (msg["source"] as? String) ?? ""
                    let mode = msg["mode"] as? String
                    let targetLang = msg["target_lang"] as? String
                    Task { @MainActor in
                        CaptionManager.shared.updateText(
                            committed: committed,
                            provisional: provisional,
                            source: source,
                            mode: mode,
                            targetLang: targetLang
                        )
                    }
                    reply(["ok": true])

                case "caption_activity":
                    let apps = (msg["apps"] as? [String]) ?? []
                    let paused = msg["paused"] as? Bool
                    Task { @MainActor in
                        CaptionManager.shared.updateActivity(apps: apps, paused: paused)
                    }
                    reply(["ok": true])

                case "paste_text":
                    let text = (msg["text"] as? String) ?? ""
                    DispatchQueue.global(qos: .userInitiated).async {
                        let ok = pasteLongTextSafely(text)
                        reply(["ok": ok])
                    }

                case "reveal_path":
                    let rawPath = (msg["path"] as? String) ?? ""
                    let expanded = (rawPath as NSString).expandingTildeInPath
                    if FileManager.default.fileExists(atPath: expanded) {
                        Task { @MainActor in
                            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: expanded)])
                        }
                        reply(["ok": true, "path": expanded])
                    } else {
                        reply(["ok": false, "error": "Path does not exist"])
                    }

                case "quit":
                    reply(["ok": true])
                    Task { @MainActor in
                        AudioBusHub.shared.setLiveCaptionStreaming(false)
                        CaptionManager.shared.uninstallHotKey()
                        CaptionManager.shared.hide()
                        PttController.shared.stop()
                        HudManager.shared.hide()
                        DrawManager.shared.clearAnnotations(animated: false)
                        NSApp.terminate(nil)
                    }
                    return

                default:
                    reply(["ok": false, "error": "Unknown command '\(cmd)'"])
                }
            }
            Task { @MainActor in
                AudioBusHub.shared.setLiveCaptionStreaming(false)
                CaptionManager.shared.uninstallHotKey()
                CaptionManager.shared.hide()
                PttController.shared.stop()
                HudManager.shared.hide()
                DrawManager.shared.clearAnnotations(animated: false)
                NSApp.terminate(nil)
            }
        }
    }
}

// MARK: - CLI Entrypoint (`permissions` | `daemon`)

@available(macOS 14.0, *)
@main
struct LastaNativeCLI {
    @MainActor
    static func main() {
        let args = CommandLine.arguments
        if args.contains("permissions") || args.contains("--permissions") {
            let screenOK = CGPreflightScreenCaptureAccess()
            let axOK = AXIsProcessTrusted()
            let inputOK = CGPreflightListenEventAccess()
            let micAuth = AVCaptureDevice.authorizationStatus(for: .audio)
            let micOK = (micAuth == .authorized)
            let micStatusStr: String
            switch micAuth {
            case .authorized: micStatusStr = "authorized"
            case .denied: micStatusStr = "denied"
            case .restricted: micStatusStr = "restricted"
            case .notDetermined: micStatusStr = "not_determined"
            @unknown default: micStatusStr = "unknown"
            }
            let outInfo = readOutputRouteInfo()
            let bestMic = selectBestInputDevice()
            let displays = activeDisplayIDs().map { did -> [String: Any] in
                let g = displayGeometry(for: did)
                return ["id": Int(did), "bounds": [Int(g.bounds.origin.x), Int(g.bounds.origin.y), Int(g.bounds.width), Int(g.bounds.height)], "scale": Double(g.scale)]
            }
            gOut.write([
                "ok": screenOK && axOK,
                "screen_recording": screenOK,
                "accessibility": axOK,
                "input_monitoring": inputOK,
                "microphone": micOK,
                "microphone_status": micStatusStr,
                "system_audio_ready": screenOK,
                "selected_mic": bestMic?.name ?? "none",
                "default_output": outInfo?.name ?? "none",
                "clamshell_closed": isClamshellClosed(),
                "displays": displays
            ])
            exit(0)
        }

        if args.contains("-h") || args.contains("--help") {
            printLastaUsage()
            exit(0)
        }

        if args.contains("--doctor") || args.contains("doctor") {
            exit(runLastaDoctor(arguments: args))
        }

        if args.contains("--self-test") {
            exit(runLastaSelfTests())
        }

        if StandaloneConfig.shouldRunStandalone(arguments: args) {
            let cfg = StandaloneConfig.parse(arguments: args)
            let app = NSApplication.shared
            app.setActivationPolicy(.accessory)
            let delegate = StandaloneAppController(config: cfg)
            app.delegate = delegate
            withExtendedLifetime(delegate) {
                app.run()
            }
            return
        }

        let showMenuBar = !args.contains("--no-ui")
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        let delegate = DaemonController(showMenuBar: showMenuBar)
        app.delegate = delegate
        withExtendedLifetime(delegate) {
            app.run()
        }
    }
}
