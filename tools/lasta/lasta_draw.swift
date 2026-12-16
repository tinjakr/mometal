// Local Lasta — Per-Display Click-Through Spatial Drawing Layer (0 Hz Idle CoreAnimation)
//
// Renders crisp, GPU-composited vector overlays (box, ring, arrow, step badge, label pill,
// deterministic click reticle, and confirmation target box) across all active displays.
// Zero SwiftUI timers: each item plays a single 180-220ms CoreAnimation entrance then rests
// at 0.0% idle CPU until TTL or aggressive anti-staleness auto-clear (app switch, Space
// switch, scroll, click-inside-target, or Esc).

import AppKit
import CoreGraphics
import Foundation
import QuartzCore

// MARK: - Coordinate Helpers (Global Top-Left CG <-> AppKit Bottom-Left)

func primaryDisplayHeight() -> CGFloat {
    let h = CGDisplayBounds(CGMainDisplayID()).height
    return h > 0 ? h : 1080.0
}

func cgRectToAppKit(_ r: CGRect) -> CGRect {
    let ph = primaryDisplayHeight()
    return CGRect(x: r.origin.x, y: ph - r.origin.y - r.height, width: r.width, height: r.height)
}

func appKitRectToCG(_ r: CGRect) -> CGRect {
    let ph = primaryDisplayHeight()
    return CGRect(x: r.origin.x, y: ph - r.origin.y - r.height, width: r.width, height: r.height)
}

// MARK: - Drawing Palette & Spec

enum DrawPalette {
    static func color(named name: String?) -> NSColor {
        switch (name ?? "cyan").lowercased().trimmingCharacters(in: .whitespacesAndNewlines) {
        case "amber", "yellow", "orange", "warn":
            return NSColor(srgbRed: 0.96, green: 0.62, blue: 0.04, alpha: 1.0) // #F59E0B
        case "red", "danger", "crimson":
            return NSColor(srgbRed: 0.94, green: 0.27, blue: 0.27, alpha: 1.0) // #EF4444
        case "green", "emerald", "ok":
            return NSColor(srgbRed: 0.13, green: 0.77, blue: 0.37, alpha: 1.0) // #22C55E
        case "purple", "violet":
            return NSColor(srgbRed: 0.66, green: 0.33, blue: 0.97, alpha: 1.0) // #A855F7
        case "white":
            return NSColor(srgbRed: 0.96, green: 0.97, blue: 0.99, alpha: 1.0)
        default: // cyan / blue
            return NSColor(srgbRed: 0.22, green: 0.74, blue: 0.97, alpha: 1.0) // #38BDF8
        }
    }
}

struct ResolvedDrawItem {
    let kind: String // box | ring | arrow | step | label
    let rect: CGRect? // global CG points (for box, ring, or target anchor)
    let point: CGPoint? // global CG points (for step, label, or ring center)
    let fromPt: CGPoint? // global CG points (for arrow)
    let toPt: CGPoint? // global CG points (for arrow)
    let label: String
    let stepNum: Int
    let colorName: String
    let straight: Bool
}

// MARK: - Flipped Vector Canvas View & Non-Activating Click-Through Panel

private final class FlippedDrawView: NSView {
    override var isFlipped: Bool { true }
    let annotationsLayer = CALayer()
    let confirmLayer = CALayer()
    let fxLayer = CALayer()

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        let root = CALayer()
        root.backgroundColor = NSColor.clear.cgColor
        root.isGeometryFlipped = true
        self.layer = root
        for sub in [annotationsLayer, confirmLayer, fxLayer] {
            sub.frame = bounds
            sub.autoresizingMask = [.layerWidthSizable, .layerHeightSizable]
            root.addSublayer(sub)
        }
    }

    required init?(coder: NSCoder) { fatalError("unused") }
}

private final class DrawPanel: NSPanel {
    let displayID: CGDirectDisplayID
    let displayBoundsCG: CGRect
    let visibleBoundsCG: CGRect
    let canvas: FlippedDrawView

    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }

    init(displayID: CGDirectDisplayID, boundsCG: CGRect, visibleCG: CGRect) {
        self.displayID = displayID
        self.displayBoundsCG = boundsCG
        self.visibleBoundsCG = visibleCG
        let akFrame = cgRectToAppKit(boundsCG)
        self.canvas = FlippedDrawView(frame: CGRect(origin: .zero, size: boundsCG.size))
        super.init(
            contentRect: akFrame,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        isFloatingPanel = true
        hidesOnDeactivate = false
        ignoresMouseEvents = true
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        sharingType = .none
        level = NSWindow.Level(rawValue: NSWindow.Level.statusBar.rawValue - 1)
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        contentView = canvas
    }
}

// MARK: - CoreAnimation Drawing Manager (Singleton on MainActor)

@available(macOS 14.0, *)
@MainActor
final class DrawManager: NSObject {
    static let shared = DrawManager()

    private var panels: [CGDirectDisplayID: DrawPanel] = [:]
    private var activeTargetRects: [CGRect] = []
    private var ttlWorkItem: DispatchWorkItem?
    private var observersInstalled = false
    private var hasAnnotationsState = false

    private override init() {
        super.init()
    }

    private func installObserversIfNeeded() {
        guard !observersInstalled else { return }
        observersInstalled = true
        let ws = NSWorkspace.shared.notificationCenter
        ws.addObserver(self, selector: #selector(handleContextSwitch), name: NSWorkspace.didActivateApplicationNotification, object: nil)
        ws.addObserver(self, selector: #selector(handleContextSwitch), name: NSWorkspace.activeSpaceDidChangeNotification, object: nil)
        NotificationCenter.default.addObserver(self, selector: #selector(handleScreenChange), name: NSApplication.didChangeScreenParametersNotification, object: nil)
    }

    @objc private func handleContextSwitch() {
        if hasAnnotationsState {
            clearAnnotations(animated: true)
        }
    }

    @objc private func handleScreenChange() {
        rebuildPanels()
    }

    private func ensurePanels() {
        installObserversIfNeeded()
        if panels.isEmpty {
            rebuildPanels()
        }
    }

    private func rebuildPanels() {
        for p in panels.values {
            gOwnWindows.unregisterWindowID(UInt32(p.windowNumber))
            p.orderOut(nil)
        }
        panels.removeAll()

        let ids = activeDisplayIDs()
        for did in ids {
            let geom = displayGeometry(for: did)
            var visCG = geom.bounds
            if let scr = nsScreen(for: did) {
                visCG = appKitRectToCG(scr.visibleFrame)
            }
            let panel = DrawPanel(displayID: did, boundsCG: geom.bounds, visibleCG: visCG)
            gOwnWindows.registerWindowID(UInt32(panel.windowNumber))
            panels[did] = panel
        }
        DisplayReconfigNotifier.shared.bump()
    }

    private func panel(for pt: CGPoint) -> DrawPanel? {
        ensurePanels()
        for p in panels.values where p.displayBoundsCG.contains(pt) {
            return p
        }
        return panels[CGMainDisplayID()] ?? panels.values.first
    }

    // MARK: - Public API

    func applyAnnotations(rawItems: [[String: Any]], durationSeconds: Double) -> Int {
        ensurePanels()
        ttlWorkItem?.cancel()
        ttlWorkItem = nil

        // Clear previous LLM annotations
        for p in panels.values {
            p.canvas.annotationsLayer.sublayers?.forEach { $0.removeFromSuperlayer() }
        }
        activeTargetRects.removeAll()

        if rawItems.isEmpty {
            hasAnnotationsState = false
            gOwnWindows.setHasAnnotations(false)
            hideUnusedPanels()
            return 0
        }

        let resolved = resolveItems(rawItems)
        if resolved.isEmpty {
            hasAnnotationsState = false
            gOwnWindows.setHasAnnotations(false)
            hideUnusedPanels()
            return 0
        }

        var usedDisplays = Set<CGDirectDisplayID>()
        let scale = NSScreen.main?.backingScaleFactor ?? 2.0

        for item in resolved {
            let anchorPt = item.point
                ?? item.rect.map { CGPoint(x: $0.midX, y: $0.midY) }
                ?? item.toPt
                ?? item.fromPt
                ?? CGPoint(x: 400, y: 400)
            guard let panel = panel(for: anchorPt) else { continue }
            usedDisplays.insert(panel.displayID)

            let origin = panel.displayBoundsCG.origin
            let localVis = panel.visibleBoundsCG.offsetBy(dx: -origin.x, dy: -origin.y)
            let layer = buildLayer(for: item, displayOrigin: origin, visibleLocal: localVis, scale: scale)
            panel.canvas.annotationsLayer.addSublayer(layer)

            if let r = item.rect {
                activeTargetRects.append(r.insetBy(dx: -16, dy: -16))
            } else if let pt = item.point {
                activeTargetRects.append(CGRect(x: pt.x - 28, y: pt.y - 28, width: 56, height: 56))
            } else if let toPt = item.toPt {
                activeTargetRects.append(CGRect(x: toPt.x - 28, y: toPt.y - 28, width: 56, height: 56))
            }
        }

        for (did, panel) in panels {
            if usedDisplays.contains(did) || !(panel.canvas.confirmLayer.sublayers?.isEmpty ?? true) {
                panel.orderFrontRegardless()
            } else {
                panel.orderOut(nil)
            }
        }

        hasAnnotationsState = true
        gOwnWindows.setHasAnnotations(true)

        if durationSeconds > 0 {
            let clamped = max(1.5, min(60.0, durationSeconds))
            let work = DispatchWorkItem { [weak self] in
                self?.clearAnnotations(animated: true)
            }
            ttlWorkItem = work
            DispatchQueue.main.asyncAfter(deadline: .now() + clamped, execute: work)
        }
        return resolved.count
    }

    func clearAnnotations(animated: Bool = true) {
        ttlWorkItem?.cancel()
        ttlWorkItem = nil
        activeTargetRects.removeAll()
        hasAnnotationsState = false
        gOwnWindows.setHasAnnotations(false)

        if !animated {
            for p in panels.values {
                p.canvas.annotationsLayer.sublayers?.forEach { $0.removeFromSuperlayer() }
            }
            hideUnusedPanels()
            return
        }

        for p in panels.values {
            let subs = p.canvas.annotationsLayer.sublayers ?? []
            guard !subs.isEmpty else { continue }
            CATransaction.begin()
            CATransaction.setCompletionBlock { [weak self] in
                for s in subs { s.removeFromSuperlayer() }
                self?.hideUnusedPanels()
            }
            for s in subs {
                let anim = CABasicAnimation(keyPath: "opacity")
                anim.fromValue = s.presentation()?.opacity ?? s.opacity
                anim.toValue = 0.0
                anim.duration = 0.16
                anim.fillMode = .forwards
                anim.isRemovedOnCompletion = false
                s.add(anim, forKey: "fadeOut")
            }
            CATransaction.commit()
        }
    }

    /// Deterministic click feedback pulse (0 LLM tokens, 360ms self-cleaning).
    func showClickReticle(at pt: CGPoint) {
        guard let panel = panel(for: pt) else { return }
        let localPt = CGPoint(x: pt.x - panel.displayBoundsCG.origin.x, y: pt.y - panel.displayBoundsCG.origin.y)
        panel.orderFrontRegardless()

        let ring = CAShapeLayer()
        let baseR: CGFloat = 14.0
        ring.bounds = CGRect(x: -baseR, y: -baseR, width: baseR * 2, height: baseR * 2)
        ring.position = localPt
        ring.path = CGPath(ellipseIn: ring.bounds, transform: nil)
        ring.fillColor = DrawPalette.color(named: "cyan").withAlphaComponent(0.16).cgColor
        ring.strokeColor = DrawPalette.color(named: "cyan").cgColor
        ring.lineWidth = 2.5
        ring.shadowColor = NSColor.black.cgColor
        ring.shadowOpacity = 0.35
        ring.shadowRadius = 3
        ring.shadowOffset = .zero

        let dot = CAShapeLayer()
        dot.path = CGPath(ellipseIn: CGRect(x: -3, y: -3, width: 6, height: 6), transform: nil)
        dot.fillColor = NSColor.white.cgColor
        ring.addSublayer(dot)

        panel.canvas.fxLayer.addSublayer(ring)

        let scaleAnim = CABasicAnimation(keyPath: "transform.scale")
        scaleAnim.fromValue = 0.45
        scaleAnim.toValue = 1.95
        scaleAnim.duration = 0.34
        scaleAnim.timingFunction = CAMediaTimingFunction(name: .easeOut)

        let fadeAnim = CABasicAnimation(keyPath: "opacity")
        fadeAnim.fromValue = 0.95
        fadeAnim.toValue = 0.0
        fadeAnim.duration = 0.36
        fadeAnim.timingFunction = CAMediaTimingFunction(name: .easeOut)

        let group = CAAnimationGroup()
        group.animations = [scaleAnim, fadeAnim]
        group.duration = 0.36
        group.fillMode = .forwards
        group.isRemovedOnCompletion = false

        CATransaction.begin()
        CATransaction.setCompletionBlock { [weak self] in
            ring.removeFromSuperlayer()
            self?.hideUnusedPanels()
        }
        ring.add(group, forKey: "reticle")
        CATransaction.commit()
    }

    /// Deterministic confirmation highlight box around the target about to be clicked.
    func showConfirmTarget(rectCG: CGRect?, highRisk: Bool) {
        ensurePanels()
        for p in panels.values {
            p.canvas.confirmLayer.sublayers?.forEach { $0.removeFromSuperlayer() }
        }
        guard let rect = rectCG, rect.width >= 4, rect.height >= 4 else {
            hideUnusedPanels()
            return
        }
        let center = CGPoint(x: rect.midX, y: rect.midY)
        guard let panel = panel(for: center) else { return }
        let localRect = rect.offsetBy(dx: -panel.displayBoundsCG.origin.x, dy: -panel.displayBoundsCG.origin.y).insetBy(dx: -4, dy: -4)
        let accent = DrawPalette.color(named: highRisk ? "red" : "amber")
        let cr = min(8.0, min(localRect.width, localRect.height) / 3.0)
        let path = CGPath(roundedRect: localRect, cornerWidth: cr, cornerHeight: cr, transform: nil)

        let container = CALayer()
        let halo = CAShapeLayer()
        halo.path = path
        halo.fillColor = accent.withAlphaComponent(0.14).cgColor
        halo.strokeColor = NSColor.black.withAlphaComponent(0.35).cgColor
        halo.lineWidth = 6.0
        container.addSublayer(halo)

        let stroke = CAShapeLayer()
        stroke.path = path
        stroke.fillColor = nil
        stroke.strokeColor = accent.cgColor
        stroke.lineWidth = 3.0
        stroke.shadowColor = accent.cgColor
        stroke.shadowOpacity = 0.65
        stroke.shadowRadius = 6.0
        stroke.shadowOffset = .zero
        container.addSublayer(stroke)

        panel.canvas.confirmLayer.addSublayer(container)
        panel.orderFrontRegardless()
    }

    /// Aggressive anti-staleness clearing on user scroll or click inside target.
    func handleUserMouseEvent(type: CGEventType, location: CGPoint) {
        guard hasAnnotationsState else { return }
        if type == .scrollWheel {
            clearAnnotations(animated: true)
            return
        }
        if type == .leftMouseDown || type == .rightMouseDown {
            for r in activeTargetRects where r.contains(location) {
                showClickReticle(at: location)
                clearAnnotations(animated: true)
                return
            }
        }
    }

    private func hideUnusedPanels() {
        for p in panels.values {
            let emptyAnn = p.canvas.annotationsLayer.sublayers?.isEmpty ?? true
            let emptyConf = p.canvas.confirmLayer.sublayers?.isEmpty ?? true
            let emptyFx = p.canvas.fxLayer.sublayers?.isEmpty ?? true
            if emptyAnn && emptyConf && emptyFx {
                p.orderOut(nil)
            }
        }
    }

    // MARK: - Item Resolution

    private func resolveItems(_ rawItems: [[String: Any]]) -> [ResolvedDrawItem] {
        var out: [ResolvedDrawItem] = []
        var autoStep = 1
        for raw in rawItems {
            let kind = (raw["kind"] as? String ?? raw["type"] as? String ?? "box").lowercased()
            let label = String((raw["label"] as? String ?? raw["text"] as? String ?? "").prefix(64))
            let colorName = (raw["color"] as? String) ?? "cyan"
            let straight = (raw["straight"] as? Bool) ?? false
            let stepNum = (raw["step"] as? Int) ?? autoStep

            var rect: CGRect? = nil
            var pt: CGPoint? = nil
            var fromPt: CGPoint? = nil
            var toPt: CGPoint? = nil

            // Priority 1: AX element ID (0.0px native precision directly from gAxCache!)
            if let axID = raw["id"] as? Int, let cached = gAxCache.lookup(axID) {
                rect = cached.rect
                pt = CGPoint(x: cached.rect.midX, y: cached.rect.midY)
            }
            // Priority 2: Explicit global rect [gx, gy, gw, gh]
            if rect == nil, let gr = raw["rect_global"] as? [Double], gr.count == 4 {
                rect = CGRect(x: gr[0], y: gr[1], width: max(12.0, gr[2]), height: max(12.0, gr[3]))
                pt = CGPoint(x: rect!.midX, y: rect!.midY)
            }
            // Priority 3: Explicit global point (gx, gy)
            if pt == nil, let gx = raw["gx"] as? Double, let gy = raw["gy"] as? Double {
                pt = CGPoint(x: gx, y: gy)
                if kind == "box" || kind == "ring" || kind == "circle" {
                    let r = (raw["radius"] as? Double) ?? 26.0
                    rect = CGRect(x: gx - r, y: gy - r, width: r * 2, height: r * 2)
                }
            }
            // Arrow endpoints
            if let f = raw["from_global"] as? [Double], f.count == 2 {
                fromPt = CGPoint(x: f[0], y: f[1])
            }
            if let t = raw["to_global"] as? [Double], t.count == 2 {
                toPt = CGPoint(x: t[0], y: t[1])
            }
            if kind == "arrow", toPt == nil, let p = pt {
                toPt = p
            }
            if kind == "arrow", fromPt == nil, let t = toPt {
                // Default graceful tail offset (upper-left or lower-right if near top edge)
                let dy: CGFloat = t.y < 140 ? 70 : -70
                let dx: CGFloat = t.x < 140 ? 85 : -85
                fromPt = CGPoint(x: t.x + dx, y: t.y + dy)
            }

            if kind == "step" { autoStep = stepNum + 1 }

            guard rect != nil || pt != nil || (fromPt != nil && toPt != nil) else { continue }
            out.append(ResolvedDrawItem(
                kind: kind == "circle" ? "ring" : kind,
                rect: rect,
                point: pt,
                fromPt: fromPt,
                toPt: toPt,
                label: label,
                stepNum: stepNum,
                colorName: colorName,
                straight: straight
            ))
        }
        return out
    }

    // MARK: - Crisp CoreAnimation Vector Builders (0 Hz Idle)

    private func buildLayer(for item: ResolvedDrawItem, displayOrigin: CGPoint, visibleLocal: CGRect, scale: CGFloat) -> CALayer {
        let root = CALayer()
        let color = DrawPalette.color(named: item.colorName)
        let localRect = item.rect?.offsetBy(dx: -displayOrigin.x, dy: -displayOrigin.y)
        let localPt = item.point.map { CGPoint(x: $0.x - displayOrigin.x, y: $0.y - displayOrigin.y) }

        switch item.kind {
        case "box":
            if let r = localRect {
                let padded = r.insetBy(dx: -3, dy: -3)
                let cr = min(8.0, min(padded.width, padded.height) / 3.0)
                let path = CGPath(roundedRect: padded, cornerWidth: cr, cornerHeight: cr, transform: nil)
                addTripleStroke(path: path, fill: color.withAlphaComponent(0.09), color: color, width: 3.0, to: root, animateDraw: true)
                if !item.label.isEmpty {
                    let pill = makeLabelPill(item.label, color: color, scale: scale)
                    placeLabel(pill, nearRect: padded, in: visibleLocal)
                    root.addSublayer(pill)
                }
            }

        case "ring":
            let r: CGRect
            if let lr = localRect {
                r = lr.insetBy(dx: -6, dy: -6)
            } else if let lp = localPt {
                r = CGRect(x: lp.x - 26, y: lp.y - 26, width: 52, height: 52)
            } else {
                return root
            }
            let path = CGPath(ellipseIn: r, transform: nil)
            addTripleStroke(path: path, fill: color.withAlphaComponent(0.08), color: color, width: 3.0, to: root, animateDraw: true)
            if !item.label.isEmpty {
                let pill = makeLabelPill(item.label, color: color, scale: scale)
                placeLabel(pill, nearRect: r, in: visibleLocal)
                root.addSublayer(pill)
            }

        case "arrow":
            if let fa = item.fromPt, let tb = item.toPt {
                let a = CGPoint(x: fa.x - displayOrigin.x, y: fa.y - displayOrigin.y)
                let b = CGPoint(x: tb.x - displayOrigin.x, y: tb.y - displayOrigin.y)
                let dist = hypot(b.x - a.x, b.y - a.y)
                guard dist > 6 else { break }

                let ctrl = arrowControlPoint(from: a, to: b, straight: item.straight)
                let shaft = CGMutablePath()
                shaft.move(to: a)
                if let c = ctrl {
                    shaft.addQuadCurve(to: b, control: c)
                } else {
                    shaft.addLine(to: b)
                }
                addTripleStroke(path: shaft, fill: nil, color: color, width: 3.5, to: root, animateDraw: true)

                // Arrowhead aligned to final curve tangent
                let tanFrom = ctrl ?? a
                let angle = atan2(b.y - tanFrom.y, b.x - tanFrom.x)
                let headLen: CGFloat = 15.5
                let spread: CGFloat = 0.48
                let leftPt = CGPoint(x: b.x - headLen * cos(angle - spread), y: b.y - headLen * sin(angle - spread))
                let rightPt = CGPoint(x: b.x - headLen * cos(angle + spread), y: b.y - headLen * sin(angle + spread))
                let headPath = CGMutablePath()
                headPath.move(to: b)
                headPath.addLine(to: leftPt)
                headPath.addLine(to: rightPt)
                headPath.closeSubpath()

                let headLayer = CAShapeLayer()
                headLayer.path = headPath
                headLayer.fillColor = color.cgColor
                headLayer.strokeColor = NSColor.black.withAlphaComponent(0.32).cgColor
                headLayer.lineWidth = 1.8
                headLayer.lineJoin = .round
                let fade = CABasicAnimation(keyPath: "opacity")
                fade.fromValue = 0.0; fade.toValue = 1.0; fade.duration = 0.20
                headLayer.add(fade, forKey: "headIn")
                root.addSublayer(headLayer)

                if !item.label.isEmpty {
                    let pill = makeLabelPill(item.label, color: color, scale: scale)
                    let tailBox = CGRect(x: a.x - 4, y: a.y - 4, width: 8, height: 8)
                    placeLabel(pill, nearRect: tailBox, in: visibleLocal)
                    root.addSublayer(pill)
                }
            }

        case "step":
            if let p = localPt {
                let d: CGFloat = 26.0
                let badge = CALayer()
                badge.bounds = CGRect(x: 0, y: 0, width: d, height: d)
                badge.position = p

                let circle = CAShapeLayer()
                circle.path = CGPath(ellipseIn: badge.bounds, transform: nil)
                circle.fillColor = color.cgColor
                circle.strokeColor = NSColor.white.cgColor
                circle.lineWidth = 2.0
                circle.shadowColor = NSColor.black.cgColor
                circle.shadowOpacity = 0.35
                circle.shadowRadius = 4.0
                circle.shadowOffset = CGSize(width: 0, height: 2)
                badge.addSublayer(circle)

                let numLayer = CATextLayer()
                numLayer.contentsScale = scale
                numLayer.string = "\(item.stepNum)"
                numLayer.font = NSFont.systemFont(ofSize: 13, weight: .bold)
                numLayer.fontSize = 13
                numLayer.foregroundColor = NSColor.white.cgColor
                numLayer.alignmentMode = .center
                numLayer.frame = CGRect(x: 0, y: 5, width: d, height: 17)
                badge.addSublayer(numLayer)

                let pop = CAKeyframeAnimation(keyPath: "transform.scale")
                pop.values = [0.55, 1.08, 1.0]
                pop.keyTimes = [0.0, 0.7, 1.0]
                pop.duration = 0.22
                pop.timingFunction = CAMediaTimingFunction(name: .easeOut)
                badge.add(pop, forKey: "pop")
                root.addSublayer(badge)

                if !item.label.isEmpty {
                    let pill = makeLabelPill(item.label, color: color, scale: scale)
                    let badgeRect = CGRect(x: p.x - d / 2, y: p.y - d / 2, width: d, height: d)
                    placeLabel(pill, nearRect: badgeRect, in: visibleLocal)
                    root.addSublayer(pill)
                }
            }

        default: // label
            if let p = localPt, !item.label.isEmpty {
                let pill = makeLabelPill(item.label, color: color, scale: scale)
                let targetRect = localRect ?? CGRect(x: p.x - 4, y: p.y - 4, width: 8, height: 8)
                placeLabel(pill, nearRect: targetRect, in: visibleLocal)
                // Add thin dashed connector if label is offset from target center
                let pFrame = pill.frame
                let pCenter = CGPoint(x: pFrame.midX, y: pFrame.midY)
                if hypot(pCenter.x - p.x, pCenter.y - p.y) > 22 {
                    let conn = CAShapeLayer()
                    let cp = CGMutablePath()
                    cp.move(to: pCenter)
                    cp.addLine(to: p)
                    conn.path = cp
                    conn.strokeColor = color.withAlphaComponent(0.85).cgColor
                    conn.lineWidth = 1.6
                    conn.lineDashPattern = [4, 4]
                    conn.lineCap = .round
                    root.addSublayer(conn)

                    let dot = CAShapeLayer()
                    dot.path = CGPath(ellipseIn: CGRect(x: p.x - 3.5, y: p.y - 3.5, width: 7, height: 7), transform: nil)
                    dot.fillColor = color.cgColor
                    dot.strokeColor = NSColor.white.cgColor
                    dot.lineWidth = 1.2
                    root.addSublayer(dot)
                }
                root.addSublayer(pill)
            }
        }

        return root
    }

    private func addTripleStroke(path: CGPath, fill: NSColor?, color: NSColor, width: CGFloat, to parent: CALayer, animateDraw: Bool) {
        if let fill {
            let fillL = CAShapeLayer()
            fillL.path = path
            fillL.fillColor = fill.cgColor
            fillL.strokeColor = nil
            let fAnim = CABasicAnimation(keyPath: "opacity")
            fAnim.fromValue = 0.0; fAnim.toValue = 1.0; fAnim.duration = 0.22
            fillL.add(fAnim, forKey: "fillIn")
            parent.addSublayer(fillL)
        }

        // Layer 1: dark contrast halo (makes ink readable on white backgrounds)
        let halo = CAShapeLayer()
        halo.path = path
        halo.fillColor = nil
        halo.strokeColor = NSColor.black.withAlphaComponent(0.32).cgColor
        halo.lineWidth = width + 2.6
        halo.lineCap = .round
        halo.lineJoin = .round

        // Layer 2: vibrant stroke with subtle colored outer glow
        let ink = CAShapeLayer()
        ink.path = path
        ink.fillColor = nil
        ink.strokeColor = color.cgColor
        ink.lineWidth = width
        ink.lineCap = .round
        ink.lineJoin = .round
        ink.shadowColor = color.cgColor
        ink.shadowOpacity = 0.55
        ink.shadowRadius = 5.0
        ink.shadowOffset = .zero

        if animateDraw {
            let draw = CABasicAnimation(keyPath: "strokeEnd")
            draw.fromValue = 0.0
            draw.toValue = 1.0
            draw.duration = 0.22
            draw.timingFunction = CAMediaTimingFunction(name: .easeOut)
            halo.add(draw, forKey: "draw")
            ink.add(draw, forKey: "draw")
        }

        parent.addSublayer(halo)
        parent.addSublayer(ink)
    }

    private func arrowControlPoint(from a: CGPoint, to b: CGPoint, straight: Bool) -> CGPoint? {
        guard !straight else { return nil }
        let dx = b.x - a.x, dy = b.y - a.y
        let dist = hypot(dx, dy)
        guard dist > 36 else { return nil }
        let bend = min(28.0, dist * 0.14)
        let mx = (a.x + b.x) * 0.5
        let my = (a.y + b.y) * 0.5
        // Gentle natural arc perpendicular to the shaft
        return CGPoint(x: mx - (dy / dist) * bend, y: my + (dx / dist) * bend)
    }

    private func makeLabelPill(_ text: String, color: NSColor, scale: CGFloat) -> CALayer {
        let font = NSFont.systemFont(ofSize: 12.5, weight: .semibold)
        let attrs: [NSAttributedString.Key: Any] = [.font: font]
        let sz = (text as NSString).boundingRect(
            with: CGSize(width: 260, height: 80),
            options: [.usesLineFragmentOrigin, .usesFontLeading],
            attributes: attrs
        ).size
        let h = max(24.0, ceil(sz.height) + 8.0)
        let w = ceil(sz.width) + 28.0

        let pill = CALayer()
        pill.frame = CGRect(x: 0, y: 0, width: w, height: h)
        pill.backgroundColor = color.blended(withFraction: 0.18, of: .black)?.cgColor ?? color.cgColor
        pill.cornerRadius = h / 2.0
        pill.borderWidth = 1.0
        pill.borderColor = NSColor.white.withAlphaComponent(0.85).cgColor
        pill.shadowColor = NSColor.black.cgColor
        pill.shadowOpacity = 0.32
        pill.shadowRadius = 4.0
        pill.shadowOffset = CGSize(width: 0, height: 2)

        // Small crisp white Lasta indicator dot so drawn pills are never mistaken for native OS UI
        let mark = CAShapeLayer()
        mark.path = CGPath(ellipseIn: CGRect(x: 8, y: (h - 7) / 2.0, width: 7, height: 7), transform: nil)
        mark.fillColor = NSColor.white.withAlphaComponent(0.95).cgColor
        pill.addSublayer(mark)

        let tl = CATextLayer()
        tl.contentsScale = scale
        tl.string = text
        tl.font = font
        tl.fontSize = 12.5
        tl.foregroundColor = NSColor.white.cgColor
        tl.isWrapped = true
        tl.frame = CGRect(x: 19, y: (h - ceil(sz.height)) / 2.0, width: ceil(sz.width) + 2, height: ceil(sz.height) + 2)
        pill.addSublayer(tl)

        let fade = CABasicAnimation(keyPath: "opacity")
        fade.fromValue = 0.0; fade.toValue = 1.0; fade.duration = 0.18
        pill.add(fade, forKey: "pillIn")
        return pill
    }

    private func placeLabel(_ pill: CALayer, nearRect target: CGRect, in visibleLocal: CGRect) {
        let w = pill.bounds.width
        let h = pill.bounds.height
        let pad: CGFloat = 10.0
        let minX = visibleLocal.minX + pad
        let maxX = visibleLocal.maxX - pad - w
        let minY = visibleLocal.minY + pad
        let maxY = visibleLocal.maxY - pad - h

        // Prefer beside right -> beside left -> below -> above (covers least vertical list/form content)
        var origin: CGPoint
        if target.maxX + 10 + w <= visibleLocal.maxX - pad {
            origin = CGPoint(x: target.maxX + 10, y: target.midY - h / 2.0)
        } else if target.minX - 10 - w >= visibleLocal.minX + pad {
            origin = CGPoint(x: target.minX - 10 - w, y: target.midY - h / 2.0)
        } else if target.maxY + 8 + h <= visibleLocal.maxY - pad {
            origin = CGPoint(x: target.midX - w / 2.0, y: target.maxY + 8)
        } else {
            origin = CGPoint(x: target.midX - w / 2.0, y: target.minY - 8 - h)
        }

        origin.x = max(minX, min(max(minX, maxX), origin.x))
        origin.y = max(minY, min(max(minY, maxY), origin.y))
        pill.frame = CGRect(origin: origin, size: CGSize(width: w, height: h))
    }
}
