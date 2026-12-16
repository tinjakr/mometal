// Local Lasta — Bottom-Center Smoked Dark-Glass Live Captions Panel
//
// Zero-bloat, pure-AppKit streaming subtitle/translation overlay:
//   - Always smoked dark glass (`.darkAqua` + translucent dark tint) so captions stay crisp over any video/page
//   - Fixed height (68pt single / 94pt bilingual) + transparent 36pt top hover-toolbar headroom -> 0px layout shift
//   - Identical-metric SF Pro Medium 15.5pt for committed (96%) & provisional (62%) -> 0px word jump
//   - 15Hz coalesced rendering, organic silence lifecycle (3.5s dim -> 15s Whisper Pill), instant wake
//   - Registers with OwnWindowsRegistry (ScreenCaptureKit delta=0 exclusion + click-dodge), NEVER steals Esc!
//   - Global Carbon hotkey ⌃⌥C toggles Live Captions anywhere on macOS.

import AppKit
import Carbon
import CoreGraphics
import Foundation
import QuartzCore

private let kCaptionToggleHotkeyID: UInt32 = 4

// MARK: - Non-Activating Bottom-Center Caption NSPanel

private final class CaptionPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }

    init() {
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: 640, height: 104),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        isFloatingPanel = true
        hidesOnDeactivate = false
        becomesKeyOnlyIfNeeded = false
        level = .statusBar
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        sharingType = .none
        backgroundColor = .clear
        isOpaque = false
        hasShadow = true
        isMovableByWindowBackground = true
        animationBehavior = .none
        appearance = NSAppearance(named: .darkAqua)
    }
}

// MARK: - Caption Manager

@MainActor
final class CaptionManager: NSObject, NSWindowDelegate {
    static let shared = CaptionManager()

    private let headroomH: CGFloat = 36.0
    private let singleCardH: CGFloat = 68.0
    private let bilingualCardH: CGFloat = 94.0
    private let pillH: CGFloat = 32.0
    private let pillW: CGFloat = 290.0

    private var panel: CaptionPanel?
    private var rootView: HoverContainerView?
    private var toolbarContainer: NSView?
    private var toolbarGlass: NSVisualEffectView?
    private var cardGlass: NSVisualEffectView?
    private var cardTintLayer: CALayer?

    // Toolbar buttons (FirstClickButton: 1-click without activating panel!)
    private var pauseBtn: FirstClickButton?
    private var modeBtn: FirstClickButton?
    private var askBtn: FirstClickButton?
    private var copyBtn: FirstClickButton?
    private var closeBtn: FirstClickButton?

    // Caption text views
    private var sourceLabel: NSTextField?
    private var mainLabel: NSTextField?
    private var pillDot: NSView?
    private var pillLabel: NSTextField?

    // State
    private var isVisible = false
    private var isPaused = false
    private var isWhisperPill = false
    private var isHovered = false
    private var mode: String = "transcribe" // transcribe | translate | bilingual
    private var targetLang: String = "en"
    private var activeApps: [String] = []
    private var userDraggedOrigin: NSPoint? = nil
    private var pinnedScreen: NSScreen? = nil

    // 15Hz coalesced text buffer
    private var committedText: String = ""
    private var provisionalText: String = ""
    private var sourceText: String = ""
    private var dirtyRender = false
    private var flushTimer: Timer?
    private var dimTimer: Timer?
    private var pillTimer: Timer?
    private var lastTextChangeTime: Date = .distantPast
    private var hotkeyInstalled = false

    private override init() {
        super.init()
    }

    // MARK: - Global ⌃⌥C Hotkey

    func installHotKey() {
        guard !hotkeyInstalled else { return }
        hotkeyInstalled = true
        _ = CarbonHotKeyHub.shared.register(
            id: kCaptionToggleHotkeyID,
            keyCode: UInt32(kVK_ANSI_C),
            modifiers: UInt32(controlKey | optionKey)
        ) {
            gOut.write(["event": "ui_action", "action": "toggle_captions"])
        }
    }

    func uninstallHotKey() {
        guard hotkeyInstalled else { return }
        hotkeyInstalled = false
        CarbonHotKeyHub.shared.unregister(id: kCaptionToggleHotkeyID)
    }

    // MARK: - Public Control API

    func configure(visible: Bool, mode: String? = nil, targetLang: String? = nil, paused: Bool? = nil, apps: [String]? = nil) {
        if let m = mode, !m.isEmpty { self.mode = m }
        if let tl = targetLang, !tl.isEmpty { self.targetLang = tl }
        if let p = paused { self.isPaused = p }
        if let a = apps { self.activeApps = a }

        if !visible {
            hide()
            return
        }

        let p = ensurePanel()
        isVisible = true
        if committedText.isEmpty && provisionalText.isEmpty {
            isWhisperPill = true
        }
        updateToolbarLabels()
        layoutForCurrentState(anchorReset: pinnedScreen == nil)
        renderTextNow()
        p.orderFrontRegardless()
        registerInteractiveFrame()
        scheduleSilenceLifecycle()
    }

    func updateText(committed: String, provisional: String, source: String = "", mode: String? = nil, targetLang: String? = nil) {
        if let m = mode, !m.isEmpty { self.mode = m }
        if let tl = targetLang, !tl.isEmpty { self.targetLang = tl }
        guard isVisible else { return }

        let changed = (committed != committedText) || (provisional != provisionalText) || (source != sourceText)
        committedText = committed
        provisionalText = provisional
        sourceText = source

        if changed && (!committed.isEmpty || !provisional.isEmpty) {
            lastTextChangeTime = Date()
            if isWhisperPill {
                isWhisperPill = false
                layoutForCurrentState(anchorReset: false)
            }
            mainLabel?.alphaValue = 1.0
            sourceLabel?.alphaValue = 1.0
            scheduleSilenceLifecycle()
        }

        dirtyRender = true
        if flushTimer == nil {
            renderTextNow()
            flushTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 15.0, repeats: true) { [weak self] _ in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    if self.dirtyRender {
                        self.renderTextNow()
                    } else {
                        self.flushTimer?.invalidate()
                        self.flushTimer = nil
                    }
                }
            }
        }
    }

    func updateActivity(apps: [String], paused: Bool? = nil) {
        self.activeApps = apps
        if let p = paused { self.isPaused = p }
        guard isVisible else { return }
        updateToolbarLabels()
        if isWhisperPill {
            updatePillLabel()
        }
    }

    func hide() {
        cancelTimers()
        isVisible = false
        isWhisperPill = false
        committedText = ""
        provisionalText = ""
        sourceText = ""
        if let p = panel {
            p.orderOut(nil)
            let wid = UInt32(p.windowNumber)
            gOwnWindows.setInteractivePanel(windowID: wid, rect: nil)
        }
        DisplayReconfigNotifier.shared.bump()
    }

    func flashCopiedFeedback() {
        copyBtn?.setVisualStyle("active", title: "Copied", symbol: "checkmark")
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) { [weak self] in
            self?.copyBtn?.setVisualStyle("subtle", title: "Copy", symbol: "doc.on.doc")
        }
    }

    // MARK: - Panel Construction

    private func ensurePanel() -> CaptionPanel {
        if let p = panel { return p }
        let p = CaptionPanel()
        p.delegate = self
        self.panel = p

        let wid = UInt32(p.windowNumber)
        gOwnWindows.registerWindowID(wid)
        DisplayReconfigNotifier.shared.bump()

        let root = HoverContainerView(frame: NSRect(x: 0, y: 0, width: 640, height: headroomH + singleCardH))
        root.wantsLayer = true
        root.onHoverChanged = { [weak self] hovering in
            Task { @MainActor [weak self] in
                self?.handleHoverChanged(hovering)
            }
        }
        p.contentView = root
        self.rootView = root

        // Transparent headroom floating toolbar (fades in on hover with ZERO text layout shift!)
        let tbWrap = NSView(frame: NSRect(x: 0, y: 0, width: 380, height: 30))
        tbWrap.wantsLayer = true
        tbWrap.alphaValue = 0.0
        root.addSubview(tbWrap)
        self.toolbarContainer = tbWrap

        let tbGlass = NSVisualEffectView(frame: tbWrap.bounds)
        tbGlass.autoresizingMask = [.width, .height]
        tbGlass.material = .hudWindow
        tbGlass.blendingMode = .behindWindow
        tbGlass.state = .active
        tbGlass.appearance = NSAppearance(named: .darkAqua)
        tbGlass.wantsLayer = true
        tbGlass.layer?.cornerRadius = 11.0
        tbGlass.layer?.masksToBounds = true
        tbGlass.layer?.backgroundColor = NSColor(srgbRed: 0.08, green: 0.09, blue: 0.12, alpha: 0.78).cgColor
        tbGlass.layer?.borderWidth = 1.0
        tbGlass.layer?.borderColor = NSColor.white.withAlphaComponent(0.14).cgColor
        tbWrap.addSubview(tbGlass)
        self.toolbarGlass = tbGlass

        let pBtn = FirstClickButton(title: "", symbol: "pause.fill", style: "subtle", target: self, action: #selector(onPauseClicked))
        let mBtn = FirstClickButton(title: "Live ▾", symbol: "captions.bubble", style: "subtle", target: self, action: #selector(onModeClicked))
        let aBtn = FirstClickButton(title: "Ask", symbol: "sparkles", style: "active", target: self, action: #selector(onAskClicked))
        let cBtn = FirstClickButton(title: "Copy", symbol: "doc.on.doc", style: "subtle", target: self, action: #selector(onCopyClicked))
        let xBtn = FirstClickButton(title: "", symbol: "xmark", style: "subtle", target: self, action: #selector(onCloseClicked))
        for b in [pBtn, mBtn, aBtn, cBtn, xBtn] { tbGlass.addSubview(b) }
        self.pauseBtn = pBtn
        self.modeBtn = mBtn
        self.askBtn = aBtn
        self.copyBtn = cBtn
        self.closeBtn = xBtn

        // Smoked dark-glass caption card
        let glass = NSVisualEffectView(frame: NSRect(x: 0, y: headroomH, width: 640, height: singleCardH))
        glass.material = .hudWindow
        glass.blendingMode = .behindWindow
        glass.state = .active
        glass.appearance = NSAppearance(named: .darkAqua)
        glass.wantsLayer = true
        glass.layer?.cornerRadius = 16.0
        glass.layer?.masksToBounds = true
        glass.layer?.borderWidth = 1.0
        glass.layer?.borderColor = NSColor.white.withAlphaComponent(0.13).cgColor

        let tint = CALayer()
        tint.backgroundColor = NSColor(srgbRed: 0.06, green: 0.07, blue: 0.10, alpha: 0.76).cgColor
        tint.frame = glass.bounds
        tint.autoresizingMask = [.layerWidthSizable, .layerHeightSizable]
        glass.layer?.addSublayer(tint)
        self.cardTintLayer = tint
        root.addSubview(glass)
        self.cardGlass = glass

        // Optional Bilingual source line (top, muted 12pt)
        let srcLbl = NSTextField(labelWithString: "")
        srcLbl.font = NSFont.systemFont(ofSize: 12.0, weight: .regular)
        srcLbl.textColor = NSColor.white.withAlphaComponent(0.56)
        srcLbl.maximumNumberOfLines = 1
        srcLbl.lineBreakMode = .byTruncatingHead
        srcLbl.isHidden = true
        glass.addSubview(srcLbl)
        self.sourceLabel = srcLbl

        // Main 2-line caption text (identical SF Pro Medium 15.5pt for committed & provisional -> 0px jump!)
        let mainLbl = NSTextField(wrappingLabelWithString: "")
        mainLbl.font = NSFont.systemFont(ofSize: 15.5, weight: .medium)
        mainLbl.textColor = NSColor.white.withAlphaComponent(0.96)
        mainLbl.maximumNumberOfLines = 2
        mainLbl.lineBreakMode = .byTruncatingHead
        mainLbl.usesSingleLineMode = false
        mainLbl.allowsDefaultTighteningForTruncation = true
        glass.addSubview(mainLbl)
        self.mainLabel = mainLbl

        // Whisper Pill subviews (shown after 15s silence)
        let dot = NSView(frame: NSRect(x: 14, y: 12, width: 8, height: 8))
        dot.wantsLayer = true
        dot.layer?.cornerRadius = 4.0
        dot.layer?.backgroundColor = NSColor(srgbRed: 0.24, green: 0.82, blue: 0.56, alpha: 0.95).cgColor
        dot.isHidden = true
        glass.addSubview(dot)
        self.pillDot = dot

        let pLbl = NSTextField(labelWithString: "")
        pLbl.font = NSFont.systemFont(ofSize: 12.5, weight: .medium)
        pLbl.textColor = NSColor.white.withAlphaComponent(0.82)
        pLbl.maximumNumberOfLines = 1
        pLbl.lineBreakMode = .byTruncatingTail
        pLbl.isHidden = true
        glass.addSubview(pLbl)
        self.pillLabel = pLbl

        return p
    }

    // MARK: - Layout & Geometry

    private func targetScreen() -> NSScreen {
        if let pinned = pinnedScreen, NSScreen.screens.contains(pinned) {
            return pinned
        }
        let mouse = NSEvent.mouseLocation
        let found = NSScreen.screens.first(where: { $0.frame.contains(mouse) }) ?? NSScreen.main ?? NSScreen.screens[0]
        pinnedScreen = found
        return found
    }

    private func layoutForCurrentState(anchorReset: Bool) {
        guard let p = panel, let root = rootView, let glass = cardGlass, let tbWrap = toolbarContainer else { return }
        let scr = targetScreen()
        let vf = scr.visibleFrame

        let cardW: CGFloat
        let cardH: CGFloat
        if isWhisperPill {
            cardW = pillW
            cardH = pillH
        } else {
            cardW = min(720.0, max(460.0, floor(vf.width * 0.56)))
            cardH = (mode == "bilingual") ? bilingualCardH : singleCardH
        }
        let totalH = headroomH + cardH

        // Keep horizontal center and bottom-edge pinned cleanly even when switching Pill <-> Single <-> Bilingual!
        let originX: CGFloat
        let originY: CGFloat
        if !anchorReset, let prevOrigin = userDraggedOrigin {
            let prevCenterX = prevOrigin.x + p.frame.width * 0.5
            originX = max(vf.minX + 12, min(vf.maxX - cardW - 12, floor(prevCenterX - cardW * 0.5)))
            originY = max(vf.minY + 12, min(vf.maxY - totalH - 12, prevOrigin.y))
        } else {
            originX = floor(vf.minX + (vf.width - cardW) * 0.5)
            originY = floor(vf.minY + 42.0)
        }

        let newFrame = NSRect(x: originX, y: originY, width: cardW, height: totalH)
        p.setFrame(newFrame, display: true)
        root.frame = NSRect(x: 0, y: 0, width: cardW, height: totalH)

        // Note: HoverContainerView has isFlipped = true -> y=0 is TOP!
        // Toolbar sits inside transparent headroom strip [y: 2..32], centered horizontally.
        let tbW = min(cardW, 382.0)
        tbWrap.frame = NSRect(x: floor((cardW - tbW) * 0.5), y: 2.0, width: tbW, height: 30.0)
        layoutToolbarButtons(width: tbW)

        glass.frame = NSRect(x: 0, y: headroomH, width: cardW, height: cardH)
        glass.layer?.cornerRadius = isWhisperPill ? 16.0 : 16.0
        cardTintLayer?.frame = glass.bounds

        if isWhisperPill {
            sourceLabel?.isHidden = true
            mainLabel?.isHidden = true
            pillDot?.isHidden = false
            pillLabel?.isHidden = false
            pillDot?.frame = NSRect(x: 14, y: 12, width: 8, height: 8)
            pillLabel?.frame = NSRect(x: 28, y: 7, width: cardW - 40, height: 18)
            updatePillLabel()
            glass.alphaValue = isHovered ? 0.96 : 0.78
        } else {
            pillDot?.isHidden = true
            pillLabel?.isHidden = true
            mainLabel?.isHidden = false
            glass.alphaValue = 1.0
            let padX: CGFloat = 18.0
            let innerW = cardW - padX * 2.0
            if mode == "bilingual" {
                sourceLabel?.isHidden = false
                // NSVisualEffectView is NOT flipped (y=0 is bottom!)
                sourceLabel?.frame = NSRect(x: padX, y: cardH - 26.0, width: innerW, height: 16.0)
                mainLabel?.frame = NSRect(x: padX, y: 11.0, width: innerW, height: 48.0)
            } else {
                sourceLabel?.isHidden = true
                mainLabel?.frame = NSRect(x: padX, y: 10.0, width: innerW, height: 48.0)
            }
        }

        registerInteractiveFrame()
    }

    private func layoutToolbarButtons(width: CGFloat) {
        // NSVisualEffectView is non-flipped: y=3 centers 24pt buttons inside 30pt bar
        let h: CGFloat = 24.0
        let y: CGFloat = 3.0
        let pauseW: CGFloat = 28.0
        let askW: CGFloat = 62.0
        let copyW: CGFloat = 66.0
        let closeW: CGFloat = 26.0
        let gaps: CGFloat = 6.0 * 4.0 + 12.0
        let modeW = max(92.0, width - pauseW - askW - copyW - closeW - gaps)

        var x: CGFloat = 6.0
        pauseBtn?.frame = NSRect(x: x, y: y, width: pauseW, height: h); x += pauseW + 6.0
        modeBtn?.frame = NSRect(x: x, y: y, width: modeW, height: h); x += modeW + 6.0
        askBtn?.frame = NSRect(x: x, y: y, width: askW, height: h); x += askW + 6.0
        copyBtn?.frame = NSRect(x: x, y: y, width: copyW, height: h); x += copyW + 6.0
        closeBtn?.frame = NSRect(x: x, y: y, width: closeW, height: h)
    }

    private func updateToolbarLabels() {
        pauseBtn?.setVisualStyle(isPaused ? "active" : "subtle", title: "", symbol: isPaused ? "play.fill" : "pause.fill")
        let langUp = targetLang.uppercased()
        let label: String
        switch mode {
        case "translate": label = "→ \(langUp) ▾"
        case "bilingual": label = "2× \(langUp) ▾"
        default: label = "Original ▾"
        }
        modeBtn?.setVisualStyle("subtle", title: label, symbol: "captions.bubble")
    }

    private func updatePillLabel() {
        let appStr = activeApps.first ?? "Audio"
        let langUp = targetLang.uppercased()
        let modeStr: String
        switch mode {
        case "translate": modeStr = "→ \(langUp)"
        case "bilingual": modeStr = "2× \(langUp)"
        default: modeStr = "Captions"
        }
        if isPaused {
            pillDot?.layer?.backgroundColor = NSColor.systemOrange.withAlphaComponent(0.9).cgColor
            pillLabel?.stringValue = "Paused · \(modeStr)"
        } else {
            pillDot?.layer?.backgroundColor = NSColor(srgbRed: 0.24, green: 0.82, blue: 0.56, alpha: 0.95).cgColor
            pillLabel?.stringValue = "Listening · \(appStr) · \(modeStr)"
        }
    }

    private func renderTextNow() {
        dirtyRender = false
        guard isVisible, !isWhisperPill else { return }

        if mode == "bilingual" {
            let trimmedSrc = tailWords(sourceText, maxChars: 105)
            sourceLabel?.stringValue = trimmedSrc
        }

        // Keep newest ~155 chars so 2 lines always show the freshest speech with 0px jump!
        let maxTotal = 155
        var cStr = committedText.trimmingCharacters(in: .whitespacesAndNewlines)
        var pStr = provisionalText.trimmingCharacters(in: .whitespacesAndNewlines)

        let combinedLen = cStr.count + (cStr.isEmpty || pStr.isEmpty ? 0 : 1) + pStr.count
        if combinedLen > maxTotal {
            let keepForCommitted = max(0, maxTotal - pStr.count - (pStr.isEmpty ? 0 : 1))
            if keepForCommitted == 0 {
                cStr = ""
                pStr = tailWords(pStr, maxChars: maxTotal)
            } else {
                cStr = tailWords(cStr, maxChars: keepForCommitted)
            }
        }

        let font = NSFont.systemFont(ofSize: 15.5, weight: .medium)
        let pStyle = NSMutableParagraphStyle()
        pStyle.lineSpacing = 3.0
        pStyle.lineBreakMode = .byWordWrapping

        let attr = NSMutableAttributedString()
        if !cStr.isEmpty {
            attr.append(NSAttributedString(
                string: cStr,
                attributes: [
                    .font: font,
                    .foregroundColor: NSColor.white.withAlphaComponent(0.96),
                    .paragraphStyle: pStyle
                ]
            ))
        }
        if !pStr.isEmpty {
            if !cStr.isEmpty {
                attr.append(NSAttributedString(string: " ", attributes: [.font: font, .paragraphStyle: pStyle]))
            }
            attr.append(NSAttributedString(
                string: pStr,
                attributes: [
                    .font: font,
                    .foregroundColor: NSColor.white.withAlphaComponent(0.60),
                    .paragraphStyle: pStyle
                ]
            ))
        }
        mainLabel?.attributedStringValue = attr
    }

    private func tailWords(_ text: String, maxChars: Int) -> String {
        let s = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard s.count > maxChars, maxChars > 8 else { return s }
        let startIdx = s.index(s.endIndex, offsetBy: -maxChars)
        let slice = String(s[startIdx...])
        if let sp = slice.firstIndex(of: " ") {
            let after = slice[slice.index(after: sp)...]
            if !after.isEmpty { return String(after) }
        }
        return slice
    }

    // MARK: - Silence Lifecycle & Hover

    private func scheduleSilenceLifecycle() {
        dimTimer?.invalidate(); dimTimer = nil
        pillTimer?.invalidate(); pillTimer = nil
        guard isVisible, !isPaused else { return }

        dimTimer = Timer.scheduledTimer(withTimeInterval: 3.5, repeats: false) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, self.isVisible, !self.isHovered, !self.isWhisperPill else { return }
                NSAnimationContext.runAnimationGroup { ctx in
                    ctx.duration = 0.25
                    self.mainLabel?.animator().alphaValue = 0.72
                    self.sourceLabel?.animator().alphaValue = 0.60
                }
            }
        }
        pillTimer = Timer.scheduledTimer(withTimeInterval: 15.0, repeats: false) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, self.isVisible, !self.isHovered, !self.isWhisperPill else { return }
                self.isWhisperPill = true
                self.layoutForCurrentState(anchorReset: false)
            }
        }
    }

    private func handleHoverChanged(_ hovering: Bool) {
        isHovered = hovering
        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.12
            self.toolbarContainer?.animator().alphaValue = hovering ? 1.0 : 0.0
            if self.isWhisperPill {
                self.cardGlass?.animator().alphaValue = hovering ? 0.96 : 0.78
            } else if hovering {
                self.mainLabel?.animator().alphaValue = 1.0
                self.sourceLabel?.animator().alphaValue = 1.0
            }
        }
    }

    private func cancelTimers() {
        flushTimer?.invalidate(); flushTimer = nil
        dimTimer?.invalidate(); dimTimer = nil
        pillTimer?.invalidate(); pillTimer = nil
    }

    // MARK: - OwnWindowsRegistry & Drag Tracking

    private func registerInteractiveFrame() {
        guard let p = panel, isVisible else { return }
        let wid = UInt32(p.windowNumber)
        // Only register the visible glass card area (excluding transparent headroom when not hovered)
        let cardH = isWhisperPill ? pillH : ((mode == "bilingual") ? bilingualCardH : singleCardH)
        let appKitCardRect = NSRect(x: p.frame.origin.x, y: p.frame.origin.y, width: p.frame.width, height: cardH)
        let cgRect = appKitRectToCG(appKitCardRect)
        let panelRef = p
        gOwnWindows.setInteractivePanel(windowID: wid, rect: cgRect) { dodge in
            DispatchQueue.main.async {
                panelRef.ignoresMouseEvents = dodge
            }
        }
    }

    private func appKitRectToCG(_ r: NSRect) -> CGRect {
        let primaryH = NSScreen.screens.first?.frame.height ?? 1117.0
        return CGRect(x: r.origin.x, y: primaryH - r.origin.y - r.size.height, width: r.size.width, height: r.size.height)
    }

    func windowDidMove(_ notification: Notification) {
        guard let p = panel, isVisible else { return }
        userDraggedOrigin = p.frame.origin
        if let scr = p.screen { pinnedScreen = scr }
        registerInteractiveFrame()
    }

    // MARK: - Toolbar Actions

    @objc private func onPauseClicked() {
        isPaused.toggle()
        updateToolbarLabels()
        if isWhisperPill { updatePillLabel() }
        gOut.write(["event": "caption_action", "action": "toggle_pause", "paused": isPaused])
    }

    @objc private func onModeClicked() {
        guard let btn = modeBtn else { return }
        let menu = NSMenu()
        let presets: [(String, String, String)] = [
            ("Original (Transcribe)", "transcribe", targetLang),
            ("Translate → English", "translate", "en"),
            ("Translate → Spanish", "translate", "es"),
            ("Translate → German", "translate", "de"),
            ("Translate → French", "translate", "fr"),
            ("Translate → Japanese", "translate", "ja"),
            ("Translate → Chinese", "translate", "zh"),
            ("Bilingual → English", "bilingual", "en"),
            ("Bilingual → Spanish", "bilingual", "es"),
            ("Bilingual → German", "bilingual", "de"),
        ]
        for (title, m, lang) in presets {
            let item = NSMenuItem(title: title, action: #selector(onModeMenuSelected(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = [m, lang]
            if m == mode && (m == "transcribe" || lang == targetLang) {
                item.state = .on
            }
            menu.addItem(item)
        }
        menu.popUp(positioning: nil, at: NSPoint(x: 0, y: btn.bounds.height + 4), in: btn)
    }

    @objc private func onModeMenuSelected(_ sender: NSMenuItem) {
        guard let arr = sender.representedObject as? [String], arr.count == 2 else { return }
        let newMode = arr[0]
        let newLang = arr[1]
        self.mode = newMode
        self.targetLang = newLang
        updateToolbarLabels()
        layoutForCurrentState(anchorReset: false)
        renderTextNow()
        gOut.write(["event": "caption_action", "action": "set_mode", "mode": newMode, "target_lang": newLang])
    }

    @objc private func onAskClicked() {
        HudManager.shared.showQuickType(placeholder: "Ask about what's playing…")
    }

    @objc private func onCopyClicked() {
        let fallback = [committedText, provisionalText].filter { !$0.isEmpty }.joined(separator: " ")
        if !fallback.isEmpty {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(fallback, forType: .string)
        }
        flashCopiedFeedback()
        gOut.write(["event": "caption_action", "action": "copy"])
    }

    @objc private func onCloseClicked() {
        hide()
        gOut.write(["event": "caption_action", "action": "stop"])
    }
}
