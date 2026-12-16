// Local Lasta — Top-Right Adaptive Pure-AppKit Frosted Glass HUD
//
// Zero SwiftUI NSHostingView overhead, zero 60Hz timers, 100% reliable 1st-click buttons.
// States:
//   HIDDEN      -> 0px on screen (orderOut)
//   PILL        -> Listening (live 5-bar AUHAL RMS meter) | Transcribing | Thinking | Acting (click-through!)
//   TOAST       -> Tier A crisp 1.6s micro-confirmation ("✓ Volume 50%", "✓ Play / Pause")
//   CARD        -> Tier B 400pt streaming card (30Hz coalesced, 4-primitive micro-markdown,
//                  verified clickable local paths, [Copy] [Insert] [Pin] [×], monotonic growth)
//   CONFIRMING  -> Pinned amber/red card, UNTRUNCATED scrollable monospace command/target,
//                  300ms anti-misclick guard on [Allow], temporary Carbon ⌃⌥↩ / ⌃⌥⎋ hotkeys
//   QUICK_TYPE  -> ⌥Space tap inline prompt bar with ↑/↓ transcript recall & focus restoration

import AppKit
import Carbon
import CoreGraphics
import Foundation
import QuartzCore

// MARK: - First-Click Capsule Button (Works Without Activating Panel!)

final class FirstClickButton: NSButton {
    private var hoverTrack: NSTrackingArea?
    private var hovered = false { didSet { updateFill() } }
    private var baseTint: NSColor = NSColor.labelColor.withAlphaComponent(0.08)
    private var hoverTint: NSColor = NSColor.labelColor.withAlphaComponent(0.16)
    private var accentStyle: String = "subtle" // subtle | primary | danger | active

    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override var needsPanelToBecomeKey: Bool { false }

    init(title: String, symbol: String? = nil, style: String = "subtle", target: AnyObject?, action: Selector?) {
        super.init(frame: .zero)
        self.accentStyle = style
        self.isBordered = false
        self.bezelStyle = .regularSquare
        self.focusRingType = .none
        self.target = target
        self.action = action
        self.wantsLayer = true
        self.layer?.cornerRadius = 7.0
        self.layer?.masksToBounds = true
        self.font = NSFont.systemFont(ofSize: 11.5, weight: style == "primary" || style == "danger" ? .semibold : .medium)
        self.imagePosition = title.isEmpty ? .imageOnly : .imageLeading
        self.imageHugsTitle = true
        if let sym = symbol,
           let img = NSImage(systemSymbolName: sym, accessibilityDescription: title)?
            .withSymbolConfiguration(NSImage.SymbolConfiguration(pointSize: 10.5, weight: .semibold)) {
            self.image = img
        }
        applyPalette(title: title)
    }

    required init?(coder: NSCoder) { fatalError("unused") }

    func setVisualStyle(_ style: String, title: String? = nil, symbol: String? = nil) {
        self.accentStyle = style
        if let sym = symbol,
           let img = NSImage(systemSymbolName: sym, accessibilityDescription: title ?? self.title)?
            .withSymbolConfiguration(NSImage.SymbolConfiguration(pointSize: 10.5, weight: .semibold)) {
            self.image = img
        }
        applyPalette(title: title ?? self.title)
    }

    private func applyPalette(title: String) {
        let fg: NSColor
        switch accentStyle {
        case "primary":
            baseTint = NSColor(srgbRed: 0.14, green: 0.56, blue: 0.96, alpha: 0.88)
            hoverTint = NSColor(srgbRed: 0.14, green: 0.56, blue: 0.96, alpha: 1.0)
            fg = .white
        case "danger":
            baseTint = NSColor(srgbRed: 0.90, green: 0.25, blue: 0.25, alpha: 0.88)
            hoverTint = NSColor(srgbRed: 0.90, green: 0.25, blue: 0.25, alpha: 1.0)
            fg = .white
        case "active":
            baseTint = NSColor(srgbRed: 0.22, green: 0.74, blue: 0.97, alpha: 0.26)
            hoverTint = NSColor(srgbRed: 0.22, green: 0.74, blue: 0.97, alpha: 0.38)
            fg = NSColor(srgbRed: 0.22, green: 0.74, blue: 0.97, alpha: 1.0)
        default:
            baseTint = NSColor.labelColor.withAlphaComponent(0.08)
            hoverTint = NSColor.labelColor.withAlphaComponent(0.16)
            fg = NSColor.labelColor.withAlphaComponent(0.86)
        }
        self.contentTintColor = fg
        self.attributedTitle = NSAttributedString(
            string: title,
            attributes: [
                .font: self.font ?? NSFont.systemFont(ofSize: 11.5, weight: .medium),
                .foregroundColor: fg
            ]
        )
        updateFill()
    }

    private func updateFill() {
        let alphaMult: CGFloat = isEnabled ? 1.0 : 0.42
        layer?.backgroundColor = (hovered && isEnabled ? hoverTint : baseTint).withAlphaComponent(
            (hovered && isEnabled ? hoverTint : baseTint).alphaComponent * alphaMult
        ).cgColor
    }

    override var isEnabled: Bool {
        didSet { updateFill() }
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let t = hoverTrack { removeTrackingArea(t) }
        let area = NSTrackingArea(rect: bounds, options: [.mouseEnteredAndExited, .activeAlways, .inVisibleRect], owner: self, userInfo: nil)
        addTrackingArea(area)
        hoverTrack = area
    }

    override func mouseEntered(with event: NSEvent) { hovered = true }
    override func mouseExited(with event: NSEvent) { hovered = false }
}

// MARK: - Hover-Tracking Root Container

final class HoverContainerView: NSView {
    var onHoverChanged: ((Bool) -> Void)?
    private var trackArea: NSTrackingArea?

    override var isFlipped: Bool { true }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let t = trackArea { removeTrackingArea(t) }
        let area = NSTrackingArea(rect: bounds, options: [.mouseEnteredAndExited, .activeAlways, .inVisibleRect], owner: self, userInfo: nil)
        addTrackingArea(area)
        trackArea = area
    }

    override func mouseEntered(with event: NSEvent) { onHoverChanged?(true) }
    override func mouseExited(with event: NSEvent) { onHoverChanged?(false) }
}

// MARK: - Non-Activating Glass NSPanel

private final class HudPanel: NSPanel {
    var allowKeyFocus = false
    override var canBecomeKey: Bool { allowKeyFocus }
    override var canBecomeMain: Bool { false }

    init() {
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: 320, height: 40),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        isFloatingPanel = true
        hidesOnDeactivate = false
        becomesKeyOnlyIfNeeded = true
        level = .statusBar
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        sharingType = .none
        backgroundColor = .clear
        isOpaque = false
        hasShadow = true
        isMovableByWindowBackground = true
        animationBehavior = .none
    }
}

// MARK: - 4-Primitive Micro-Markdown Renderer (+ Verified Clickable Local Paths)

private enum MicroMarkdown {
    private static let bodyFont = NSFont.systemFont(ofSize: 13.0, weight: .regular)
    private static let boldFont = NSFont.systemFont(ofSize: 13.0, weight: .semibold)
    private static let codeFont = NSFont.monospacedSystemFont(ofSize: 11.8, weight: .regular)
    private static let fenceFont = NSFont.monospacedSystemFont(ofSize: 11.5, weight: .regular)
    private static let pathRegex = try! NSRegularExpression(pattern: #"(?:~/|/Users/|/tmp/|/Applications/)[^\s`'",;)\]}]+"#)

    static func render(_ raw: String) -> NSAttributedString {
        let out = NSMutableAttributedString()
        let lines = raw.replacingOccurrences(of: "\r\n", with: "\n").components(separatedBy: "\n")

        var inFence = false
        var fenceLines: [String] = []

        func flushFence() {
            guard !fenceLines.isEmpty else { return }
            let code = fenceLines.joined(separator: "\n")
            let pStyle = NSMutableParagraphStyle()
            pStyle.lineSpacing = 2.0
            pStyle.paragraphSpacingBefore = 4.0
            pStyle.paragraphSpacing = 5.0
            pStyle.headIndent = 8.0
            pStyle.firstLineHeadIndent = 8.0
            let attrs: [NSAttributedString.Key: Any] = [
                .font: fenceFont,
                .foregroundColor: NSColor.labelColor.withAlphaComponent(0.92),
                .backgroundColor: NSColor.labelColor.withAlphaComponent(0.07),
                .paragraphStyle: pStyle
            ]
            if out.length > 0 { out.append(NSAttributedString(string: "\n")) }
            out.append(NSAttributedString(string: code, attributes: attrs))
            fenceLines.removeAll()
        }

        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("```") {
                if inFence {
                    flushFence()
                    inFence = false
                } else {
                    inFence = true
                }
                continue
            }
            if inFence {
                fenceLines.append(line)
                continue
            }

            if out.length > 0 { out.append(NSAttributedString(string: "\n")) }

            let pStyle = NSMutableParagraphStyle()
            pStyle.lineSpacing = 2.5
            pStyle.paragraphSpacing = 3.0

            var content = line
            var isHeading = false
            if trimmed.hasPrefix("### ") {
                content = String(trimmed.dropFirst(4))
                isHeading = true
            } else if trimmed.hasPrefix("## ") {
                content = String(trimmed.dropFirst(3))
                isHeading = true
            } else if trimmed.hasPrefix("# ") {
                content = String(trimmed.dropFirst(2))
                isHeading = true
            } else if trimmed.hasPrefix("- ") || trimmed.hasPrefix("* ") {
                content = "• " + String(trimmed.dropFirst(2))
                pStyle.headIndent = 14.0
                pStyle.firstLineHeadIndent = 2.0
            }

            let rendered = renderInline(content, baseFont: isHeading ? boldFont : bodyFont, pStyle: pStyle)
            out.append(rendered)
        }
        if inFence { flushFence() }
        return out
    }

    private static func renderInline(_ line: String, baseFont: NSFont, pStyle: NSParagraphStyle) -> NSAttributedString {
        let baseAttrs: [NSAttributedString.Key: Any] = [
            .font: baseFont,
            .foregroundColor: NSColor.labelColor.withAlphaComponent(0.94),
            .paragraphStyle: pStyle
        ]
        let result = NSMutableAttributedString()
        let chars = Array(line)
        let n = chars.count
        var i = 0
        var buf = ""

        func flushPlain() {
            guard !buf.isEmpty else { return }
            result.append(linkifyPaths(buf, baseAttrs: baseAttrs))
            buf = ""
        }

        while i < n {
            // Inline `code`
            if chars[i] == "`" {
                if let end = (i + 1..<n).first(where: { chars[$0] == "`" }), end > i + 1 {
                    flushPlain()
                    let token = String(chars[(i + 1)..<end])
                    var cAttrs = baseAttrs
                    cAttrs[.font] = codeFont
                    cAttrs[.backgroundColor] = NSColor.labelColor.withAlphaComponent(0.09)
                    result.append(linkifyPaths(token, baseAttrs: cAttrs))
                    i = end + 1
                    continue
                }
            }
            // Inline **bold**
            if i + 1 < n && chars[i] == "*" && chars[i + 1] == "*" {
                var end = -1
                var j = i + 2
                while j + 1 < n {
                    if chars[j] == "*" && chars[j + 1] == "*" { end = j; break }
                    j += 1
                }
                if end > i + 2 {
                    flushPlain()
                    let token = String(chars[(i + 2)..<end])
                    var bAttrs = baseAttrs
                    bAttrs[.font] = boldFont
                    result.append(linkifyPaths(token, baseAttrs: bAttrs))
                    i = end + 2
                    continue
                }
            }
            buf.append(chars[i])
            i += 1
        }
        flushPlain()
        return result
    }

    private static func linkifyPaths(_ s: String, baseAttrs: [NSAttributedString.Key: Any]) -> NSAttributedString {
        let attr = NSMutableAttributedString(string: s, attributes: baseAttrs)
        let ns = s as NSString
        let matches = pathRegex.matches(in: s, range: NSRange(location: 0, length: ns.length))
        for m in matches {
            let rawPath = ns.substring(with: m.range).trimmingCharacters(in: CharacterSet(charactersIn: ".,:"))
            let expanded = (rawPath as NSString).expandingTildeInPath
            if FileManager.default.fileExists(atPath: expanded) {
                var comps = URLComponents()
                comps.scheme = "lasta-path"
                comps.path = expanded
                if let url = comps.url {
                    attr.addAttributes([
                        .link: url,
                        .foregroundColor: NSColor(srgbRed: 0.22, green: 0.65, blue: 0.98, alpha: 1.0),
                        .underlineStyle: NSUnderlineStyle.single.rawValue
                    ], range: m.range)
                }
            }
        }
        return attr
    }
}

// MARK: - HUD Manager (Single Adaptive Panel, 6 States)

@available(macOS 14.0, *)
@MainActor
final class HudManager: NSObject, NSWindowDelegate, NSTextViewDelegate, NSTextFieldDelegate {
    static let shared = HudManager()

    enum Mode: Equatable {
        case hidden
        case pill
        case toast
        case card
        case confirming
        case quickType
    }

    private var panel: HudPanel?
    private var rootContainer: HoverContainerView?
    private var borderLayer: CAShapeLayer?

    // Pill / Toast subviews
    private var pillRow: NSView?
    private var pillIcon: NSImageView?
    private var pillLabel: NSTextField?
    private var levelBars: [CALayer] = []
    private var meterContainer: NSView?

    // Card subviews
    private var cardHeader: NSView?
    private var cardTitleLabel: NSTextField?
    private var copyBtn: FirstClickButton?
    private var insertBtn: FirstClickButton?
    private var pinBtn: FirstClickButton?
    private var closeBtn: FirstClickButton?
    private var cardScroll: NSScrollView?
    private var cardTextView: NSTextView?

    // Confirm subviews
    private var confirmHeader: NSView?
    private var confirmTitleLabel: NSTextField?
    private var confirmCountdownLabel: NSTextField?
    private var confirmReasonLabel: NSTextField?
    private var confirmCmdScroll: NSScrollView?
    private var confirmCmdView: NSTextView?
    private var confirmFooter: NSView?
    private var denyBtn: FirstClickButton?
    private var allowBtn: FirstClickButton?

    // Quick-Type subviews
    private var quickBox: NSView?
    private var quickField: NSTextField?
    private var quickHintLabel: NSTextField?

    // State
    private(set) var mode: Mode = .hidden
    private var isHovered = false
    private var isPinned = false
    private var userDragged = false
    private var programmaticMove = false
    private var isStreaming = false
    private var isActingClickThrough = false
    private var activeScreenID: CGDirectDisplayID = CGMainDisplayID()
    private var anchoredTopY: CGFloat = 0
    private var monotonicHeight: CGFloat = 0

    // Content & 30Hz streaming coalescer
    private var currentRawText = ""
    private var lastNonEmptyReply = ""
    private var pendingStreamText: String?
    private var pendingStreamChip: String?
    private var streamFlushTimer: Timer?
    private var fadeTimer: Timer?

    // Confirm state
    private var confirmRequestID: String?
    private var confirmRemainingSec: Int = 25
    private var confirmTickTimer: Timer?
    private var confirmGuardTimer: Timer?
    private var confirmAllowReady = false

    // Quick-Type history & focus restoration
    private var promptHistory: [String] = []
    private var historyCursor: Int = -1
    private var previousFrontApp: NSRunningApplication?

    // Hotkey IDs shared with CarbonHotKeyHub
    private let kConfirmAllowHotkeyID: UInt32 = 2
    private let kConfirmDenyHotkeyID: UInt32 = 3

    private override init() {
        super.init()
    }

    // MARK: - Panel Construction

    private func ensurePanel() -> HudPanel {
        if let p = panel { return p }
        let p = HudPanel()
        p.delegate = self

        let container = HoverContainerView(frame: NSRect(x: 0, y: 0, width: 320, height: 40))
        container.autoresizingMask = [.width, .height]
        container.wantsLayer = true
        container.onHoverChanged = { [weak self] hovering in
            self?.handleHoverChanged(hovering)
        }

        if #available(macOS 26.0, *) {
            let glass = NSGlassEffectView(frame: container.bounds)
            glass.style = .regular
            glass.cornerRadius = 16.0
            glass.autoresizingMask = [.width, .height]
            glass.contentView = container
            p.contentView = glass
        } else {
            let fx = NSVisualEffectView(frame: container.bounds)
            fx.material = .hudWindow
            fx.blendingMode = .behindWindow
            fx.state = .active
            fx.wantsLayer = true
            fx.layer?.cornerRadius = 16.0
            fx.layer?.masksToBounds = true
            fx.autoresizingMask = [.width, .height]
            fx.addSubview(container)
            p.contentView = fx
        }

        let bLayer = CAShapeLayer()
        bLayer.fillColor = nil
        bLayer.lineWidth = 0.75
        bLayer.strokeColor = NSColor.white.withAlphaComponent(0.16).cgColor
        container.layer?.addSublayer(bLayer)
        self.borderLayer = bLayer

        self.panel = p
        self.rootContainer = container
        buildSubviews(in: container)

        gOwnWindows.registerWindowID(UInt32(p.windowNumber))
        gOwnWindows.setHudDodgeHandler { [weak self] dodge in
            DispatchQueue.main.async {
                guard let self, let panel = self.panel else { return }
                if dodge {
                    panel.ignoresMouseEvents = true
                } else {
                    panel.ignoresMouseEvents = self.isActingClickThrough
                }
            }
        }
        DisplayReconfigNotifier.shared.bump()
        return p
    }

    private func buildSubviews(in root: NSView) {
        // 1. Pill / Toast row
        let pr = NSView(frame: .zero)
        let pIcon = NSImageView(frame: .zero)
        pIcon.imageScaling = .scaleProportionallyDown
        let pLbl = NSTextField(labelWithString: "")
        pLbl.font = NSFont.systemFont(ofSize: 13.0, weight: .medium)
        pLbl.textColor = NSColor.labelColor.withAlphaComponent(0.95)
        pLbl.lineBreakMode = .byTruncatingTail
        pLbl.maximumNumberOfLines = 1

        let meter = NSView(frame: NSRect(x: 0, y: 0, width: 26, height: 18))
        meter.wantsLayer = true
        var bars: [CALayer] = []
        for i in 0..<5 {
            let b = CALayer()
            b.backgroundColor = NSColor(srgbRed: 0.22, green: 0.74, blue: 0.97, alpha: 0.95).cgColor
            b.cornerRadius = 1.5
            b.frame = CGRect(x: CGFloat(i) * 5.0, y: 7, width: 3.0, height: 4.0)
            meter.layer?.addSublayer(b)
            bars.append(b)
        }
        pr.addSubview(pIcon)
        pr.addSubview(meter)
        pr.addSubview(pLbl)
        root.addSubview(pr)
        self.pillRow = pr
        self.pillIcon = pIcon
        self.pillLabel = pLbl
        self.meterContainer = meter
        self.levelBars = bars

        // 2. Card views
        let ch = NSView(frame: .zero)
        let cTitle = NSTextField(labelWithString: "Lasta")
        cTitle.font = NSFont.systemFont(ofSize: 11.5, weight: .semibold)
        cTitle.textColor = NSColor.secondaryLabelColor
        cTitle.lineBreakMode = .byTruncatingTail

        let bCopy = FirstClickButton(title: "Copy", symbol: "doc.on.doc", style: "subtle", target: self, action: #selector(onCopyClicked))
        let bIns = FirstClickButton(title: "Insert", symbol: "text.insert", style: "subtle", target: self, action: #selector(onInsertClicked))
        let bPin = FirstClickButton(title: "", symbol: "pin", style: "subtle", target: self, action: #selector(onPinClicked))
        bPin.toolTip = "Pin card"
        let bClose = FirstClickButton(title: "", symbol: "xmark", style: "subtle", target: self, action: #selector(onCloseClicked))
        bClose.toolTip = "Dismiss"

        for v: NSView in [cTitle, bCopy, bIns, bPin, bClose] { ch.addSubview(v) }
        root.addSubview(ch)
        self.cardHeader = ch
        self.cardTitleLabel = cTitle
        self.copyBtn = bCopy
        self.insertBtn = bIns
        self.pinBtn = bPin
        self.closeBtn = bClose

        let scroll = NSScrollView(frame: .zero)
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.drawsBackground = false
        scroll.borderType = .noBorder
        let tv = NSTextView(frame: NSRect(x: 0, y: 0, width: 372, height: 40))
        tv.isEditable = false
        tv.isSelectable = true
        tv.drawsBackground = false
        tv.isRichText = true
        tv.isAutomaticLinkDetectionEnabled = false
        tv.textContainerInset = NSSize(width: 0, height: 2)
        tv.textContainer?.lineFragmentPadding = 0
        tv.textContainer?.widthTracksTextView = true
        tv.isVerticallyResizable = true
        tv.isHorizontallyResizable = false
        tv.autoresizingMask = [.width]
        tv.delegate = self
        scroll.documentView = tv
        scroll.contentView.postsBoundsChangedNotifications = true
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(onCardScrolled),
            name: NSView.boundsDidChangeNotification,
            object: scroll.contentView
        )
        root.addSubview(scroll)
        self.cardScroll = scroll
        self.cardTextView = tv

        // 3. Confirm views
        let cfh = NSView(frame: .zero)
        let cfTitle = NSTextField(labelWithString: "Confirm Action")
        cfTitle.font = NSFont.systemFont(ofSize: 12.5, weight: .semibold)
        cfTitle.textColor = NSColor(srgbRed: 0.96, green: 0.62, blue: 0.04, alpha: 1.0)
        let cfCount = NSTextField(labelWithString: "25s")
        cfCount.font = NSFont.monospacedDigitSystemFont(ofSize: 11.5, weight: .medium)
        cfCount.textColor = NSColor.secondaryLabelColor
        cfCount.alignment = .right
        cfh.addSubview(cfTitle)
        cfh.addSubview(cfCount)
        root.addSubview(cfh)
        self.confirmHeader = cfh
        self.confirmTitleLabel = cfTitle
        self.confirmCountdownLabel = cfCount

        let cfReason = NSTextField(wrappingLabelWithString: "")
        cfReason.font = NSFont.systemFont(ofSize: 12.5, weight: .regular)
        cfReason.textColor = NSColor.labelColor.withAlphaComponent(0.92)
        root.addSubview(cfReason)
        self.confirmReasonLabel = cfReason

        let cfScroll = NSScrollView(frame: .zero)
        cfScroll.hasVerticalScroller = true
        cfScroll.autohidesScrollers = true
        cfScroll.drawsBackground = true
        cfScroll.backgroundColor = NSColor.labelColor.withAlphaComponent(0.08)
        cfScroll.borderType = .noBorder
        cfScroll.wantsLayer = true
        cfScroll.layer?.cornerRadius = 8.0
        cfScroll.layer?.masksToBounds = true
        let cfTV = NSTextView(frame: NSRect(x: 0, y: 0, width: 380, height: 48))
        cfTV.isEditable = false
        cfTV.isSelectable = true
        cfTV.drawsBackground = false
        cfTV.font = NSFont.monospacedSystemFont(ofSize: 11.8, weight: .medium)
        cfTV.textColor = NSColor.labelColor
        cfTV.textContainerInset = NSSize(width: 8, height: 6)
        cfTV.textContainer?.widthTracksTextView = true
        cfTV.isVerticallyResizable = true
        cfTV.isHorizontallyResizable = false
        cfTV.autoresizingMask = [.width]
        cfScroll.documentView = cfTV
        root.addSubview(cfScroll)
        self.confirmCmdScroll = cfScroll
        self.confirmCmdView = cfTV

        let cff = NSView(frame: .zero)
        let bDeny = FirstClickButton(title: "Deny  Esc", symbol: "xmark", style: "subtle", target: self, action: #selector(onDenyClicked))
        let bAllow = FirstClickButton(title: "Allow  ⌃⌥↩", symbol: "checkmark", style: "primary", target: self, action: #selector(onAllowClicked))
        cff.addSubview(bDeny)
        cff.addSubview(bAllow)
        root.addSubview(cff)
        self.confirmFooter = cff
        self.denyBtn = bDeny
        self.allowBtn = bAllow

        // 4. Quick-Type bar
        let qb = NSView(frame: .zero)
        let qf = NSTextField(frame: .zero)
        qf.isBordered = false
        qf.isBezeled = false
        qf.drawsBackground = false
        qf.focusRingType = .none
        qf.font = NSFont.systemFont(ofSize: 14.0, weight: .regular)
        qf.textColor = NSColor.labelColor
        qf.placeholderString = "Ask Lasta… (↑ last)"
        qf.delegate = self
        let qh = NSTextField(labelWithString: "↩ Send · Esc")
        qh.font = NSFont.systemFont(ofSize: 10.5, weight: .medium)
        qh.textColor = NSColor.tertiaryLabelColor
        qh.alignment = .right
        qb.addSubview(qf)
        qb.addSubview(qh)
        root.addSubview(qb)
        self.quickBox = qb
        self.quickField = qf
        self.quickHintLabel = qh

        hideAllModeViews()
    }

    private func hideAllModeViews() {
        pillRow?.isHidden = true
        cardHeader?.isHidden = true
        cardScroll?.isHidden = true
        confirmHeader?.isHidden = true
        confirmReasonLabel?.isHidden = true
        confirmCmdScroll?.isHidden = true
        confirmFooter?.isHidden = true
        quickBox?.isHidden = true
    }

    // MARK: - Positioning & Frame Helpers

    private func anchorScreen() -> NSScreen {
        if mode == .hidden || !userDragged {
            activeScreenID = activeDisplayGeometry().displayID
        }
        return nsScreen(for: activeScreenID) ?? NSScreen.main ?? NSScreen.screens.first!
    }

    private func applyPanelSize(width: CGFloat, height: CGFloat, borderColor: NSColor? = nil, borderWidth: CGFloat = 0.75) {
        let p = ensurePanel()
        let scr = anchorScreen()
        let vf = scr.visibleFrame
        let targetX: CGFloat
        let targetTopY: CGFloat
        if userDragged && mode != .hidden {
            targetX = max(vf.minX + 8, min(vf.maxX - width - 8, p.frame.origin.x))
            targetTopY = min(vf.maxY - 6, max(vf.minY + height + 8, p.frame.maxY))
        } else {
            targetX = vf.maxX - width - 14.0
            targetTopY = vf.maxY - 10.0
            anchoredTopY = targetTopY
        }
        let targetY = max(vf.minY + 10.0, targetTopY - height)
        let newFrame = NSRect(x: round(targetX), y: round(targetY), width: round(width), height: round(height))

        programmaticMove = true
        p.setFrame(newFrame, display: true)
        programmaticMove = false

        if let b = borderLayer {
            let bounds = CGRect(origin: .zero, size: newFrame.size).insetBy(dx: borderWidth / 2, dy: borderWidth / 2)
            b.path = CGPath(roundedRect: bounds, cornerWidth: 16.0, cornerHeight: 16.0, transform: nil)
            b.lineWidth = borderWidth
            b.strokeColor = (borderColor ?? NSColor.white.withAlphaComponent(0.16)).cgColor
        }
        updateOwnWindowsGeometry()
    }

    private func updateOwnWindowsGeometry() {
        guard let p = panel, mode != .hidden, !p.ignoresMouseEvents else {
            gOwnWindows.setInteractiveHudFrame(nil)
            return
        }
        gOwnWindows.setInteractiveHudFrame(appKitRectToCG(p.frame))
    }

    func windowDidMove(_ notification: Notification) {
        guard !programmaticMove, mode != .hidden else { return }
        userDragged = true
        if mode == .card {
            setPinned(true)
        }
        updateOwnWindowsGeometry()
    }

    func windowDidResignKey(_ notification: Notification) {
        if mode == .quickType {
            closeQuickType(restoreApp: false)
        }
    }

    // MARK: - Public State Transitions

    func recordPromptHistory(_ text: String) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return }
        if promptHistory.last != t {
            promptHistory.append(t)
            if promptHistory.count > 12 { promptHistory.removeFirst() }
        }
    }

    func showListening(handsFree: Bool = false) {
        cancelTimers()
        if mode == .confirming {
            // In continuous Always-Listening mode, keep the confirmation card visible so user can say "yes"/"no"!
            if handsFree { return }
            resolveConfirm(approved: false)
        }
        let p = ensurePanel()
        p.allowKeyFocus = false
        isActingClickThrough = false
        p.ignoresMouseEvents = false
        p.alphaValue = 1.0
        isStreaming = false
        mode = .pill
        gOwnWindows.setEscActive(true)

        hideAllModeViews()
        pillRow?.isHidden = false
        pillIcon?.isHidden = true
        meterContainer?.isHidden = false

        let msg = handsFree ? "Listening · 2× ⌘ off" : "Listening…"
        pillLabel?.stringValue = msg
        let w: CGFloat = handsFree ? 212 : 168
        let h: CGFloat = 38
        applyPanelSize(width: w, height: h, borderColor: NSColor(srgbRed: 0.22, green: 0.74, blue: 0.97, alpha: 0.45), borderWidth: 1.0)
        pillRow?.frame = NSRect(x: 0, y: 0, width: w, height: h)
        meterContainer?.frame = NSRect(x: 14, y: 10, width: 26, height: 18)
        pillLabel?.frame = NSRect(x: 48, y: 10, width: w - 60, height: 18)
        p.orderFrontRegardless()
        updateOwnWindowsGeometry()
    }

    func updateAudioLevel(_ rms: Float) {
        guard mode == .pill, meterContainer?.isHidden == false else { return }
        let norm = CGFloat(min(1.0, max(0.0, rms * 9.5)))
        let weights: [CGFloat] = [0.55, 0.85, 1.0, 0.80, 0.50]
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for (idx, bar) in levelBars.enumerated() {
            let h = max(3.5, min(16.0, 3.5 + norm * 13.0 * weights[idx]))
            bar.frame = CGRect(x: CGFloat(idx) * 5.0, y: (18.0 - h) / 2.0, width: 3.0, height: h)
        }
        CATransaction.commit()
    }

    func showWorking(state: String, chip: String) {
        cancelFadeTimer()
        if mode == .confirming { return } // Never overwrite active safety confirmation
        let p = ensurePanel()
        p.allowKeyFocus = false
        let upper = state.uppercased()
        isActingClickThrough = (upper == "ACTING")
        p.ignoresMouseEvents = isActingClickThrough
        p.alphaValue = isActingClickThrough ? 0.76 : 1.0
        mode = .pill
        gOwnWindows.setEscActive(true)

        hideAllModeViews()
        pillRow?.isHidden = false
        meterContainer?.isHidden = true
        pillIcon?.isHidden = false

        let sym: String
        let tint: NSColor
        switch upper {
        case "TRANSCRIBING":
            sym = "waveform"
            tint = NSColor(srgbRed: 0.22, green: 0.74, blue: 0.97, alpha: 1.0)
        case "ACTING":
            sym = "cursorarrow.click.2"
            tint = NSColor(srgbRed: 0.96, green: 0.62, blue: 0.04, alpha: 1.0)
        default:
            sym = "sparkles"
            tint = NSColor(srgbRed: 0.22, green: 0.74, blue: 0.97, alpha: 1.0)
        }
        pillIcon?.image = NSImage(systemSymbolName: sym, accessibilityDescription: state)
        pillIcon?.contentTintColor = tint

        let labelText = chip.isEmpty ? (upper == "TRANSCRIBING" ? "Transcribing…" : "Thinking…") : chip
        pillLabel?.stringValue = labelText

        let textW = ceil((labelText as NSString).size(withAttributes: [.font: pillLabel?.font ?? NSFont.systemFont(ofSize: 13)]).width)
        let w = min(380.0, max(168.0, textW + 56.0))
        let h: CGFloat = 38.0
        applyPanelSize(width: w, height: h)
        pillRow?.frame = NSRect(x: 0, y: 0, width: w, height: h)
        pillIcon?.frame = NSRect(x: 13, y: 10, width: 18, height: 18)
        pillLabel?.frame = NSRect(x: 38, y: 10, width: w - 50, height: 18)
        p.orderFrontRegardless()
        updateOwnWindowsGeometry()
    }

    func showToast(_ text: String, icon: String = "checkmark.circle.fill", isError: Bool = false, duration: Double = 2.8) {
        cancelTimers()
        if mode == .confirming { return }
        let p = ensurePanel()
        p.allowKeyFocus = false
        isActingClickThrough = false
        p.ignoresMouseEvents = false
        p.alphaValue = 1.0
        isStreaming = false
        isPinned = false
        mode = .toast
        gOwnWindows.setEscActive(false)

        hideAllModeViews()
        pillRow?.isHidden = false
        meterContainer?.isHidden = true
        pillIcon?.isHidden = false
        pillIcon?.image = NSImage(systemSymbolName: isError ? "exclamationmark.triangle.fill" : icon, accessibilityDescription: "Status")
        pillIcon?.contentTintColor = isError
            ? NSColor(srgbRed: 0.94, green: 0.27, blue: 0.27, alpha: 1.0)
            : NSColor(srgbRed: 0.13, green: 0.77, blue: 0.37, alpha: 1.0)

        let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
        pillLabel?.stringValue = clean
        let textW = ceil((clean as NSString).size(withAttributes: [.font: pillLabel?.font ?? NSFont.systemFont(ofSize: 13)]).width)
        let w = min(380.0, max(168.0, textW + 56.0))
        let h: CGFloat = 38.0
        applyPanelSize(width: w, height: h)
        pillRow?.frame = NSRect(x: 0, y: 0, width: w, height: h)
        pillIcon?.frame = NSRect(x: 13, y: 10, width: 18, height: 18)
        pillLabel?.frame = NSRect(x: 38, y: 10, width: w - 50, height: 18)
        p.orderFrontRegardless()
        updateOwnWindowsGeometry()

        scheduleAutoFade(after: duration)
    }

    /// 30Hz coalesced streaming answer card update.
    func updateStreamingCard(text: String, chip: String = "") {
        pendingStreamText = text
        pendingStreamChip = chip
        isStreaming = true
        if streamFlushTimer == nil {
            flushStreamNow()
            streamFlushTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 30.0, repeats: true) { [weak self] _ in
                Task { @MainActor [weak self] in
                    self?.flushStreamNow()
                }
            }
        }
    }

    private func flushStreamNow() {
        guard let text = pendingStreamText else {
            if !isStreaming {
                streamFlushTimer?.invalidate()
                streamFlushTimer = nil
            }
            return
        }
        let chip = pendingStreamChip ?? ""
        pendingStreamText = nil
        renderCard(text: text, subtitle: chip.isEmpty ? "Lasta" : chip, streaming: true)
    }

    func finishCard(text: String, tier: String = "card", subtitle: String = "Lasta") {
        streamFlushTimer?.invalidate()
        streamFlushTimer = nil
        pendingStreamText = nil
        isStreaming = false
        gOwnWindows.setEscActive(false)

        let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if clean.isEmpty {
            hide()
            return
        }
        lastNonEmptyReply = clean

        if tier == "toast" && clean.count <= 68 && !clean.contains("\n") && !clean.contains("```") {
            showToast(clean)
            return
        }

        renderCard(text: clean, subtitle: subtitle, streaming: false)
        if !isPinned {
            let words = Double(clean.split(whereSeparator: \.isWhitespace).count)
            let secs = min(45.0, max(16.0, 12.0 + words * 0.40))
            scheduleAutoFade(after: secs)
        }
    }

    func showLastReply() {
        guard !lastNonEmptyReply.isEmpty else {
            showToast("No previous reply yet", icon: "info.circle.fill", duration: 1.5)
            return
        }
        isPinned = true
        renderCard(text: lastNonEmptyReply, subtitle: "Last Reply", streaming: false)
    }

    private func renderCard(text: String, subtitle: String, streaming: Bool) {
        if mode == .confirming { return }
        let p = ensurePanel()
        let wasCard = (mode == .card)
        if !wasCard {
            monotonicHeight = 0
            isPinned = false
            userDragged = false
        }
        p.allowKeyFocus = false
        isActingClickThrough = false
        p.ignoresMouseEvents = false
        p.alphaValue = 1.0
        mode = .card
        gOwnWindows.setEscActive(streaming)
        currentRawText = text

        hideAllModeViews()
        cardHeader?.isHidden = false
        cardScroll?.isHidden = false
        cardTitleLabel?.stringValue = subtitle
        copyBtn?.setVisualStyle("subtle", title: "Copy", symbol: "doc.on.doc")
        pinBtn?.setVisualStyle(isPinned ? "active" : "subtle", title: "", symbol: isPinned ? "pin.fill" : "pin")

        let cardW: CGFloat = 400.0
        let padX: CGFloat = 14.0
        let textW = cardW - padX * 2
        let attr = MicroMarkdown.render(text)
        cardTextView?.textStorage?.setAttributedString(attr)

        let measured = attr.boundingRect(
            with: CGSize(width: textW, height: 8000),
            options: [.usesLineFragmentOrigin, .usesFontLeading]
        )
        let scrH = anchorScreen().visibleFrame.height
        let maxCardH = min(420.0, floor(scrH * 0.48))
        let headerH: CGFloat = 34.0
        let bottomPad: CGFloat = 14.0
        let bodyH = max(24.0, ceil(measured.height) + 10.0)
        var totalH = min(maxCardH, headerH + bodyH + bottomPad)
        if streaming {
            monotonicHeight = max(monotonicHeight, totalH)
            totalH = min(maxCardH, monotonicHeight)
        }

        applyPanelSize(width: cardW, height: totalH)

        cardHeader?.frame = NSRect(x: 0, y: 0, width: cardW, height: headerH)
        cardTitleLabel?.frame = NSRect(x: 14, y: 10, width: 170, height: 16)
        closeBtn?.frame = NSRect(x: cardW - 34, y: 6, width: 24, height: 22)
        pinBtn?.frame = NSRect(x: cardW - 62, y: 6, width: 24, height: 22)
        insertBtn?.frame = NSRect(x: cardW - 124, y: 6, width: 58, height: 22)
        copyBtn?.frame = NSRect(x: cardW - 184, y: 6, width: 56, height: 22)

        let scrollH = max(24.0, totalH - headerH - bottomPad)
        cardScroll?.frame = NSRect(x: padX, y: headerH + 2, width: textW, height: scrollH)
        cardTextView?.frame = NSRect(x: 0, y: 0, width: textW, height: max(scrollH, bodyH))
        if streaming {
            cardTextView?.scrollToEndOfDocument(nil)
        }

        p.orderFrontRegardless()
        updateOwnWindowsGeometry()
    }

    // MARK: - Fail-Closed Untruncated Confirmation Card

    func showConfirmation(
        requestID: String,
        headline: String,
        reason: String,
        exactTarget: String,
        risk: String,
        targetRectCG: CGRect?
    ) {
        cancelTimers()
        if mode == .confirming, let oldID = confirmRequestID {
            resolveConfirm(approved: false, overrideID: oldID)
        }
        let p = ensurePanel()
        p.allowKeyFocus = false
        isActingClickThrough = false
        p.ignoresMouseEvents = false
        p.alphaValue = 1.0
        isStreaming = false
        isPinned = true
        mode = .confirming
        confirmRequestID = requestID
        confirmRemainingSec = 25
        confirmAllowReady = false
        gOwnWindows.setEscActive(true)
        gOwnWindows.setConfirming(true)

        let highRisk = (risk.lowercased() == "high")
        let accent = highRisk
            ? NSColor(srgbRed: 0.94, green: 0.27, blue: 0.27, alpha: 1.0)
            : NSColor(srgbRed: 0.96, green: 0.62, blue: 0.04, alpha: 1.0)

        hideAllModeViews()
        confirmHeader?.isHidden = false
        confirmReasonLabel?.isHidden = false
        confirmCmdScroll?.isHidden = false
        confirmFooter?.isHidden = false

        confirmTitleLabel?.stringValue = headline.isEmpty ? "Confirm Action" : headline
        confirmTitleLabel?.textColor = accent
        confirmCountdownLabel?.stringValue = "\(confirmRemainingSec)s"
        confirmReasonLabel?.stringValue = reason
        confirmCmdView?.string = exactTarget
        allowBtn?.setVisualStyle(highRisk ? "danger" : "primary", title: "Allow  ⌃⌥↩", symbol: "checkmark")
        allowBtn?.isEnabled = false // 300ms anti-misclick guard!

        let cardW: CGFloat = 420.0
        let padX: CGFloat = 14.0
        let innerW = cardW - padX * 2

        let reasonSz = (reason as NSString).boundingRect(
            with: CGSize(width: innerW, height: 100),
            options: [.usesLineFragmentOrigin, .usesFontLeading],
            attributes: [.font: confirmReasonLabel?.font ?? NSFont.systemFont(ofSize: 12.5)]
        )
        let reasonH = reason.isEmpty ? 0 : max(18.0, ceil(reasonSz.height) + 4)

        let cmdSz = (exactTarget as NSString).boundingRect(
            with: CGSize(width: innerW - 18, height: 2000),
            options: [.usesLineFragmentOrigin, .usesFontLeading],
            attributes: [.font: confirmCmdView?.font ?? NSFont.monospacedSystemFont(ofSize: 11.8, weight: .medium)]
        )
        let cmdBoxH = exactTarget.isEmpty ? 0 : min(168.0, max(38.0, ceil(cmdSz.height) + 16.0))

        let headerH: CGFloat = 34.0
        let footerH: CGFloat = 40.0
        var y: CGFloat = headerH
        confirmHeader?.frame = NSRect(x: 0, y: 0, width: cardW, height: headerH)
        confirmTitleLabel?.frame = NSRect(x: padX, y: 10, width: innerW - 44, height: 18)
        confirmCountdownLabel?.frame = NSRect(x: cardW - padX - 40, y: 11, width: 40, height: 16)

        if reasonH > 0 {
            confirmReasonLabel?.frame = NSRect(x: padX, y: y, width: innerW, height: reasonH)
            y += reasonH + 8
        } else {
            confirmReasonLabel?.isHidden = true
        }
        if cmdBoxH > 0 {
            confirmCmdScroll?.frame = NSRect(x: padX, y: y, width: innerW, height: cmdBoxH)
            confirmCmdView?.frame = NSRect(x: 0, y: 0, width: innerW, height: max(cmdBoxH, ceil(cmdSz.height) + 16))
            y += cmdBoxH + 10
        } else {
            confirmCmdScroll?.isHidden = true
        }
        confirmFooter?.frame = NSRect(x: 0, y: y, width: cardW, height: footerH)
        allowBtn?.frame = NSRect(x: cardW - padX - 116, y: 6, width: 116, height: 26)
        denyBtn?.frame = NSRect(x: cardW - padX - 116 - 98, y: 6, width: 90, height: 26)
        y += footerH + 6

        applyPanelSize(width: cardW, height: y, borderColor: accent.withAlphaComponent(0.75), borderWidth: 1.5)
        p.orderFrontRegardless()
        updateOwnWindowsGeometry()

        // Highlight target button on screen if this is a GUI click confirmation
        DrawManager.shared.showConfirmTarget(rectCG: targetRectCG, highRisk: highRisk)

        // 300ms anti-misclick guard before enabling [Allow] and temporary ⌃⌥↩ hotkey
        confirmGuardTimer = Timer.scheduledTimer(withTimeInterval: 0.30, repeats: false) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, self.mode == .confirming else { return }
                self.confirmAllowReady = true
                self.allowBtn?.isEnabled = true
                _ = CarbonHotKeyHub.shared.register(
                    id: self.kConfirmAllowHotkeyID,
                    keyCode: UInt32(kVK_Return),
                    modifiers: UInt32(controlKey | optionKey),
                    onPress: { [weak self] in self?.resolveConfirm(approved: true) }
                )
            }
        }
        _ = CarbonHotKeyHub.shared.register(
            id: kConfirmDenyHotkeyID,
            keyCode: UInt32(kVK_Escape),
            modifiers: UInt32(controlKey | optionKey),
            onPress: { [weak self] in self?.resolveConfirm(approved: false) }
        )

        // 25s fail-closed countdown (paused while hovering!)
        confirmTickTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, self.mode == .confirming else { return }
                if self.isHovered { return }
                self.confirmRemainingSec -= 1
                self.confirmCountdownLabel?.stringValue = "\(max(0, self.confirmRemainingSec))s"
                if self.confirmRemainingSec <= 0 {
                    self.resolveConfirm(approved: false)
                }
            }
        }
    }

    func resolveConfirm(approved: Bool, overrideID: String? = nil) {
        let reqID = overrideID ?? confirmRequestID
        confirmRequestID = nil
        confirmAllowReady = false
        confirmTickTimer?.invalidate(); confirmTickTimer = nil
        confirmGuardTimer?.invalidate(); confirmGuardTimer = nil
        CarbonHotKeyHub.shared.unregister(id: kConfirmAllowHotkeyID)
        CarbonHotKeyHub.shared.unregister(id: kConfirmDenyHotkeyID)
        DrawManager.shared.showConfirmTarget(rectCG: nil, highRisk: false)
        gOwnWindows.setConfirming(false)

        if mode == .confirming {
            mode = .hidden
            hide()
        }
        if let rid = reqID {
            gOut.write([
                "event": "hud_action",
                "action": "confirm_result",
                "request_id": rid,
                "approved": approved
            ])
        }
    }

    // MARK: - Quick-Type Bar (⌥Space Tap)

    func showQuickType(placeholder: String? = nil) {
        cancelTimers()
        if mode == .confirming { return }
        // Snapshot the frontmost user app BEFORE we transiently activate for typing!
        let front = NSWorkspace.shared.frontmostApplication
        if front?.processIdentifier != ProcessInfo.processInfo.processIdentifier {
            previousFrontApp = front
        }
        let p = ensurePanel()
        p.allowKeyFocus = true
        isActingClickThrough = false
        p.ignoresMouseEvents = false
        p.alphaValue = 1.0
        mode = .quickType
        historyCursor = promptHistory.count
        gOwnWindows.setEscActive(true)

        hideAllModeViews()
        quickBox?.isHidden = false
        quickField?.stringValue = ""
        quickField?.placeholderString = placeholder ?? "Ask Lasta anything…"

        let w: CGFloat = 420.0
        let h: CGFloat = 48.0
        applyPanelSize(width: w, height: h, borderColor: NSColor(srgbRed: 0.22, green: 0.74, blue: 0.97, alpha: 0.55), borderWidth: 1.0)
        quickBox?.frame = NSRect(x: 0, y: 0, width: w, height: h)
        quickField?.frame = NSRect(x: 14, y: 12, width: w - 104, height: 24)
        quickHintLabel?.frame = NSRect(x: w - 86, y: 16, width: 74, height: 16)

        NSApp.activate(ignoringOtherApps: true)
        p.makeKeyAndOrderFront(nil)
        p.makeFirstResponder(quickField)
        updateOwnWindowsGeometry()
    }

    private func closeQuickType(restoreApp: Bool) {
        guard mode == .quickType else { return }
        panel?.allowKeyFocus = false
        let prev = previousFrontApp
        previousFrontApp = nil
        hide()
        if restoreApp, let app = prev {
            app.activate(options: [])
        }
    }

    func control(_ control: NSControl, textView: NSTextView, doCommandBy commandSelector: Selector) -> Bool {
        if commandSelector == #selector(NSResponder.insertNewline(_:)) {
            let text = (quickField?.stringValue ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            closeQuickType(restoreApp: true)
            if !text.isEmpty {
                recordPromptHistory(text)
                showWorking(state: "THINKING", chip: "Thinking…")
                gOut.write([
                    "event": "hud_action",
                    "action": "prompt_submit",
                    "text": text
                ])
            }
            return true
        }
        if commandSelector == #selector(NSResponder.cancelOperation(_:)) {
            closeQuickType(restoreApp: true)
            return true
        }
        if commandSelector == #selector(NSResponder.moveUp(_:)) {
            guard !promptHistory.isEmpty else { return true }
            historyCursor = max(0, historyCursor - 1)
            quickField?.stringValue = promptHistory[historyCursor]
            quickField?.currentEditor()?.moveToEndOfLine(nil)
            return true
        }
        if commandSelector == #selector(NSResponder.moveDown(_:)) {
            guard !promptHistory.isEmpty else { return true }
            historyCursor = min(promptHistory.count, historyCursor + 1)
            quickField?.stringValue = historyCursor < promptHistory.count ? promptHistory[historyCursor] : ""
            quickField?.currentEditor()?.moveToEndOfLine(nil)
            return true
        }
        return false
    }

    // MARK: - Hide / Cancel / Hover / Buttons

    func hide() {
        cancelTimers()
        if mode == .confirming {
            resolveConfirm(approved: false)
            return
        }
        isStreaming = false
        isActingClickThrough = false
        panel?.allowKeyFocus = false
        panel?.ignoresMouseEvents = false
        panel?.orderOut(nil)
        mode = .hidden
        gOwnWindows.setEscActive(false)
        gOwnWindows.setInteractiveHudFrame(nil)
    }

    func handleSmartEscape() {
        if mode == .confirming {
            resolveConfirm(approved: false)
            return
        }
        if mode == .quickType {
            closeQuickType(restoreApp: true)
            return
        }
        if isStreaming || mode == .pill {
            hide()
            gOut.write(["event": "hud_action", "action": "stop"])
        }
    }

    private func handleHoverChanged(_ hovering: Bool) {
        isHovered = hovering
        if hovering {
            cancelFadeTimer()
        } else if mode == .toast {
            scheduleAutoFade(after: 2.0)
        } else if mode == .card && !isPinned && !isStreaming {
            scheduleAutoFade(after: 10.0)
        }
    }

    private func setPinned(_ pinned: Bool) {
        isPinned = pinned
        pinBtn?.setVisualStyle(pinned ? "active" : "subtle", title: "", symbol: pinned ? "pin.fill" : "pin")
        if pinned { cancelFadeTimer() }
    }

    private func scheduleAutoFade(after seconds: Double) {
        cancelFadeTimer()
        fadeTimer = Timer.scheduledTimer(withTimeInterval: seconds, repeats: false) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, !self.isHovered, !self.isPinned, !self.isStreaming, self.mode != .confirming else { return }
                self.hide()
            }
        }
    }

    private func cancelFadeTimer() {
        fadeTimer?.invalidate()
        fadeTimer = nil
    }

    private func cancelTimers() {
        cancelFadeTimer()
        streamFlushTimer?.invalidate(); streamFlushTimer = nil
        confirmTickTimer?.invalidate(); confirmTickTimer = nil
        confirmGuardTimer?.invalidate(); confirmGuardTimer = nil
    }

    // MARK: - Button & Link Actions

    @objc private func onCopyClicked() {
        guard !currentRawText.isEmpty else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(currentRawText, forType: .string)
        copyBtn?.setVisualStyle("active", title: "Copied", symbol: "checkmark")
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) { [weak self] in
            self?.copyBtn?.setVisualStyle("subtle", title: "Copy", symbol: "doc.on.doc")
        }
    }

    @objc private func onInsertClicked() {
        let text = currentRawText
        guard !text.isEmpty else { return }
        hide()
        DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.03) {
            _ = pasteLongTextSafely(text)
        }
    }

    @objc private func onPinClicked() {
        setPinned(!isPinned)
        if !isPinned && !isStreaming {
            scheduleAutoFade(after: 6.0)
        }
    }

    @objc private func onCloseClicked() {
        isPinned = false
        hide()
        gOut.write(["event": "hud_action", "action": "dismiss"])
    }

    @objc private func onAllowClicked() {
        guard confirmAllowReady else { return }
        resolveConfirm(approved: true)
    }

    @objc private func onDenyClicked() {
        resolveConfirm(approved: false)
    }

    func textView(_ textView: NSTextView, clickedOnLink link: Any, at charIndex: Int) -> Bool {
        if let url = link as? URL, url.scheme == "lasta-path" {
            let path = url.path
            if FileManager.default.fileExists(atPath: path) {
                NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
                return true
            }
        }
        // Never allow arbitrary URLs from LLM output to open in one click!
        return true
    }

    @objc private func onCardScrolled() {
        if mode == .card && !isStreaming && !isPinned {
            if let clip = cardScroll?.contentView, clip.bounds.origin.y > 4.0 {
                setPinned(true)
            }
        }
    }

    func textViewDidChangeSelection(_ notification: Notification) {
        if mode == .card, let tv = cardTextView, tv.selectedRange().length > 0 {
            setPinned(true)
        }
    }
}
