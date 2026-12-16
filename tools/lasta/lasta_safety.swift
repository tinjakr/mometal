// Local Lasta — Hardened Allowlist-First Safety Gate (100% Parity with safety.py)
//
// Design principles:
//   1. `shell` uses a STRICT read-only allowlist for auto-execution plus a hard secret-path/
//      Keychain/cookie deny rule. Every write, delete, script, redirect, command substitution,
//      or network action requires explicit user confirmation.
//   2. GUI clicks, Return/Space/submit hotkeys, and `open_url` check live OS truth
//      (AX point inspection / front dialog sheet / URL scheme allowlist).
//   3. Word-boundary regexes avoid false positives on harmless UI labels like
//      "Preset", "Format", or "Battery charge".
//   4. Structural per-turn `taintedByAudio` escalation forces explicit confirmation for ALL
//      side-effecting tools after reading untrusted system audio.

import Foundation

struct SafetyDecision: Sendable, Equatable {
    let allowed: Bool
    let requireConfirm: Bool
    let hardBlock: Bool
    let reason: String
    let promptSummary: String
    let risk: String // "medium" | "high"
    let exactTarget: String

    init(
        allowed: Bool,
        requireConfirm: Bool = false,
        hardBlock: Bool = false,
        reason: String = "",
        promptSummary: String = "",
        risk: String = "medium",
        exactTarget: String = ""
    ) {
        self.allowed = allowed
        self.requireConfirm = requireConfirm
        self.hardBlock = hardBlock
        self.reason = reason
        self.promptSummary = promptSummary
        self.risk = risk
        self.exactTarget = exactTarget
    }
}

struct ConfirmRequest: Sendable, Equatable {
    let requestID: String
    let tool: String
    let risk: String // "medium" | "high"
    let headline: String
    let reason: String
    let exactTarget: String // NEVER truncated!
    let promptSummary: String
    let targetRect: [Double]?
}

// MARK: - Hard-Blocked Secret Patterns & Shell Syntax Rules

private let kSecretPatterns: [LastaRegex] = [
    LastaRegex(#"(?:^|[/\s"'=~])(?:\.ssh|\.aws|\.gnupg|\.kube|\.netrc|id_rsa|id_ed25519)\b"#, options: [.caseInsensitive]),
    LastaRegex(#"(?:^|[/\s"'=])\.env(?:\.local|\.prod|\.production)?(?:\b|$)"#, options: [.caseInsensitive]),
    LastaRegex(#"\bsecurity\s+(?:find-generic-password|find-internet-password|dump-keychain|export)\b"#, options: [.caseInsensitive]),
    LastaRegex(#"(?:Keychains|Login(?:\\?\s+)Data|Cookies(?:\.binarycookies)?|Local(?:\\?\s+)State|key4\.db|logins\.json)"#, options: [.caseInsensitive]),
    LastaRegex(#"/etc/shadow\b"#, options: [.caseInsensitive]),
]

private let kBenignStderrRe = LastaRegex(#"\b2\s*>\s*(?:/dev/null|&1)\b"#)
private let kBenignGitRefRe = LastaRegex(#"@\{[a-zA-Z0-9._-]+\}"#)

/// Quote-aware check for shell redirects, subshells, brace expansion, backgrounding, or command substitution.
/// - Outside quotes: forbids `$(`, `` ` ``, `\n`, `>`, `<`, `(`, `)`, `{`, `}`, single `&`.
/// - Inside double quotes `"..."`: forbids `$(`, `` ` ``, `\n` (zsh expands those inside `"`), while allowing literal regex metacharacters like `(...)` or `{1,3}`.
/// - Inside single quotes `'...'`: forbids `\n` only.
/// - Unbalanced quotes or trailing escape fail closed (`true`).
func hasForbiddenShellSyntax(_ cmd: String) -> Bool {
    let chars = Array(cmd)
    let n = chars.count
    var inSQ = false
    var inDQ = false
    var esc = false
    var i = 0

    while i < n {
        let ch = chars[i]
        if ch == "\n" || ch == "\r" { return true }
        if esc {
            esc = false
            i += 1
            continue
        }
        if inSQ {
            if ch == "'" { inSQ = false }
            i += 1
            continue
        }
        if inDQ {
            if ch == "\\" {
                esc = true
            } else if ch == "\"" {
                inDQ = false
            } else if ch == "`" {
                return true
            } else if ch == "$" && i + 1 < n && chars[i + 1] == "(" {
                return true
            }
            i += 1
            continue
        }
        // Unquoted context
        if ch == "\\" {
            esc = true
        } else if ch == "'" {
            inSQ = true
        } else if ch == "\"" {
            inDQ = true
        } else if ch == "`" || ch == ">" || ch == "<" || ch == "(" || ch == ")" || ch == "{" || ch == "}" {
            return true
        } else if ch == "$" && i + 1 < n && chars[i + 1] == "(" {
            return true
        } else if ch == "&" {
            if i + 1 < n && chars[i + 1] == "&" {
                i += 2
                continue
            }
            return true
        }
        i += 1
    }
    return inSQ || inDQ || esc
}

private let kOsascriptUiRe = LastaRegex(
    #"\bosascript\b.*(?:\btell\s+app(?:lication)?\b|\bsystem\s+events\b|\bkeystroke\b|\bkey\s+code\b|\bmenu\s+bar\b|\baxfullscreen\b|\btab\s+group\b|\bfront\s+window\b|\bminiaturized\b|\bapplication\s+process\b|\bapplication\s*\()"#,
    options: [.caseInsensitive, .dotMatchesLineSeparators]
)

private let kReadonlyBins: Set<String> = [
    "ls", "cat", "head", "tail", "wc", "rg", "grep", "egrep", "fgrep",
    "stat", "du", "df", "ps", "pgrep", "lsof", "vm_stat", "pwd", "date", "cal",
    "which", "file", "tree", "mdfind", "mdls", "diff", "comm", "readlink",
    "sort", "uniq", "cut", "tr", "basename", "dirname", "realpath",
    "uname", "uptime", "whoami", "id", "sw_vers", "echo", "printf",
    "nl", "column", "fold", "shasum", "md5", "cksum", "true", "cd",
]

private let kOpenUnsafeExtensions: Set<String> = [
    "sh", "bash", "zsh", "csh", "ksh", "fish", "command", "tool",
    "app", "pkg", "mpkg", "dmg", "iso", "img", "sparseimage", "sparsebundle",
    "scpt", "scptd", "applescript", "workflow", "action", "osax",
    "py", "pyc", "rb", "pl", "php", "js", "mjs", "cjs", "ts", "jar", "jnlp",
    "exe", "msi", "bat", "cmd", "vbs", "ps1", "macho", "bin", "run", "out",
    "dylib", "so", "bundle", "framework", "kext", "prefpane", "saver", "plugin",
    "mobileconfig", "provisionprofile", "cer", "crt", "pem", "p12", "key",
    "webloc", "inetloc", "terminal", "url", "lnk", "alias",
]

private let kOpenSafeExtensionlessNames: Set<String> = [
    "readme", "license", "licence", "changelog", "changes", "notice", "authors", "todo", "notes",
]

private let kBrewReadonlySubcmds: Set<String> = [
    "list", "info", "search", "--prefix", "--version", "outdated", "deps", "leaves",
]

private let kDefaultsReadonlySubcmds: Set<String> = [
    "read", "read-type", "domains", "find",
]

private let kSedReadonlyPrintRe = LastaRegex(#"^[0-9]+(?:,[0-9$]+)?p$"#)

private let kFindUnsafeFlags: Set<String> = [
    "-delete", "-exec", "-execdir", "-ok", "-okdir", "-fls", "-fprint", "-fprint0", "-fprintf",
]

private let kGitReadonlySubcmds: Set<String> = [
    "status", "log", "diff", "show", "branch", "rev-parse", "rev-list", "remote",
    "tag", "ls-files", "shortlog", "describe", "blame",
]

private let kGitMutatingFlags: Set<String> = [
    "-d", "-D", "-m", "-M", "-f", "--delete", "--force", "--move", "add", "remove", "rm", "set-url", "rename",
]

private let kHighRiskShellRe = LastaRegex(
    #"(?:^|[;&|\s])(?:rm|rmdir|sudo|dd|mkfs|diskutil|chmod|chown|kill|killall|pkill|curl|wget|ssh|scp|rsync|osascript|python|python3|perl|ruby|node|sh|bash|zsh|git\s+(?:push|reset|clean|checkout|branch\s+-D)|launchctl)\b"#,
    options: [.caseInsensitive]
)

// MARK: - Word-Boundary GUI Safety Patterns

private let kDestructiveUIRe = LastaRegex(
    #"\b(?:delete|remove\s+permanently|erase|destroy|uninstall|empty\s+trash|shut\s*down|restart|log\s*out|sign\s*out|purchase|buy\s+now|place\s+order|confirm\s+order|checkout|pay\s+now|wire\s+transfer|transfer\s+funds|factory\s+reset|reset\s+all|overwrite|replace\s+all)\b"#,
    options: [.caseInsensitive]
)

private let kDialogRiskRe = LastaRegex(
    #"\b(?:delete|permanently|cannot\s+be\s+undone|erase|empty\s+trash|uninstall|format\s+disk|overwrite|replace\s+existing|quit\s+without\s+saving|discard\s+changes|purchase|pay\s+\$?\d|transfer|send\s+message|send\s+email)\b"#,
    options: [.caseInsensitive]
)

private let kSendButtonRe = LastaRegex(#"^(?:send|post|publish|submit\s+order|tweet|reply\s+all)$"#, options: [.caseInsensitive])

private let kMessagingApps: Set<String> = [
    "mail", "messages", "slack", "discord", "telegram", "whatsapp",
    "microsoft outlook", "spark", "mimestream", "superhuman",
]

private let kBrowserApps: Set<String> = [
    "safari", "google chrome", "chromium", "arc", "firefox", "brave browser", "zen", "orion",
]

private let kTerminalApps: Set<String> = [
    "ghostty", "terminal", "iterm2", "warp", "alacritty", "kitty", "wezterm",
]

private let kAllowedUrlSchemes: Set<String> = ["http", "https"]

private let kAudioTaintSafeTools: Set<String> = ["see_screen", "hear_audio", "annotate", "wait", "live_audio", "media", "scroll"]

// MARK: - POSIX shlex-Equivalent Tokenizer & Pipeline Splitter

private func checkSecretAccess(_ text: String) -> String? {
    for pat in kSecretPatterns {
        if pat.matches(text) {
            return "Blocked sensitive credential/secret access (\(String(pat.pattern.prefix(40))))"
        }
    }
    return nil
}

/// Split a shell command on `|`, `||`, `&&`, `;` outside quotes; returns nil on unbalanced quotes.
private func splitStagesOutsideQuotes(_ cmd: String) -> [String]? {
    let chars = Array(cmd)
    let n = chars.count
    var parts: [String] = []
    var cur: [Character] = []
    var inSQ = false
    var inDQ = false
    var esc = false
    var i = 0

    while i < n {
        let ch = chars[i]
        if esc {
            cur.append(ch)
            esc = false
        } else if ch == "\\" && !inSQ {
            cur.append(ch)
            esc = true
        } else if ch == "'" && !inDQ {
            inSQ.toggle()
            cur.append(ch)
        } else if ch == "\"" && !inSQ {
            inDQ.toggle()
            cur.append(ch)
        } else if !inSQ && !inDQ && (ch == "|" || ch == ";") {
            let seg = String(cur).trimmingCharacters(in: .whitespacesAndNewlines)
            if !seg.isEmpty { parts.append(seg) }
            cur.removeAll(keepingCapacity: true)
            if ch == "|" && i + 1 < n && chars[i + 1] == "|" {
                i += 1
            }
        } else if !inSQ && !inDQ && ch == "&" && i + 1 < n && chars[i + 1] == "&" {
            let seg = String(cur).trimmingCharacters(in: .whitespacesAndNewlines)
            if !seg.isEmpty { parts.append(seg) }
            cur.removeAll(keepingCapacity: true)
            i += 1
        } else {
            cur.append(ch)
        }
        i += 1
    }

    if inSQ || inDQ || esc {
        return nil
    }
    let tail = String(cur).trimmingCharacters(in: .whitespacesAndNewlines)
    if !tail.isEmpty { parts.append(tail) }
    return parts.isEmpty ? nil : parts
}

/// POSIX shell word splitter matching Python `shlex.split(..., posix=True)`. Returns nil on syntax error.
func shlexSplit(_ input: String) -> [String]? {
    var tokens: [String] = []
    var cur = ""
    var hasToken = false
    var inSQ = false
    var inDQ = false
    var esc = false

    for ch in input {
        if esc {
            if inDQ && ch != "\"" && ch != "\\" && ch != "$" && ch != "`" && ch != "\n" {
                cur.append("\\")
            }
            cur.append(ch)
            hasToken = true
            esc = false
            continue
        }
        if inSQ {
            if ch == "'" {
                inSQ = false
            } else {
                cur.append(ch)
            }
            hasToken = true
            continue
        }
        if inDQ {
            if ch == "\"" {
                inDQ = false
            } else if ch == "\\" {
                esc = true
            } else {
                cur.append(ch)
            }
            hasToken = true
            continue
        }
        if ch == "\\" {
            esc = true
            hasToken = true
        } else if ch == "'" {
            inSQ = true
            hasToken = true
        } else if ch == "\"" {
            inDQ = true
            hasToken = true
        } else if ch == " " || ch == "\t" || ch == "\n" || ch == "\r" {
            if hasToken {
                tokens.append(cur)
                cur = ""
                hasToken = false
            }
        } else {
            cur.append(ch)
            hasToken = true
        }
    }
    if inSQ || inDQ || esc {
        return nil
    }
    if hasToken {
        tokens.append(cur)
    }
    return tokens
}

private func isSafeOpenTarget(_ rawPath: String) -> Bool {
    if let colon = rawPath.firstIndex(of: ":") {
        let scheme = String(rawPath[..<colon]).lowercased()
        if kAllowedUrlSchemes.contains(scheme) && rawPath.lowercased().hasPrefix("\(scheme)://") {
            return true
        }
        return false
    }
    let expanded = (rawPath as NSString).expandingTildeInPath
    var isDir: ObjCBool = false
    guard FileManager.default.fileExists(atPath: expanded, isDirectory: &isDir) else {
        return false
    }
    let resolved = URL(fileURLWithPath: expanded).resolvingSymlinksInPath().path
    if checkSecretAccess(expanded) != nil || checkSecretAccess(resolved) != nil {
        return false
    }
    let ext = (resolved as NSString).pathExtension.lowercased()
    if !ext.isEmpty && kOpenUnsafeExtensions.contains(ext) {
        return false
    }
    if isDir.boolValue {
        return true
    }
    if let attrs = try? FileManager.default.attributesOfItem(atPath: resolved),
       let perms = (attrs[.posixPermissions] as? NSNumber)?.intValue,
       (perms & 0o111) != 0 {
        return false
    }
    if ext.isEmpty {
        let base = (resolved as NSString).lastPathComponent.lowercased()
        return kOpenSafeExtensionlessNames.contains(base)
    }
    return true
}

private func isStageReadonly(_ stage: String) -> Bool {
    guard let tokens = shlexSplit(stage), !tokens.isEmpty else {
        return false
    }
    let cmd = (tokens[0] as NSString).lastPathComponent
    let args = Array(tokens.dropFirst())

    if kReadonlyBins.contains(cmd) {
        return true
    }

    if cmd == "hostname" {
        return args.allSatisfy { $0 == "-s" || $0 == "-f" }
    }

    if cmd == "sysctl" {
        return !args.isEmpty && args.allSatisfy { $0 != "-w" && !$0.contains("=") }
    }

    if cmd == "pmset" {
        return args.first == "-g"
    }

    if cmd == "diskutil" {
        guard let sub = args.first?.lowercased() else { return false }
        if sub == "list" || sub == "info" { return true }
        if sub == "apfs", args.count >= 2, args[1].lowercased() == "list" { return true }
        return false
    }

    if cmd == "defaults" {
        guard let sub = args.first?.lowercased() else { return false }
        return kDefaultsReadonlySubcmds.contains(sub)
    }

    if cmd == "brew" {
        guard let sub = args.first?.lowercased() else { return false }
        return kBrewReadonlySubcmds.contains(sub)
    }

    if cmd == "top" {
        return args.contains("-l")
    }

    if cmd == "find" {
        return !args.contains(where: { kFindUnsafeFlags.contains($0) })
    }

    if cmd == "git" {
        var i = 0
        while i < args.count {
            let a = args[i]
            if a == "-C" || a == "--git-dir" || a == "--work-tree" {
                i += 2
            } else if a.hasPrefix("-") {
                i += 1
            } else {
                break
            }
        }
        guard i < args.count else { return false }
        let sub = args[i]
        let rest = Array(args.dropFirst(i + 1))
        if !kGitReadonlySubcmds.contains(sub) {
            return false
        }
        if (sub == "branch" || sub == "tag" || sub == "remote") && rest.contains(where: { kGitMutatingFlags.contains($0) }) {
            return false
        }
        return true
    }

    if cmd == "sed" {
        // Allow ONLY strictly read-only line-range print: `sed -n '1,60p' [file...]`
        guard args.count >= 2, args[0] == "-n", kSedReadonlyPrintRe.matches(args[1]) else {
            return false
        }
        return args.dropFirst(2).allSatisfy { !$0.hasPrefix("-") }
    }

    if cmd == "open" {
        // Allow safe non-executing forms:
        //   - `open <dir | non-executable doc | http(s) URL>`
        //   - `open -R <existing non-secret path>` (Reveal in Finder)
        //   - `open -a <AppName>` or `open -a <AppName> <safe target>`
        if args.count == 1, !args[0].hasPrefix("-") {
            return isSafeOpenTarget(args[0])
        }
        if args.count == 2 && args[0] == "-R" && !args[1].hasPrefix("-") {
            let expanded = (args[1] as NSString).expandingTildeInPath
            let resolved = URL(fileURLWithPath: expanded).resolvingSymlinksInPath().path
            return FileManager.default.fileExists(atPath: expanded)
                && checkSecretAccess(expanded) == nil
                && checkSecretAccess(resolved) == nil
        }
        if args.count >= 2 && args.count <= 3 && args[0] == "-a" && !args[1].hasPrefix("-") && !args[1].contains("/") {
            if args.count == 2 { return true }
            return !args[2].hasPrefix("-") && isSafeOpenTarget(args[2])
        }
        return false
    }

    return false
}

private func shellRiskLevel(_ cmd: String) -> String {
    (kHighRiskShellRe.matches(cmd) || cmd.contains(">")) ? "high" : "medium"
}

// MARK: - Public Safety Gate Functions

func evaluateShellSafety(_ command: String) -> SafetyDecision {
    let cmd = command.trimmingCharacters(in: .whitespacesAndNewlines)
    if cmd.isEmpty {
        return SafetyDecision(allowed: false, hardBlock: true, reason: "Empty shell command")
    }

    if let secretErr = checkSecretAccess(cmd) {
        return SafetyDecision(
            allowed: false,
            hardBlock: true,
            reason: secretErr,
            promptSummary: "Access to private keys, Keychain, or browser credentials is blocked.",
            risk: "high",
            exactTarget: cmd
        )
    }

    if kOsascriptUiRe.matches(cmd) {
        return SafetyDecision(
            allowed: false,
            hardBlock: true,
            reason: "Do not use osascript/AppleScript for app, window, tab, or UI control (triggers macOS Automation popups). Use native tools instead: `app` (`window_fullscreen`, `window_fill`, `window_close`, `window_minimize`, `window_focus`, `window_list`, `focus`, `open`), `hotkey` (`['ctrl','cmd','f']`, `['cmd','w']`, `['ctrl','tab']`, `['cmd','1']..['cmd','9']`), or `see_screen` + `click`.",
            promptSummary: "osascript GUI automation is disabled; use native app/hotkey/click tools.",
            risk: "medium",
            exactTarget: cmd
        )
    }

    let noStderr = kBenignStderrRe.replacing(cmd, with: "")
    let scrubbed = kBenignGitRefRe.replacing(noStderr, with: "GITREF")
    if hasForbiddenShellSyntax(scrubbed) {
        return SafetyDecision(
            allowed: false,
            requireConfirm: true,
            reason: "Command uses shell chaining, redirects, or substitution",
            promptSummary: "run shell command: \(String(cmd.prefix(80)))",
            risk: shellRiskLevel(cmd),
            exactTarget: cmd
        )
    }

    guard let stages = splitStagesOutsideQuotes(scrubbed), stages.allSatisfy({ isStageReadonly($0) }) else {
        return SafetyDecision(
            allowed: false,
            requireConfirm: true,
            reason: "Command is outside the read-only auto-run allowlist",
            promptSummary: "run shell command: \(String(cmd.prefix(80)))",
            risk: shellRiskLevel(cmd),
            exactTarget: cmd
        )
    }

    return SafetyDecision(allowed: true)
}

func evaluateToolSafety(
    toolName: String,
    args: [String: JSONValue],
    frontApp: String = "",
    pointInfo: [String: JSONValue]? = nil,
    dialogInfo: [String: JSONValue]? = nil,
    taintedByAudio: Bool = false
) -> SafetyDecision {
    let dec = evaluateToolSafetyInner(
        toolName: toolName,
        args: args,
        frontApp: frontApp,
        pointInfo: pointInfo,
        dialogInfo: dialogInfo
    )
    if !dec.allowed {
        return dec
    }
    if taintedByAudio && !kAudioTaintSafeTools.contains(toolName) {
        let targetStr: String
        if toolName == "shell" {
            targetStr = args["command"]?.stringValue ?? ""
        } else if toolName == "app" {
            let act = args["action"]?.stringValue ?? ""
            let tgt = args["url"]?.stringValue ?? args["target"]?.stringValue ?? ""
            targetStr = "\(act) \(tgt)".trimmingCharacters(in: .whitespaces)
        } else if toolName == "type_text" {
            targetStr = args["text"]?.stringValue ?? ""
        } else if toolName == "hotkey" {
            let ks = args["keys"]?.arrayValue?.compactMap { $0.stringValue } ?? []
            targetStr = ks.joined(separator: " + ")
        } else {
            targetStr = "\(toolName)(\(JSONValue.object(args).encodeString()))"
        }
        return SafetyDecision(
            allowed: false,
            requireConfirm: true,
            reason: "Action requested after reading untrusted system audio — verify you intended this.",
            promptSummary: "run \(toolName) after reading untrusted audio",
            risk: "medium",
            exactTarget: targetStr
        )
    }
    return dec
}

private func evaluateToolSafetyInner(
    toolName: String,
    args: [String: JSONValue],
    frontApp: String,
    pointInfo: [String: JSONValue]?,
    dialogInfo: [String: JSONValue]?
) -> SafetyDecision {
    let appLow = frontApp.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

    if toolName == "shell" {
        return evaluateShellSafety(args["command"]?.stringValue ?? "")
    }

    if toolName == "app" {
        let action = (args["action"]?.stringValue ?? "").lowercased()
        let target = args["target"]?.stringValue ?? ""
        let url = args["url"]?.stringValue ?? target
        // `quit` uses graceful NSRunningApplication.terminate() and `window_close` presses the
        // native close button, so macOS apps natively prompt before discarding unsaved work.
        if action == "open_url" {
            let scheme: String
            if let colon = url.firstIndex(of: ":") {
                scheme = String(url[..<colon]).lowercased()
            } else {
                scheme = ""
            }
            if !kAllowedUrlSchemes.contains(scheme) {
                return SafetyDecision(
                    allowed: false,
                    requireConfirm: true,
                    reason: "Non-HTTP URL scheme '\(scheme.isEmpty ? "unknown" : scheme)'",
                    promptSummary: "open URL \(String(url.prefix(60)))",
                    risk: "high",
                    exactTarget: url
                )
            }
        }
        return SafetyDecision(allowed: true)
    }

    if toolName == "click" {
        let pi = pointInfo ?? [:]
        let piApp = pi["app"]?.stringValue ?? ""
        let appDisp = !piApp.isEmpty ? piApp : (!frontApp.isEmpty ? frontApp : "active app")

        if pi["secure"]?.boolValue == true {
            return SafetyDecision(
                allowed: false,
                requireConfirm: true,
                reason: "Target is a password/secure field",
                promptSummary: "click a password field",
                risk: "high",
                exactTarget: "Secure field in \(appDisp)"
            )
        }
        let label = (pi["label"]?.stringValue ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let dialogCtx = (pi["dialog_context"]?.stringValue ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let targetApp = (!piApp.isEmpty ? piApp : frontApp).trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

        if !label.isEmpty && kDestructiveUIRe.matches(label) {
            return SafetyDecision(
                allowed: false,
                requireConfirm: true,
                reason: "Destructive UI button '\(label)'",
                promptSummary: "click '\(String(label.prefix(40)))'",
                risk: "high",
                exactTarget: "Click \"\(label)\" in \(appDisp)" + (dialogCtx.isEmpty ? "" : "\nDialog: \(dialogCtx)")
            )
        }
        if !label.isEmpty && kSendButtonRe.matches(label) && (kMessagingApps.contains(targetApp) || kBrowserApps.contains(targetApp)) {
            return SafetyDecision(
                allowed: false,
                requireConfirm: true,
                reason: "Sending/posting in \(targetApp.isEmpty ? "app" : targetApp)",
                promptSummary: "click '\(label)' in \(appDisp)",
                risk: "medium",
                exactTarget: "Click \"\(label)\" in \(appDisp)"
            )
        }
        if !dialogCtx.isEmpty && kDialogRiskRe.matches(dialogCtx) {
            return SafetyDecision(
                allowed: false,
                requireConfirm: true,
                reason: "Clicking inside risky dialog: \(String(dialogCtx.prefix(80)))",
                promptSummary: "confirm '\(label.isEmpty ? "dialog button" : label)'",
                risk: "high",
                exactTarget: "Click \"\(label.isEmpty ? "button" : label)\" in \(appDisp)\nDialog: \(dialogCtx)"
            )
        }
        return SafetyDecision(allowed: true)
    }

    if toolName == "type_text" {
        let text = args["text"]?.stringValue ?? ""
        let submit = args["submit"]?.boolValue ?? false
        if kTerminalApps.contains(appLow) {
            let sd = evaluateShellSafety(text)
            if !sd.allowed { return sd }
        }
        if submit {
            let ctx = dialogInfo?["dialog_context"]?.stringValue ?? ""
            if !ctx.isEmpty && kDialogRiskRe.matches(ctx) {
                return SafetyDecision(
                    allowed: false,
                    requireConfirm: true,
                    reason: "Submitting inside risky dialog: \(String(ctx.prefix(80)))",
                    promptSummary: "submit inside that confirmation dialog",
                    risk: "high",
                    exactTarget: "Type & submit: \(text)\nDialog: \(ctx)"
                )
            }
        }
        return SafetyDecision(allowed: true)
    }

    if toolName == "hotkey" {
        let keys = (args["keys"]?.arrayValue?.compactMap { $0.stringValue } ?? []).map { $0.lowercased() }
        let combo = keys.joined(separator: " + ")
        let hasSubmitKey = keys.contains(where: { $0 == "return" || $0 == "enter" || $0 == "space" })
        let hasMod = keys.contains(where: { $0 == "cmd" || $0 == "command" || $0 == "ctrl" || $0 == "control" || $0 == "opt" || $0 == "option" || $0 == "alt" })
        if hasSubmitKey && !hasMod {
            let ctx = dialogInfo?["dialog_context"]?.stringValue ?? ""
            if !ctx.isEmpty && kDialogRiskRe.matches(ctx) {
                return SafetyDecision(
                    allowed: false,
                    requireConfirm: true,
                    reason: "Confirming risky dialog via \(keys): \(String(ctx.prefix(80)))",
                    promptSummary: "confirm that dialog",
                    risk: "high",
                    exactTarget: "Press \(combo)\nDialog: \(ctx)"
                )
            }
        }
        return SafetyDecision(allowed: true)
    }

    return SafetyDecision(allowed: true)
}

// MARK: - Voice Confirmation & Stop Parsers (for Hands-Free Always-Listening)

private let kVoiceWordRe = LastaRegex(#"[a-z0-9']+"#, options: [.caseInsensitive])
private let kVoiceNoWordsRe = LastaRegex(#"\b(?:no|nope|nah|don't|dont|do not|cancel|stop|never ?mind|abort|ne|nemoj)\b"#, options: [.caseInsensitive])
private let kVoiceYesOnlyRe = LastaRegex(
    #"^(?:yes|yeah|yep|yup|sure|ok|okay|alright|go ahead|do it|please do|proceed|allow|approve|confirm|da|moze|može)(?:\s+(?:please|go ahead|do it|allow|yes|yeah))*$"#,
    options: [.caseInsensitive]
)
private let kVoiceStopRe = LastaRegex(
    #"^(?:(?:ok|okay|no|please|hey)\s)*(?:stop|wait|hold on|hang on|pause|quiet|be quiet|shut up|enough|that's enough|cancel|never ?mind|one (?:second|sec|moment)|just a (?:second|sec|moment)|stop talking|stop it|stop stop|wait wait)(?:\s(?:please|stop|wait|now|there|a second|a moment|it))*$"#,
    options: [.caseInsensitive]
)

private func voiceTokens(_ text: String) -> [String] {
    let low = text.lowercased()
    let ns = low as NSString
    return kVoiceWordRe.allMatches(low).map { ns.substring(with: $0.range) }
}

/// Safety-first confirmation parser: any negation ALWAYS wins -> "no".
func voiceApprovalAnswer(_ text: String) -> String {
    let s = voiceTokens(text).joined(separator: " ")
    if s.isEmpty { return "" }
    if kVoiceNoWordsRe.matches(s) { return "no" }
    if kVoiceYesOnlyRe.matches(s) { return "yes" }
    return ""
}

func isVoiceStopCommand(_ text: String) -> Bool {
    let s = voiceTokens(text).joined(separator: " ")
    return !s.isEmpty && kVoiceStopRe.matches(s)
}
