// Local Lasta — Unified Single-Conversation Async Agent Loop (100% Parity with agent.py)
//
// Design invariants:
//   - ONE append-only conversation, ONE [live] KV cache (zero split-brain triage,
//     zero fake `finish` tool, zero 4-frame compaction amnesia).
//   - Constant reasoning_effort="low" + zero-KV-invalidation adaptive max_thinking_tokens
//     (0/48/64/128) & temperature=0.0 on tool routing (stays on slots[0] [live]).
//   - Parallel TaskGroup execution for `[see_screen, hear_audio]` preserving tool_call order.
//   - Automatic rollover only at prompt_tokens >= 24,000 or mivf_ingests >= 48, plus HTTP 400
//     miframe:// ExpiredFrameError recovery.
//   - Clean barge-in history reconciliation (never leaves dangling tool_calls).

import Foundation

// MARK: - Adaptive System 1 / System 2 Thinking Budget (Zero-KV-Invalidation)

private let kSimpleConversationalExact: Set<String> = [
    "hi", "hey", "hello", "yo", "sup", "howdy", "morning",
    "good morning", "good afternoon", "good evening", "good night",
    "hi there", "hey there", "hello there",
    "hi lasta", "hey lasta", "hello lasta",
    "how are you", "how are you doing", "how's it going", "hows it going", "what's up", "whats up",
    "thanks", "thank you", "thx", "ty", "thanks a lot", "thanks so much", "thank you so much",
    "appreciate it", "much appreciated",
    "nice", "nice work", "nice job", "good job", "great job", "well done",
    "awesome", "perfect", "cool", "sweet", "great", "wonderful", "amazing", "cheers",
    "sounds good", "looks good", "all good",
    "okay", "ok", "k", "got it", "makes sense", "understood", "alright", "all right",
    "ok thanks", "okay thanks", "cool thanks", "great thanks", "nice thanks", "alright thanks",
    "got it thanks", "ok got it", "okay got it",
    "no problem", "never mind", "nevermind", "forget it",
    "that's all", "thats all", "nothing else", "all set",
    "you're welcome", "your welcome",
    "bye", "goodbye", "see ya", "see you", "later",
    "lol", "haha",
]

private let kNonConversationalWords: Set<String> = [
    // Deictic / contextual references (often require see_screen / hear_audio / shell)
    "this", "that", "these", "those", "it", "its", "here", "there", "where",
    "my", "our", "me", "mine", "now", "currently", "happening", "going",
    "he", "she", "they", "him", "her", "them", "someone", "guy", "speaker",
    // Action / tool verbs
    "open", "close", "quit", "launch", "start", "stop", "focus", "switch",
    "click", "tap", "press", "hit", "type", "write", "paste", "copy", "cut", "undo", "redo",
    "scroll", "drag", "swipe", "move", "resize", "minimize", "maximize", "fill",
    "zoom", "look", "see", "check", "inspect", "read", "view", "watch", "show",
    "point", "highlight", "circle", "annotate", "draw", "clear",
    "find", "search", "locate", "grep", "list", "count", "run", "execute",
    "build", "compile", "test", "install", "delete", "remove", "rename", "create", "make", "edit", "fix",
    "hear", "listen", "say", "saying", "said", "play", "pause", "resume", "skip",
    "next", "prev", "previous", "mute", "unmute", "turn", "set", "raise", "lower", "louder", "quieter",
    "transcribe", "translate", "caption", "captions", "subtitle", "subtitles", "live", "wait", "sleep",
    // OS / Screen / File / App / Audio nouns
    "screen", "display", "monitor", "desktop", "window", "windows", "tab", "tabs", "page", "site", "url", "link",
    "button", "icon", "menu", "bar", "box", "field", "input", "dialog", "popup", "notification", "notifications",
    "app", "apps", "application", "browser", "safari", "chrome", "arc", "firefox", "finder", "terminal", "ghostty", "iterm",
    "mail", "email", "notes", "slack", "discord", "messages", "calendar", "spotify", "music", "youtube",
    "video", "audio", "song", "track", "podcast", "volume", "mic", "microphone",
    "file", "files", "folder", "folders", "dir", "directory", "path", "project", "projects", "repo", "repository",
    "git", "branch", "commit", "diff", "status", "log", "logs", "error", "errors", "bug", "code", "script", "command", "shell",
    "mac", "macos", "computer", "laptop", "system", "cpu", "gpu", "ram", "memory", "disk", "storage",
    "battery", "wifi", "network", "ip", "port", "process", "processes", "running",
    "downloads", "documents", "clipboard", "time", "date", "weather",
]

private let kNonConversationalSubstrings: [String] = [
    "~", "/", "\\", ".py", ".swift", ".md", ".json", ".txt", ".sh", ".cpp", ".h", ".ts", ".js", ".yml", ".yaml", "http", "www.", "()",
]

private let kSimplePostActionTools: Set<String> = [
    "media", "app", "scroll", "hotkey", "type_text", "annotate", "live_audio", "wait", "click", "drag",
]

/// Conservative System-1 detector for short pure-conversational acks/greetings or zero-tool questions.
/// Never triggers on action/file/screen/audio/deictic queries so tool routing is never degraded.
func isSimpleConversationalTurn(_ userText: String) -> Bool {
    let raw = userText.trimmingCharacters(in: .whitespacesAndNewlines)
    if raw.isEmpty { return false }
    let lower = raw.lowercased()

    // Normalize for exact pleasantry/ack lookup
    let trailingPunct = CharacterSet(charactersIn: ".!?…,;:")
    let stripped = lower.trimmingCharacters(in: trailingPunct)
    let norm = stripped
        .replacingOccurrences(of: ",", with: " ")
        .split(whereSeparator: { $0.isWhitespace })
        .joined(separator: " ")

    if kSimpleConversationalExact.contains(norm) {
        return true
    }
    if norm.hasSuffix(" lasta") {
        let base = String(norm.dropLast(" lasta".count)).trimmingCharacters(in: .whitespaces)
        if kSimpleConversationalExact.contains(base) {
            return true
        }
    }

    // Very conservative short pure-conversational follow-up question check
    guard raw.hasSuffix("?"), raw.count <= 64 else { return false }
    for sub in kNonConversationalSubstrings {
        if lower.contains(sub) { return false }
    }
    let words = lower.split { ch in
        !(ch.isASCII && (ch.isLetter || ch.isNumber))
    }.map { String($0) }
    guard !words.isEmpty && words.count <= 10 else { return false }
    for w in words {
        if kNonConversationalWords.contains(w) { return false }
    }
    return true
}

/// Returns true if a tool output indicates a failed, empty, or timed-out command so the next
/// step keeps grounded System-2 thinking enabled instead of blindly retrying with cap=0.
func toolOutputIndicatesErrorOrEmpty(_ text: String) -> Bool {
    let s = text.trimmingCharacters(in: .whitespacesAndNewlines)
    if s.isEmpty { return true }
    if s.hasPrefix("Error:") || s.hasPrefix("Command timed out") || s.hasPrefix("Blocked by safety policy:") {
        return true
    }
    if s.contains("(no output)") || s.contains("\nSTDERR:\n") { return true }
    if s.hasPrefix("exit=") && !s.hasPrefix("exit=0 ") && !s.hasPrefix("exit=0\n") && s != "exit=0" {
        return true
    }
    return false
}

/// Select zero-KV-invalidation `(maxThinkingTokens, temperature)` for a given turn step.
/// `stepIdx` is 0-based (0 = initial step of turn, 1 = first post-tool step, >=3 = multi-step recovery).
func selectStepThinkingBudget(
    stepIdx: Int,
    userText: String,
    prevTools: [String] = [],
    prevHadImage: Bool = false,
    prevTextChars: Int = 0,
    prevHadErrorOrEmpty: Bool = false,
    maxThinkingTokens: Int = 256
) -> (maxThinkingTokens: Int, temperature: Double) {
    let cap = max(0, maxThinkingTokens)

    // Step 0: initial user request
    if stepIdx <= 0 {
        if isSimpleConversationalTurn(userText) {
            return (0, 0.2)
        }
        return (min(64, cap), 0.0)
    }

    // Step >= 3: multi-step recovery / complex debugging
    if stepIdx >= 3 {
        return (min(128, cap), 0.0)
    }

    // Step 1..2: post-tool step
    if prevHadImage || prevHadErrorOrEmpty {
        return (min(48, cap), 0.0)
    }

    if !prevTools.isEmpty {
        if prevTools.allSatisfy({ kSimplePostActionTools.contains($0) }) {
            return (0, 0.1)
        }
        if prevTools.allSatisfy({ kSimplePostActionTools.contains($0) || $0 == "shell" }) && prevTextChars <= 500 {
            return (0, 0.1)
        }
    }

    return (min(48, cap), 0.0)
}

struct AgentStats: Sendable {
    var turns: Int = 0
    var toolSteps: Int = 0
    var lastPromptTokens: Int = 0
    var rollovers: Int = 0
}

enum AgentUiEvent: Sendable {
    case instant(toast: String, reply: String)
    case turnStart(text: String, frontApp: String)
    case toolStart(tool: String, chip: String, isGui: Bool)
    case toolEnd(tool: String, ms: Double)
    case contentDelta(delta: String, accumulated: String)
    case turnDone(text: String, tier: String, usedTools: [String])
    case turnCancelled(accumulated: String)
}

private final class StreamAccumBox: @unchecked Sendable {
    private let lock = NSLock()
    private var parts: [String] = []
    private var _spokenAny = false

    func clear() { lock.lock(); parts.removeAll(keepingCapacity: true); lock.unlock() }
    func append(_ s: String) -> String {
        lock.lock()
        _spokenAny = true
        parts.append(s)
        let acc = parts.joined()
        lock.unlock()
        return acc
    }
    var spokenAny: Bool { lock.lock(); defer { lock.unlock() }; return _spokenAny }
    var text: String { lock.lock(); defer { lock.unlock() }; return parts.joined() }
}

final class LastaAgent: @unchecked Sendable {
    static let rolloverTokens = 24_000
    static let rolloverMivfIngests = 48
    static let maxStepsPerTurn = 15

    let llm: LLMClientProtocol
    let native: NativeBridgeProtocol
    let executor: ToolExecutor
    let outputMode: String
    let reasoningEffort: String
    let maxThinkingTokens: Int
    let log: @Sendable (String) -> Void
    let systemPrompt: String

    private let lock = NSLock()
    private var _messages: [[String: JSONValue]]
    private var _stats = AgentStats()
    private var _lastAssistantMsgIdx: Int? = nil

    var messages: [[String: JSONValue]] {
        get { lock.lock(); defer { lock.unlock() }; return _messages }
        set { lock.lock(); _messages = newValue; lock.unlock() }
    }

    var stats: AgentStats {
        get { lock.lock(); defer { lock.unlock() }; return _stats }
        set { lock.lock(); _stats = newValue; lock.unlock() }
    }

    init(
        llm: LLMClientProtocol,
        native: NativeBridgeProtocol,
        executor: ToolExecutor,
        outputMode: String = "visual",
        reasoningEffort: String = "low",
        maxThinkingTokens: Int = 256,
        logFn: (@Sendable (String) -> Void)? = nil
    ) {
        self.llm = llm
        self.native = native
        self.executor = executor
        self.outputMode = outputMode
        self.reasoningEffort = reasoningEffort
        self.maxThinkingTokens = maxThinkingTokens
        self.log = logFn ?? { msg in fputs(msg + "\n", stderr) }
        self.systemPrompt = buildSystemPrompt(outputMode: outputMode)
        self._messages = [["role": .string("system"), "content": .string(self.systemPrompt)]]
    }

    @discardableResult
    func prewarm() async -> [String: JSONValue] {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let res = await llm.prewarm(
            messages: [["role": .string("system"), "content": .string(systemPrompt)]],
            tools: kLastaToolsSchema,
            reasoningEffort: reasoningEffort
        )
        let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
        let status = res["status"]?.stringValue ?? "err"
        let pos = res["position"]?.intValue ?? 0
        let cached = res["cached_tokens"]?.intValue ?? 0
        log("[agent] prewarm \(status) pos=\(pos) cached=\(cached) (\(Int(ms.rounded()))ms)")
        return res
    }

    func resetSession() {
        lock.lock()
        _messages = [["role": .string("system"), "content": .string(systemPrompt)]]
        _stats.lastPromptTokens = 0
        _lastAssistantMsgIdx = nil
        lock.unlock()
        native.totalMivfIngests = 0
        log("[agent] session cleared")
    }

    @discardableResult
    func stripExpiredImages() -> Int {
        lock.lock()
        defer { lock.unlock() }
        var replaced = 0
        for i in 0..<_messages.count {
            guard let parts = _messages[i]["content"]?.arrayValue else { continue }
            var newParts: [JSONValue] = []
            newParts.reserveCapacity(parts.count)
            for part in parts {
                if part["type"]?.stringValue == "image_url" {
                    newParts.append(.object(["type": .string("text"), "text": .string("[older screenshot expired]")]))
                    replaced += 1
                } else {
                    newParts.append(part)
                }
            }
            _messages[i]["content"] = .array(newParts)
        }
        return replaced
    }

    func recordSpokenInterruption(_ actuallySpoken: String) {
        lock.lock()
        defer { lock.unlock() }
        guard let idx = _lastAssistantMsgIdx, idx < _messages.count else { return }
        guard _messages[idx]["role"]?.stringValue == "assistant", _messages[idx]["tool_calls"] == nil else { return }
        let spoken = actuallySpoken.trimmingCharacters(in: .whitespacesAndNewlines)
        _messages[idx]["content"] = .string(spoken.isEmpty ? "[interrupted by user before speaking]" : "\(spoken) [interrupted by user]")
    }

    func recordVisualInterruption(_ renderedText: String) {
        lock.lock()
        defer { lock.unlock() }
        guard let idx = _lastAssistantMsgIdx, idx < _messages.count else { return }
        guard _messages[idx]["role"]?.stringValue == "assistant", _messages[idx]["tool_calls"] == nil else { return }
        let shown = renderedText.trimmingCharacters(in: .whitespacesAndNewlines)
        _messages[idx]["content"] = .string(shown.isEmpty ? "[cancelled by user]" : "\(shown) [cancelled by user]")
    }

    func reconcileDanglingToolCalls() {
        lock.lock()
        defer { lock.unlock() }
        guard !_messages.isEmpty else { return }
        var lastUser = -1
        for i in stride(from: _messages.count - 1, through: 0, by: -1) {
            if _messages[i]["role"]?.stringValue == "user" {
                lastUser = i
                break
            }
        }
        guard _messages.count - 1 > lastUser else { return }
        for i in stride(from: _messages.count - 1, through: lastUser + 1, by: -1) {
            let m = _messages[i]
            if m["role"]?.stringValue == "assistant", let tcs = m["tool_calls"]?.arrayValue, !tcs.isEmpty {
                var haveIDs = Set<String>()
                if i + 1 < _messages.count {
                    for tm in _messages[(i + 1)...] where tm["role"]?.stringValue == "tool" {
                        if let tid = tm["tool_call_id"]?.stringValue {
                            haveIDs.insert(tid)
                        }
                    }
                }
                for tc in tcs {
                    if let tid = tc["id"]?.stringValue, !tid.isEmpty, !haveIDs.contains(tid) {
                        _messages.append([
                            "role": .string("tool"),
                            "tool_call_id": .string(tid),
                            "content": .string("[cancelled by user]"),
                        ])
                    }
                }
                break
            }
        }
    }

    private func streamWithRecovery(
        tools: [JSONValue]? = kLastaToolsSchema,
        maxThinkingTokens stepThinkingTokens: Int,
        temperature: Double,
        onContentDelta: (@Sendable (String) async -> Void)?
    ) async throws -> TurnResult {
        for attempt in 0..<2 {
            do {
                let snapshot = self.messages
                return try await llm.streamChat(
                    messages: snapshot,
                    tools: tools,
                    reasoningEffort: reasoningEffort,
                    maxThinkingTokens: stepThinkingTokens,
                    maxTokens: 768,
                    temperature: temperature,
                    onContentDelta: onContentDelta
                )
            } catch let err as ExpiredFrameError {
                if attempt == 0 {
                    let n = stripExpiredImages()
                    log("[agent] recovered from expired miframe:// handle (stripped \(n) old frames): \(err.message)")
                    continue
                }
                throw err
            }
        }
        fatalError("unreachable")
    }

    private func maybeRollover() async {
        let curStats = self.stats
        if curStats.lastPromptTokens < Self.rolloverTokens && native.totalMivfIngests < Self.rolloverMivfIngests {
            return
        }
        log("[agent] rollover triggered (tokens=\(curStats.lastPromptTokens), mivf_ingests=\(native.totalMivfIngests))")
        var summaryReq = self.messages
        summaryReq.append([
            "role": .string("user"),
            "content": .string(
                "Summarize our session so far in 5 concise plain-text sentences " +
                "(key files/paths, active tasks, user preferences, and recent facts) " +
                "so we can continue cleanly in a fresh context."
            ),
        ])
        let summary: String
        do {
            let res = try await llm.streamChat(
                messages: summaryReq,
                tools: kLastaToolsSchema,
                reasoningEffort: reasoningEffort,
                maxThinkingTokens: 0,
                maxTokens: 220,
                temperature: 0.0,
                onContentDelta: nil
            )
            let s = res.content.trimmingCharacters(in: .whitespacesAndNewlines)
            summary = s.isEmpty ? "Previous session context rolled over." : s
        } catch {
            log("[agent] rollover summary failed (\(error.localizedDescription)); resetting clean")
            summary = "Previous session context rolled over."
        }

        lock.withLock {
            _messages = [
                ["role": .string("system"), "content": .string(systemPrompt)],
                ["role": .string("user"), "content": .string("Session summary so far:\n\(summary)")],
                ["role": .string("assistant"), "content": .string("Got it, ready to continue.")],
            ]
            _stats.lastPromptTokens = 0
            _stats.rollovers += 1
            _lastAssistantMsgIdx = nil
        }
        native.totalMivfIngests = 0
    }

    func handleTurn(
        _ userText: String,
        onSpeechChunk: (@Sendable (String) async -> Void)? = nil,
        onStatus: (@Sendable (String) async -> Void)? = nil,
        onEvent: (@Sendable (AgentUiEvent) async -> Void)? = nil,
        frontAppHint: String? = nil,
        liveAudioStatus: String? = nil
    ) async throws -> String {
        let text = userText.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.isEmpty { return "" }

        // 1. Strictly global <5ms bypass (CoreAudio volume/media + live captions + always-listening)
        if let plan = matchInstant(text) {
            let actType = plan.action["type"]?.stringValue ?? ""
            if actType == "hands_free" {
                let wantOn = (plan.action["action"]?.stringValue == "start")
                let res = await native.alwaysListen(enabled: wantOn, announce: false)
                if res["ok"]?.boolValue == true {
                    log("[instant] hands_free \(wantOn ? "start" : "stop")")
                    await onEvent?(.instant(toast: plan.toast.isEmpty ? (plan.reply.isEmpty ? "Done" : plan.reply) : plan.toast, reply: plan.reply))
                    if !plan.reply.isEmpty { await onSpeechChunk?(plan.reply) }
                    return plan.reply.isEmpty ? plan.toast : plan.reply
                }
            } else if actType == "live_audio" {
                if let ctrl = executor.liveAudioCtrl {
                    let act = plan.action["action"]?.stringValue ?? "start"
                    let res: [String: JSONValue]
                    if act == "stop" {
                        res = await ctrl.stop()
                    } else {
                        res = await ctrl.start(
                            mode: plan.action["mode"]?.stringValue ?? "transcribe",
                            targetLang: plan.action["target_lang"]?.stringValue ?? "en"
                        )
                    }
                    if res["ok"]?.boolValue == true {
                        log("[instant] live_audio \(act)")
                        await onEvent?(.instant(toast: plan.toast.isEmpty ? (plan.reply.isEmpty ? "Done" : plan.reply) : plan.toast, reply: plan.reply))
                        if !plan.reply.isEmpty { await onSpeechChunk?(plan.reply) }
                        return plan.reply.isEmpty ? plan.toast : plan.reply
                    }
                }
            } else {
                let res = await native.act(plan.action)
                if res["ok"]?.boolValue == true {
                    log("[instant] \(plan.action["action"]?.stringValue ?? "media")")
                    await onEvent?(.instant(toast: plan.toast.isEmpty ? (plan.reply.isEmpty ? "Done" : plan.reply) : plan.toast, reply: plan.reply))
                    if !plan.reply.isEmpty { await onSpeechChunk?(plan.reply) }
                    return plan.reply.isEmpty ? plan.toast : plan.reply
                }
            }
        }

        lock.withLock {
            _stats.turns += 1
            _lastAssistantMsgIdx = nil
        }
        executor.resetTurnState()

        var frontApp = (frontAppHint ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        var openApps: [String] = []
        let fi = await native.frontApp()
        if fi["ok"]?.boolValue == true {
            if frontApp.isEmpty {
                frontApp = fi["app"]?.stringValue ?? ""
            }
            if let arr = fi["open_apps"]?.arrayValue {
                openApps = arr.compactMap { $0.stringValue }.filter { !$0.isEmpty }
            }
        }

        var ctxParts: [String] = []
        if !frontApp.isEmpty { ctxParts.append("App: \(frontApp)") }
        if !openApps.isEmpty { ctxParts.append("OpenApps: \(openApps.joined(separator: ", "))") }
        if let las = liveAudioStatus, !las.isEmpty { ctxParts.append("LiveAudio: \(las)") }
        let prefix = ctxParts.isEmpty ? "" : "[\(ctxParts.joined(separator: " | "))] "

        lock.withLock {
            _messages.append(["role": .string("user"), "content": .string("\(prefix)\(text)")])
        }

        await onStatus?("THINKING")
        await onEvent?(.turnStart(text: text, frontApp: frontApp))

        var finalReply = ""
        var usedTools: [String] = []
        let streamBox = StreamAccumBox()

        let chunkWrapper: @Sendable (String) async -> Void = { delta in
            let acc = streamBox.append(delta)
            await onSpeechChunk?(delta)
            await onEvent?(.contentDelta(delta: delta, accumulated: acc))
        }

        var hitStepLimit = true
        var prevTools: [String] = []
        var prevHadImage = false
        var prevTextChars = 0
        var prevHadErrorOrEmpty = false
        var consecutiveDuplicates = 0
        var seenShellCalls = Set<String>()
        var clickCounts: [String: Int] = [:]
        do {
            for step in 1...Self.maxStepsPerTurn {
                try Task.checkCancellation()
                streamBox.clear()
                let budget = selectStepThinkingBudget(
                    stepIdx: step - 1,
                    userText: text,
                    prevTools: prevTools,
                    prevHadImage: prevHadImage,
                    prevTextChars: prevTextChars,
                    prevHadErrorOrEmpty: prevHadErrorOrEmpty,
                    maxThinkingTokens: maxThinkingTokens
                )
                let forceFinalAnswer = (consecutiveDuplicates >= 2)
                let stepToolsSchema: [JSONValue]? = forceFinalAnswer ? nil : kLastaToolsSchema
                let stepThinkCap: Int
                if forceFinalAnswer {
                    stepThinkCap = 0
                } else if consecutiveDuplicates == 1 {
                    stepThinkCap = min(maxThinkingTokens, max(budget.maxThinkingTokens, 256))
                } else {
                    stepThinkCap = budget.maxThinkingTokens
                }
                let stepTemp = (consecutiveDuplicates >= 1) ? max(budget.temperature, 0.3) : budget.temperature
                let turn = try await streamWithRecovery(
                    tools: stepToolsSchema,
                    maxThinkingTokens: stepThinkCap,
                    temperature: stepTemp,
                    onContentDelta: chunkWrapper
                )
                if turn.promptTokens > 0 {
                    lock.withLock { _stats.lastPromptTokens = turn.promptTokens }
                }

                var asstMsg: [String: JSONValue] = [
                    "role": .string("assistant"),
                    "content": .string(turn.content),
                ]
                if !turn.reasoningContent.isEmpty {
                    asstMsg["reasoning_content"] = .string(turn.reasoningContent)
                }
                if !turn.toolCalls.isEmpty {
                    asstMsg["tool_calls"] = .array(turn.toolCalls.map { $0.toJSON() })
                }
                lock.withLock {
                    _messages.append(asstMsg)
                    _lastAssistantMsgIdx = _messages.count - 1
                }

                let tcNames = turn.toolCalls.map { $0.function.name }
                log(String(
                    format: "[step %02d] ptok=%d ttft=%.0fms first_c=%.0fms tot=%.0fms think=%dch (cap=%d t=%.1f) tools=%@",
                    step, turn.promptTokens, turn.ttftMs, turn.firstContentMs, turn.totalMs,
                    turn.reasoningContent.count, stepThinkCap, stepTemp, "\(tcNames)"
                ))

                if turn.toolCalls.isEmpty {
                    finalReply = turn.content.trimmingCharacters(in: .whitespacesAndNewlines)
                    hitStepLimit = false
                    break
                }

                await onStatus?("ACTING")
                let nTcs = turn.toolCalls.count
                let allReadonlyParallel = (nTcs > 1) && turn.toolCalls.allSatisfy {
                    ToolExecutor.readonlyParallelTools.contains($0.function.name)
                }

                var stepTools: [String] = []
                var stepHadImage = false
                var stepTextChars = 0
                var stepHadErrorOrEmpty = false
                var stepHadDuplicateCall = false

                if allReadonlyParallel {
                    for tc in turn.toolCalls {
                        lock.withLock { _stats.toolSteps += 1 }
                        let tname = tc.function.name
                        usedTools.append(tname)
                        stepTools.append(tname)
                        await onEvent?(.toolStart(tool: tname, chip: formatToolChip(name: tname, rawArgs: tc.function.arguments), isGui: false))
                    }
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    let indexedResults = try await withThrowingTaskGroup(of: (Int, ToolResultContent).self) { group in
                        for (idx, tc) in turn.toolCalls.enumerated() {
                            let execRef = self.executor
                            let isLast = (idx == nTcs - 1)
                            group.addTask {
                                let res = try await execRef.execute(name: tc.function.name, rawArgs: tc.function.arguments, isLastInBatch: isLast)
                                return (idx, res)
                            }
                        }
                        var map: [Int: ToolResultContent] = [:]
                        for try await (idx, res) in group {
                            map[idx] = res
                        }
                        return (0..<nTcs).compactMap { map[$0] }
                    }
                    let batchMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                    for (tc, result) in zip(turn.toolCalls, indexedResults) {
                        switch result {
                        case .multimodal(let parts):
                            if parts.contains(where: { $0["type"]?.stringValue == "image_url" }) {
                                stepHadImage = true
                            }
                            for p in parts where p["type"]?.stringValue == "text" {
                                stepTextChars += (p["text"]?.stringValue ?? "").count
                            }
                        case .text(let s):
                            stepTextChars += s.count
                            if toolOutputIndicatesErrorOrEmpty(s) { stepHadErrorOrEmpty = true }
                        }
                        await onEvent?(.toolEnd(tool: tc.function.name, ms: batchMs))
                        log(String(format: "          -> %@(%@) [par %.0fms] => %@", tc.function.name, String(tc.function.arguments.prefix(90)), batchMs, result.logPreview))
                        lock.withLock {
                            _messages.append([
                                "role": .string("tool"),
                                "tool_call_id": .string(tc.id),
                                "content": result.toJSON(),
                            ])
                        }
                    }
                } else {
                    for (idx, tc) in turn.toolCalls.enumerated() {
                        try Task.checkCancellation()
                        lock.withLock { _stats.toolSteps += 1 }
                        let tname = tc.function.name
                        let targs = tc.function.arguments
                        usedTools.append(tname)
                        stepTools.append(tname)
                        let chip = formatToolChip(name: tname, rawArgs: targs)
                        let isGui = ToolExecutor.guiMutatingTools.contains(tname)
                        await onEvent?(.toolStart(tool: tname, chip: chip, isGui: isGui))
                        let t0 = DispatchTime.now().uptimeNanoseconds
                        let result: ToolResultContent
                        let dedupKey = (tname == "shell") ? targs.trimmingCharacters(in: .whitespacesAndNewlines) : ""
                        let clickKey = (tname == "click") ? targs.trimmingCharacters(in: .whitespacesAndNewlines) : ""
                        if !dedupKey.isEmpty && seenShellCalls.contains(dedupKey) {
                            stepHadDuplicateCall = true
                            stepHadErrorOrEmpty = true
                            result = .text("[duplicate command skipped] You already ran this exact shell command earlier in this turn and received its output above. Run a different command or reply directly to the user.")
                        } else if !clickKey.isEmpty && (clickCounts[clickKey] ?? 0) >= 2 {
                            stepHadDuplicateCall = true
                            stepHadErrorOrEmpty = true
                            result = .text("[duplicate click skipped] You already clicked this exact target multiple times in this turn without changing the screen. Inspect closely with see_screen(zoom_box=...), try a different element or hotkey, or explain what you see to the user.")
                        } else {
                            if !dedupKey.isEmpty { seenShellCalls.insert(dedupKey) }
                            if !clickKey.isEmpty { clickCounts[clickKey, default: 0] += 1 }
                            result = try await executor.execute(name: tname, rawArgs: targs, isLastInBatch: idx == nTcs - 1)
                        }
                        let toolMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                        switch result {
                        case .multimodal(let parts):
                            if parts.contains(where: { $0["type"]?.stringValue == "image_url" }) {
                                stepHadImage = true
                            }
                            for p in parts where p["type"]?.stringValue == "text" {
                                stepTextChars += (p["text"]?.stringValue ?? "").count
                            }
                        case .text(let s):
                            stepTextChars += s.count
                            if toolOutputIndicatesErrorOrEmpty(s) { stepHadErrorOrEmpty = true }
                        }
                        await onEvent?(.toolEnd(tool: tname, ms: toolMs))
                        log(String(format: "          -> %@(%@) [%.0fms] => %@", tname, String(targs.prefix(90)), toolMs, result.logPreview))
                        lock.withLock {
                            _messages.append([
                                "role": .string("tool"),
                                "tool_call_id": .string(tc.id),
                                "content": result.toJSON(),
                            ])
                        }
                    }
                }
                prevTools = stepTools
                prevHadImage = stepHadImage
                prevTextChars = stepTextChars
                prevHadErrorOrEmpty = stepHadErrorOrEmpty
                consecutiveDuplicates = stepHadDuplicateCall ? (consecutiveDuplicates + 1) : 0
                await onStatus?("THINKING")
            }

            if hitStepLimit {
                finalReply = "I reached the step limit on that task. Let me know if you want me to keep going."
                await onSpeechChunk?(finalReply)
            }
        } catch is CancellationError {
            reconcileDanglingToolCalls()
            let partial = streamBox.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !partial.isEmpty {
                lock.withLock {
                    if _messages.last?["role"]?.stringValue != "assistant" {
                        _messages.append(["role": .string("assistant"), "content": .string("\(partial) [cancelled by user]")])
                        _lastAssistantMsgIdx = _messages.count - 1
                    }
                }
            }
            if executor.guiArmedThisTurn {
                await native.armOverride(false)
                executor.resetTurnState()
            }
            await onStatus?("READY")
            await onEvent?(.turnCancelled(accumulated: partial))
            throw CancellationError()
        } catch {
            if executor.guiArmedThisTurn {
                await native.armOverride(false)
                executor.resetTurnState()
            }
            await onStatus?("READY")
            throw error
        }

        if executor.guiArmedThisTurn {
            await native.armOverride(false)
            executor.resetTurnState()
        }
        await onStatus?("READY")

        let pureActionTools: Set<String> = ["app", "media", "click", "type_text", "hotkey", "scroll", "drag", "annotate", "live_audio"]
        let isShortActionAck = !usedTools.isEmpty
            && usedTools.allSatisfy { pureActionTools.contains($0) || $0 == "see_screen" }
            && !usedTools.contains("shell")
            && finalReply.count <= 68
            && !finalReply.contains("\n")
            && !finalReply.contains("```")
        let tier = isShortActionAck ? "toast" : "card"
        await onEvent?(.turnDone(text: finalReply, tier: tier, usedTools: usedTools))

        await maybeRollover()
        return finalReply
    }
}
