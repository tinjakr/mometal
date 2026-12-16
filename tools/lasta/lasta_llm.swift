// Local Lasta — Async URLSession OpenAI SSE Client & Mometal Server Lifecycle Manager
//
// Preserves ALL mometal KV-cache & BatchScheduler invariants:
//   - Interactive turns: stream_chat with constant reasoning_effort="low" + adaptive
//     max_thinking_tokens (0/48/64/128) -> pinned to slots[0] `[live]` across mixed text + vision turns!
//   - Background live translation: completeStateless OMITS `max_thinking_tokens` & `tools`, sets
//     `reasoning_effort: "none"`, `cache_prompt: "prefix"`, `priority: "background"` -> slots[1..8],
//     0% KV-cache disruption to interactive agent turns + 100% COW static system-prompt prefix reuse!
//   - Clean Swift Task cancellation (barge-in cancels URLSession.bytes stream immediately).

import Foundation

struct ExpiredFrameError: Error, LocalizedError, Sendable {
    let message: String
    var errorDescription: String? { message }
}

struct MometalHttpError: Error, LocalizedError, Sendable {
    let statusCode: Int
    let message: String
    var errorDescription: String? { message }
}

struct ToolCallFunction: Sendable, Equatable {
    var name: String
    var arguments: String
}

struct ToolCall: Sendable, Equatable {
    var id: String
    var type: String
    var function: ToolCallFunction

    func toJSON() -> JSONValue {
        .object([
            "id": .string(id),
            "type": .string(type),
            "function": .object([
                "name": .string(function.name),
                "arguments": .string(function.arguments),
            ]),
        ])
    }
}

struct TurnResult: Sendable {
    var content: String = ""
    var reasoningContent: String = ""
    var toolCalls: [ToolCall] = []
    var finishReason: String = ""
    var promptTokens: Int = 0
    var completionTokens: Int = 0
    var ttftMs: Double = 0.0
    var firstContentMs: Double = 0.0
    var totalMs: Double = 0.0
}

// MARK: - Protocol for Offline Testing & Live Execution

protocol LLMClientProtocol: Sendable {
    func prewarm(messages: [[String: JSONValue]], tools: [JSONValue]?, reasoningEffort: String) async -> [String: JSONValue]
    func streamChat(
        messages: [[String: JSONValue]],
        tools: [JSONValue]?,
        reasoningEffort: String,
        maxThinkingTokens: Int,
        maxTokens: Int,
        temperature: Double,
        onContentDelta: (@Sendable (String) async -> Void)?
    ) async throws -> TurnResult
    func completeStateless(
        messages: [[String: JSONValue]],
        maxTokens: Int,
        temperature: Double,
        timeout: Double
    ) async throws -> String
}

// MARK: - MometalClient (Async URLSession.bytes SSE)

final class MometalClient: LLMClientProtocol, @unchecked Sendable {
    let baseURL: String
    private let modelLock = NSLock()
    private var _model: String
    private var _sttModel: String?
    private let session: URLSession

    var model: String {
        get { modelLock.lock(); defer { modelLock.unlock() }; return _model }
        set { modelLock.lock(); _model = newValue; modelLock.unlock() }
    }

    var sttModel: String? {
        get { modelLock.lock(); defer { modelLock.unlock() }; return _sttModel }
        set { modelLock.lock(); _sttModel = newValue; modelLock.unlock() }
    }

    init(baseURL: String, model: String = "Qwen4-35B-A3B-4bit") {
        self.baseURL = baseURL.hasSuffix("/") ? String(baseURL.dropLast()) : baseURL
        self._model = model
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 60.0
        cfg.timeoutIntervalForResource = 120.0
        cfg.httpMaximumConnectionsPerHost = 6
        self.session = URLSession(configuration: cfg)
    }

    func close() {
        session.invalidateAndCancel()
    }

    func healthCheck(timeout: Double = 3.0) async -> JSONValue? {
        guard let url = URL(string: "\(baseURL)/v1/models") else { return nil }
        var req = URLRequest(url: url)
        req.httpMethod = "GET"
        req.timeoutInterval = timeout
        do {
            let (data, resp) = try await session.data(for: req)
            guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else { return nil }
            let json = try JSONValue.parse(data: data)
            if let models = json["data"]?.arrayValue {
                if let first = models.first, let id = first["id"]?.stringValue, !id.isEmpty {
                    self.model = id
                }
                var detectedStt: String? = nil
                for m in models {
                    if m["capabilities"]?["audio_transcription"]?.boolValue == true,
                       let id = m["id"]?.stringValue, !id.isEmpty {
                        detectedStt = id
                        break
                    }
                }
                self.sttModel = detectedStt
            }
            return json
        } catch {
            return nil
        }
    }

    func prewarm(
        messages: [[String: JSONValue]],
        tools: [JSONValue]? = nil,
        reasoningEffort: String = "low"
    ) async -> [String: JSONValue] {
        guard let url = URL(string: "\(baseURL)/v1/prewarm") else {
            return ["ok": .bool(false), "error": .string("Invalid URL")]
        }
        var payload: [String: JSONValue] = [
            "model": .string(model),
            "messages": .array(messages.map { .object($0) }),
            "reasoning_effort": .string(reasoningEffort),
            "add_generation_prompt": .bool(false),
        ]
        if let tools, !tools.isEmpty {
            payload["tools"] = .array(tools)
        }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 30.0
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        do {
            req.httpBody = try JSONValue.object(payload).encodeData()
            let (data, resp) = try await session.data(for: req)
            guard let http = resp as? HTTPURLResponse else {
                return ["ok": .bool(false), "error": .string("No HTTP response")]
            }
            if http.statusCode == 200, let parsed = (try? JSONValue.parse(data: data))?.objectValue {
                return parsed
            }
            let body = String(data: data, encoding: .utf8) ?? ""
            return ["ok": .bool(false), "status": .int(http.statusCode), "error": .string(String(body.prefix(200)))]
        } catch {
            return ["ok": .bool(false), "error": .string(error.localizedDescription)]
        }
    }

    func streamChat(
        messages: [[String: JSONValue]],
        tools: [JSONValue]? = nil,
        reasoningEffort: String = "low",
        maxThinkingTokens: Int = 256,
        maxTokens: Int = 512,
        temperature: Double = 0.2,
        onContentDelta: (@Sendable (String) async -> Void)? = nil
    ) async throws -> TurnResult {
        guard let url = URL(string: "\(baseURL)/v1/chat/completions") else {
            throw MometalHttpError(statusCode: 0, message: "Invalid mometal URL")
        }
        var payload: [String: JSONValue] = [
            "model": .string(model),
            "messages": .array(messages.map { .object($0) }),
            "reasoning_effort": .string(reasoningEffort),
            "max_thinking_tokens": .int(maxThinkingTokens),
            "max_tokens": .int(maxTokens),
            "temperature": .double(temperature),
            "stream": .bool(true),
            "stream_options": .object(["include_usage": .bool(true)]),
        ]
        if let tools, !tools.isEmpty {
            payload["tools"] = .array(tools)
        }

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 60.0
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONValue.object(payload).encodeData()

        let t0 = DispatchTime.now().uptimeNanoseconds
        let (bytes, resp) = try await session.bytes(for: req)
        guard let http = resp as? HTTPURLResponse else {
            throw MometalHttpError(statusCode: 0, message: "No HTTP response from mometal")
        }

        if http.statusCode >= 400 {
            var errBuf = Data()
            for try await b in bytes {
                errBuf.append(b)
                if errBuf.count >= 2048 { break }
            }
            let body = String(data: errBuf, encoding: .utf8) ?? ""
            if http.statusCode == 400 && body.contains("miframe://") {
                throw ExpiredFrameError(message: String(body.prefix(300)))
            }
            throw MometalHttpError(statusCode: http.statusCode, message: "mometal HTTP \(http.statusCode): \(String(body.prefix(400)))")
        }

        var res = TurnResult()
        var reasoningParts: [String] = []
        var contentParts: [String] = []
        var tcMap: [Int: ToolCall] = [:]

        for try await rawLine in bytes.lines {
            try Task.checkCancellation()
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty || line.hasPrefix(":") { continue }
            guard line.hasPrefix("data:") else { continue }
            let dataStr = String(line.dropFirst(5)).trimmingCharacters(in: .whitespaces)
            if dataStr == "[DONE]" { break }
            guard let ev = try? JSONValue.parse(string: dataStr) else { continue }

            if let usage = ev["usage"]?.objectValue {
                if let pt = usage["prompt_tokens"]?.intValue, pt > 0 { res.promptTokens = pt }
                if let ct = usage["completion_tokens"]?.intValue, ct > 0 { res.completionTokens = ct }
            }

            guard let choices = ev["choices"]?.arrayValue, let ch = choices.first else { continue }
            if let fr = ch["finish_reason"]?.stringValue, !fr.isEmpty {
                res.finishReason = fr
            }
            guard let delta = ch["delta"]?.objectValue else { continue }
            let nowMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6

            if let rc = delta["reasoning_content"]?.stringValue, !rc.isEmpty {
                if res.ttftMs == 0.0 { res.ttftMs = nowMs }
                reasoningParts.append(rc)
            }

            if let ct = delta["content"]?.stringValue, !ct.isEmpty {
                if res.ttftMs == 0.0 { res.ttftMs = nowMs }
                if res.firstContentMs == 0.0 { res.firstContentMs = nowMs }
                contentParts.append(ct)
                if let cb = onContentDelta {
                    await cb(ct)
                }
            }

            if let tcs = delta["tool_calls"]?.arrayValue, !tcs.isEmpty {
                if res.ttftMs == 0.0 { res.ttftMs = nowMs }
                for tc in tcs {
                    let idx = tc["index"]?.intValue ?? 0
                    var cur = tcMap[idx] ?? ToolCall(
                        id: tc["id"]?.stringValue ?? "call_\(idx)",
                        type: "function",
                        function: ToolCallFunction(name: "", arguments: "")
                    )
                    if let newID = tc["id"]?.stringValue, !newID.isEmpty {
                        cur.id = newID
                    }
                    if let fn = tc["function"]?.objectValue {
                        if let namePart = fn["name"]?.stringValue, !namePart.isEmpty {
                            cur.function.name += namePart
                        }
                        if let argsPart = fn["arguments"]?.stringValue, !argsPart.isEmpty {
                            cur.function.arguments += argsPart
                        }
                    }
                    tcMap[idx] = cur
                }
            }
        }

        res.totalMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
        res.reasoningContent = reasoningParts.joined()
        res.content = contentParts.joined()
        res.toolCalls = tcMap.keys.sorted().compactMap { tcMap[$0] }
        return res
    }

    /// Build exact stateless background payload (exposed for offline unit test verification).
    static func buildStatelessPayload(
        model: String,
        messages: [[String: JSONValue]],
        maxTokens: Int = 96,
        temperature: Double = 0.0
    ) -> [String: JSONValue] {
        // CRITICAL KV-ISOLATION INVARIANTS:
        //   - OMITS `max_thinking_tokens` (keeps server default -1 -> slots[1..8] BatchScheduler)
        //   - OMITS `tools`
        //   - Sets `cache_prompt: "prefix"`, `priority: "background"`, `reasoning_effort: "none"`
        //     (caches static translator system prompt once for COW reuse across clauses; zero RAM bank churn)
        return [
            "model": .string(model),
            "messages": .array(messages.map { .object($0) }),
            "reasoning_effort": .string("none"),
            "max_tokens": .int(maxTokens),
            "temperature": .double(temperature),
            "cache_prompt": .string("prefix"),
            "priority": .string("background"),
            "stream": .bool(false),
        ]
    }

    func completeStateless(
        messages: [[String: JSONValue]],
        maxTokens: Int = 96,
        temperature: Double = 0.0,
        timeout: Double = 8.0
    ) async throws -> String {
        guard let url = URL(string: "\(baseURL)/v1/chat/completions") else {
            throw MometalHttpError(statusCode: 0, message: "Invalid mometal URL")
        }
        let payload = Self.buildStatelessPayload(
            model: model,
            messages: messages,
            maxTokens: maxTokens,
            temperature: temperature
        )
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = timeout
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONValue.object(payload).encodeData()

        let (data, resp) = try await session.data(for: req)
        guard let http = resp as? HTTPURLResponse else {
            throw MometalHttpError(statusCode: 0, message: "No HTTP response")
        }
        if http.statusCode >= 400 {
            let body = String(data: data, encoding: .utf8) ?? ""
            throw MometalHttpError(statusCode: http.statusCode, message: "mometal stateless HTTP \(http.statusCode): \(String(body.prefix(250)))")
        }
        let parsed = try JSONValue.parse(data: data)
        guard let first = parsed["choices"]?.arrayValue?.first,
              let content = first["message"]?["content"]?.stringValue else {
            return ""
        }
        return content.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

// MARK: - Mometal Server Lifecycle Manager

final class MometalManager: @unchecked Sendable {
    let repoRoot: String
    let host: String
    let port: Int
    let modelAlias: String
    let qtipMoe: String?
    let baseURL: String
    let visionSock: String
    private(set) var logPath: String?
    private var proc: Process?

    init(
        repoRoot: String,
        host: String = "127.0.0.1",
        port: Int = 8089,
        modelAlias: String = "qwen4",
        qtipMoe: String? = nil,
        visionSock: String? = nil
    ) {
        self.repoRoot = repoRoot
        self.host = host
        self.port = port
        self.modelAlias = modelAlias
        self.qtipMoe = qtipMoe
        self.baseURL = "http://\(host):\(port)"
        self.visionSock = visionSock ?? "/tmp/mometal-lasta-vision-\(port).sock"
    }

    static func resolveBinaryPath(repoRoot: String) -> String? {
        let fm = FileManager.default
        if let envBin = ProcessInfo.processInfo.environment["MOMETAL_BIN"], !envBin.isEmpty {
            let p = (envBin as NSString).expandingTildeInPath
            if fm.isExecutableFile(atPath: p) { return p }
        }
        let bundlePath = Bundle.main.bundlePath
        if bundlePath.hasSuffix(".app") {
            let bundled = (bundlePath as NSString).appendingPathComponent("Contents/MacOS/mometal")
            if fm.isExecutableFile(atPath: bundled) { return bundled }
        }
        if !repoRoot.isEmpty {
            let built = (repoRoot as NSString).appendingPathComponent("build/mometal")
            if fm.isExecutableFile(atPath: built) { return built }
        }
        var searchDirs = (ProcessInfo.processInfo.environment["PATH"] ?? "").split(separator: ":").map(String.init)
        searchDirs.append(contentsOf: ["/opt/homebrew/bin", "/usr/local/bin"])
        for dir in searchDirs where !dir.isEmpty {
            let cand = (dir as NSString).appendingPathComponent("mometal")
            if fm.isExecutableFile(atPath: cand) { return cand }
        }
        return nil
    }

    func ensureRunning() async throws -> (client: MometalClient, spawned: Bool) {
        let client = MometalClient(baseURL: baseURL)
        if await client.healthCheck() != nil {
            return (client, false)
        }

        guard let binPath = Self.resolveBinaryPath(repoRoot: repoRoot) else {
            client.close()
            throw NSError(domain: "mometal", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "mometal binary not found (checked MOMETAL_BIN, app bundle, \(repoRoot)/build/mometal, and PATH)"
            ])
        }

        if FileManager.default.fileExists(atPath: visionSock) {
            try? FileManager.default.removeItem(atPath: visionSock)
        }

        let logFile = "/tmp/lasta-mometal-\(port)-\(Int(Date().timeIntervalSince1970)).log"
        FileManager.default.createFile(atPath: logFile, contents: nil)
        self.logPath = logFile

        let p = Process()
        p.executableURL = URL(fileURLWithPath: binPath)
        var args = [
            "serve", modelAlias,
            "--host", host,
            "--port", String(port),
            "--ane-unaligned",
            "--vision-sock", visionSock,
            "--stt", "auto",
        ]
        if let qm = qtipMoe, !qm.isEmpty, qm != "off" {
            args.append(contentsOf: ["--qtip-moe", qm])
        }
        p.arguments = args
        p.standardInput = FileHandle.nullDevice
        if let fh = FileHandle(forWritingAtPath: logFile) {
            p.standardOutput = fh
            p.standardError = fh
        }
        try p.run()
        self.proc = p

        let deadline = Date().addingTimeInterval(30.0)
        while Date() < deadline {
            if !p.isRunning {
                client.close()
                throw NSError(domain: "mometal", code: Int(p.terminationStatus), userInfo: [
                    NSLocalizedDescriptionKey: "mometal exited early (code=\(p.terminationStatus)); see \(logFile)"
                ])
            }
            if await client.healthCheck() != nil {
                return (client, true)
            }
            try await Task.sleep(nanoseconds: 250_000_000)
        }

        client.close()
        stop()
        throw NSError(domain: "mometal", code: 2, userInfo: [
            NSLocalizedDescriptionKey: "mometal did not become ready within 30s; see \(logFile)"
        ])
    }

    func stop() {
        guard let p = proc else { return }
        if p.isRunning {
            p.terminate()
            let deadline = Date().addingTimeInterval(3.0)
            while p.isRunning && Date() < deadline {
                usleep(50_000)
            }
            if p.isRunning {
                kill(p.processIdentifier, SIGKILL)
            }
        }
        proc = nil
    }
}
