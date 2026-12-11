import Foundation
import LookAtMyQuantQwen4
import UIKit

@MainActor
public final class LocalAIService: ObservableObject {
    public enum EngineStatus: Equatable {
        case unloaded
        case loading(progress: Double, message: String)
        case ready
        case prefilling(done: Int, total: Int)
        case generating
        case error(String)
    }

    @Published public private(set) var status: EngineStatus = .unloaded
    @Published public var sessions: [ChatSession] = []
    @Published public var selectedSessionId: UUID?
    @Published public var settings: GenerationSettings {
        didSet { saveSettings() }
    }

    // Live hardware & inference telemetry
    @Published public private(set) var liveMemoryGB: Double = 0.0
    @Published public private(set) var peakMemoryGB: Double = 0.0
    @Published public private(set) var liveDecodeTPS: Double = 0.0
    @Published public private(set) var liveFlashMBPerTok: Double = 0.0
    @Published public private(set) var coldCacheHitRate: Double = 0.0
    @Published public private(set) var thermalState: String = "nominal"

    private var model: Qwen4Model?
    private var tokenizer: Qwen4Tokenizer?
    private var drafter: Qwen4Drafter?
    private var loadedDirectory: URL?
    private var stopFlag = StopFlag()
    private var telemetryTimer: Timer?
    private let inferenceQueue = DispatchQueue(label: "com.qwen4localchat.inference", qos: .userInitiated)

    private final class StopFlag: @unchecked Sendable {
        private let lock = NSLock()
        private var cancelled = false
        func reset() { lock.lock(); cancelled = false; lock.unlock() }
        func cancel() { lock.lock(); cancelled = true; lock.unlock() }
        var isCancelled: Bool { lock.lock(); defer { lock.unlock() }; return cancelled }
    }

    private let sessionsFileURL: URL
    private static let settingsDefaultsKey = "qwen4_generation_settings_v1"

    public init() {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        try? FileManager.default.createDirectory(at: appSupport, withIntermediateDirectories: true)
        self.sessionsFileURL = appSupport.appending(path: "chat_sessions.json")

        if let data = UserDefaults.standard.data(forKey: Self.settingsDefaultsKey),
           let decoded = try? JSONDecoder().decode(GenerationSettings.self, from: data) {
            self.settings = decoded
        } else {
            self.settings = GenerationSettings()
        }

        loadSessions()
        if sessions.isEmpty {
            let initial = ChatSession(title: "新しいチャット")
            sessions = [initial]
            selectedSessionId = initial.id
        } else {
            selectedSessionId = sessions.first?.id
        }

        NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.handleMemoryWarning()
            }
        }

        telemetryTimer = Timer.scheduledTimer(withTimeInterval: 1.5, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.refreshHardwareTelemetry()
            }
        }
        refreshHardwareTelemetry()
    }

    public var isLoaded: Bool {
        model != nil && tokenizer != nil
    }

    public var isBusy: Bool {
        switch status {
        case .loading, .prefilling, .generating:
            return true
        default:
            return false
        }
    }

    public var currentSession: ChatSession? {
        guard let id = selectedSessionId else { return sessions.first }
        return sessions.first(where: { $0.id == id })
    }

    public func refreshHardwareTelemetry() {
        let mem = Qwen4MemoryInfo.footprintGB()
        liveMemoryGB = mem.current
        peakMemoryGB = mem.peak
        thermalState = Qwen4MemoryInfo.thermalStateLabel
        if let cs = model?.coldStore?.stats {
            coldCacheHitRate = cs.hitRate
        }
    }

    private func handleMemoryWarning() {
        model?.purgeTransientCaches()
        refreshHardwareTelemetry()
    }

    // MARK: - Model Lifecycle

    public func loadModel(from directory: URL, drafterDirectory: URL?) {
        guard !isBusy else { return }
        unloadModel()
        status = .loading(progress: 0.01, message: "初期化中...")

        let cfgSettings = self.settings
        inferenceQueue.async { [weak self] in
            guard let self else { return }
            do {
                let tok = try Qwen4Tokenizer(directory: directory)
                let mdl = try Qwen4Model(
                    directory: directory,
                    routerMode: cfgSettings.routerMode.rawValue,
                    coldCacheMB: cfgSettings.coldCacheMB,
                    pleRamMB: cfgSettings.pleRamMB,
                    kvMode: cfgSettings.kvMode
                ) { pct, msg in
                    Task { @MainActor [weak self] in
                        self?.status = .loading(progress: pct, message: msg)
                        self?.refreshHardwareTelemetry()
                    }
                }

                var loadedDrafter: Qwen4Drafter?
                if let dDir = drafterDirectory, ModelRequiredFiles.hasCompleteDrafter(in: dDir) {
                    loadedDrafter = try? Qwen4Drafter(directory: dDir)
                }

                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.tokenizer = tok
                    self.model = mdl
                    self.drafter = loadedDrafter
                    self.loadedDirectory = directory
                    self.status = .ready
                    self.refreshHardwareTelemetry()
                }
            } catch {
                Task { @MainActor [weak self] in
                    self?.status = .error(error.localizedDescription)
                }
            }
        }
    }

    public func unloadModel() {
        stopFlag.cancel()
        model?.close()
        model = nil
        tokenizer = nil
        drafter = nil
        loadedDirectory = nil
        status = .unloaded
        refreshHardwareTelemetry()
    }

    public func applyLiveRuntimeSettings() {
        guard let model else { return }
        try? model.setRouterMode(settings.routerMode.rawValue)
        model.kvMode = settings.kvMode
        model.coldStore?.setMaxCacheBytes(settings.coldCacheMB * 1024 * 1024)
        refreshHardwareTelemetry()
    }

    // MARK: - Session Management

    public func createNewSession() {
        let session = ChatSession(title: "新しいチャット")
        sessions.insert(session, at: 0)
        selectedSessionId = session.id
        saveSessions()
    }

    public func deleteSession(_ id: UUID) {
        sessions.removeAll { $0.id == id }
        if sessions.isEmpty {
            let fresh = ChatSession(title: "新しいチャット")
            sessions = [fresh]
        }
        if selectedSessionId == id {
            selectedSessionId = sessions.first?.id
        }
        saveSessions()
    }

    public func clearCurrentSession() {
        guard let id = selectedSessionId,
              let idx = sessions.firstIndex(where: { $0.id == id }) else { return }
        sessions[idx].messages.removeAll()
        sessions[idx].title = "新しいチャット"
        sessions[idx].updatedAt = Date()
        saveSessions()
    }

    // MARK: - Streaming Chat Generation

    public func stopGeneration() {
        stopFlag.cancel()
    }

    public func sendMessage(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !isBusy,
              let mdl = model, let tok = tokenizer else { return }

        if selectedSessionId == nil {
            createNewSession()
        }
        guard let sessionId = selectedSessionId,
              let sIdx = sessions.firstIndex(where: { $0.id == sessionId }) else { return }

        let userMsg = ChatMessage(role: .user, content: trimmed)
        sessions[sIdx].messages.append(userMsg)
        if sessions[sIdx].messages.count == 1 {
            sessions[sIdx].title = String(trimmed.prefix(28))
        }

        let assistantMsgId = UUID()
        let placeholder = ChatMessage(
            id: assistantMsgId,
            role: .assistant,
            content: "",
            thinking: "",
            routerModeUsed: settings.routerMode.rawValue,
            isStreaming: true
        )
        sessions[sIdx].messages.append(placeholder)
        sessions[sIdx].updatedAt = Date()
        saveSessions()

        applyLiveRuntimeSettings()

        // Build multi-turn ChatML history
        var turns: [Qwen4ChatTurn] = []
        let sys = settings.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !sys.isEmpty {
            turns.append(Qwen4ChatTurn(role: .system, content: sys))
        }
        for m in sessions[sIdx].messages where m.id != assistantMsgId {
            switch m.role {
            case .system:
                turns.append(Qwen4ChatTurn(role: .system, content: m.content))
            case .user:
                turns.append(Qwen4ChatTurn(role: .user, content: m.content))
            case .assistant:
                turns.append(Qwen4ChatTurn(
                    role: .assistant,
                    content: m.content,
                    reasoning: m.thinking.isEmpty ? nil : m.thinking
                ))
            }
        }

        let curSettings = self.settings
        let activeDrafter = (curSettings.useSpeculativeDrafter && curSettings.temperature <= 0.0) ? self.drafter : nil
        stopFlag.reset()
        let flag = self.stopFlag
        status = .prefilling(done: 0, total: 1)

        inferenceQueue.async { [weak self] in
            guard let self else { return }
            let promptIds = tok.encodeChatMessages(
                turns,
                reasoningEffort: curSettings.reasoningEffort,
                preserveThinking: false,
                addGenerationPrompt: true
            )
            let detok = tok.makeStreamingDetokenizer(startsInsideThinking: curSettings.reasoningEffort.isThinkingEnabled)

            Task { @MainActor [weak self] in
                self?.status = .prefilling(done: 0, total: promptIds.count)
            }

            do {
                let finalStats = try mdl.generateStream(
                    promptIds: promptIds,
                    maxTokens: curSettings.maxTokens,
                    temperature: curSettings.temperature,
                    topP: curSettings.topP,
                    topK: curSettings.topK,
                    eosIds: tok.eosTokenIds,
                    prefillChunkSize: curSettings.prefillChunkSize,
                    drafter: activeDrafter,
                    shouldStop: { flag.isCancelled },
                    onPrefillProgress: { done, total in
                        Task { @MainActor [weak self] in
                            guard let self else { return }
                            if done < total {
                                self.status = .prefilling(done: done, total: total)
                            } else {
                                self.status = .generating
                            }
                        }
                    },
                    onEvent: { event in
                        let delta = detok.push(event.tokenIds)
                        let st = event.stats
                        Task { @MainActor [weak self] in
                            guard let self else { return }
                            self.status = .generating
                            self.appendStreamDelta(
                                sessionId: sessionId,
                                messageId: assistantMsgId,
                                thinkingDelta: delta.thinkingDelta,
                                answerDelta: delta.answerDelta,
                                stats: st,
                                isDone: event.isDone
                            )
                        }
                    }
                )

                let tail = detok.finalize()
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.appendStreamDelta(
                        sessionId: sessionId,
                        messageId: assistantMsgId,
                        thinkingDelta: tail.thinkingDelta,
                        answerDelta: tail.answerDelta,
                        stats: finalStats,
                        isDone: true
                    )
                    self.status = .ready
                    self.saveSessions()
                }
            } catch {
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.appendStreamDelta(
                        sessionId: sessionId,
                        messageId: assistantMsgId,
                        thinkingDelta: "",
                        answerDelta: "\n[エラー: \(error.localizedDescription)]",
                        stats: nil,
                        isDone: true
                    )
                    self.status = .ready
                    self.saveSessions()
                }
            }
        }
    }

    private func appendStreamDelta(
        sessionId: UUID,
        messageId: UUID,
        thinkingDelta: String,
        answerDelta: String,
        stats: Qwen4StreamStats?,
        isDone: Bool
    ) {
        guard let sIdx = sessions.firstIndex(where: { $0.id == sessionId }),
              let mIdx = sessions[sIdx].messages.firstIndex(where: { $0.id == messageId }) else { return }

        if !thinkingDelta.isEmpty {
            sessions[sIdx].messages[mIdx].thinking += thinkingDelta
        }
        if !answerDelta.isEmpty {
            sessions[sIdx].messages[mIdx].content += answerDelta
        }
        if let stats {
            sessions[sIdx].messages[mIdx].tokensPerSecond = stats.decodeTokensPerSecond
            sessions[sIdx].messages[mIdx].promptTokens = stats.promptTokens
            sessions[sIdx].messages[mIdx].generatedTokens = stats.generatedTokens
            sessions[sIdx].messages[mIdx].flashMBPerToken = stats.flashReadMBPerToken
            sessions[sIdx].messages[mIdx].routerModeUsed = stats.activeRouterMode
            liveDecodeTPS = stats.decodeTokensPerSecond
            liveFlashMBPerTok = stats.flashReadMBPerToken
            liveMemoryGB = stats.memoryCurrentGB
            peakMemoryGB = stats.memoryPeakGB
            let totalCold = stats.coldExpertHits + stats.coldExpertMisses
            if totalCold > 0 {
                coldCacheHitRate = Double(stats.coldExpertHits) / Double(totalCold)
            }
        }
        if isDone {
            sessions[sIdx].messages[mIdx].isStreaming = false
            sessions[sIdx].updatedAt = Date()
        }
    }

    // MARK: - Persistence

    private func saveSettings() {
        if let data = try? JSONEncoder().encode(settings) {
            UserDefaults.standard.set(data, forKey: Self.settingsDefaultsKey)
        }
    }

    private func saveSessions() {
        if let data = try? JSONEncoder().encode(sessions) {
            try? data.write(to: sessionsFileURL, options: .atomic)
        }
    }

    private func loadSessions() {
        guard let data = try? Data(contentsOf: sessionsFileURL),
              let decoded = try? JSONDecoder().decode([ChatSession].self, from: data) else {
            return
        }
        self.sessions = decoded
    }
}
