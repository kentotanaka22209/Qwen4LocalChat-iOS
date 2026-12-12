import Foundation
import LookAtMyQuantQwen4

public struct ChatMessage: Identifiable, Codable, Sendable, Equatable {
    public enum Role: String, Codable, Sendable {
        case user
        case assistant
        case system
    }

    public var id: UUID
    public var role: Role
    public var content: String
    public var thinking: String
    public var createdAt: Date
    public var tokensPerSecond: Double?
    public var promptTokens: Int?
    public var generatedTokens: Int?
    public var flashMBPerToken: Double?
    public var routerModeUsed: String?
    public var isStreaming: Bool

    public init(
        id: UUID = UUID(),
        role: Role,
        content: String,
        thinking: String = "",
        createdAt: Date = Date(),
        tokensPerSecond: Double? = nil,
        promptTokens: Int? = nil,
        generatedTokens: Int? = nil,
        flashMBPerToken: Double? = nil,
        routerModeUsed: String? = nil,
        isStreaming: Bool = false
    ) {
        self.id = id
        self.role = role
        self.content = content
        self.thinking = thinking
        self.createdAt = createdAt
        self.tokensPerSecond = tokensPerSecond
        self.promptTokens = promptTokens
        self.generatedTokens = generatedTokens
        self.flashMBPerToken = flashMBPerToken
        self.routerModeUsed = routerModeUsed
        self.isStreaming = isStreaming
    }
}

public struct ChatSession: Identifiable, Codable, Sendable, Equatable {
    public var id: UUID
    public var title: String
    public var createdAt: Date
    public var updatedAt: Date
    public var messages: [ChatMessage]

    public init(
        id: UUID = UUID(),
        title: String = "新しいチャット",
        createdAt: Date = Date(),
        updatedAt: Date = Date(),
        messages: [ChatMessage] = []
    ) {
        self.id = id
        self.title = title
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.messages = messages
    }
}

public struct GenerationSettings: Codable, Sendable, Equatable {
    public var routerMode: Qwen4RouterMode = .stock
    public var reasoningEffort: Qwen4ReasoningEffort = .off
    public var kvMode: Qwen4KVMode = .q8_0
    public var coldCacheMB: Int = 256
    public var pleRamMB: Double = 0.0
    public var useSpeculativeDrafter: Bool = false
    public var temperature: Float = 0.6
    public var topP: Float = 0.95
    public var topK: Int = 20
    public var maxTokens: Int = 1024
    public var prefillChunkSize: Int = 128
    public var systemPrompt: String = ""

    public init() {}
}

public enum ModelSourceSelection: Codable, Sendable, Equatable {
    case managedDownload
    case externalBookmark
}

public enum ModelRequiredFiles {
    public static let defaultRepoId = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"
    public static let drafterRepoId = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-drafter"

    /// Complete required file list for `Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB` (`qwen4-packed-1-split`).
    public static let coreFiles: [String] = {
        var list = [
            "manifest.json",
            "config.json",
            "generation_config.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "luts.safetensors",
            "steering.safetensors",
            "embed_meta.json",
            "embed_packed.safetensors",
            "head_meta.json",
            "head_packed.safetensors",
            "ple_ngram_meta.json",
            "ple_ngram_meta.safetensors",
            "ple_ngram_index.bin",
            "ple_ngram.bin",
        ]
        for i in 0 ..< 40 {
            list.append(String(format: "layer_%02d_meta.json", i))
            list.append(String(format: "layer_%02d_packed.safetensors", i))
            list.append(String(format: "layer_%02d_cold.bin", i))
        }
        return list
    }()

    public static let drafterFiles: [String] = [
        "manifest.json",
        "config.json",
        "drafter_4bit.safetensors",
    ]

    /// Returns missing required filenames inside `directory`.
    public static func missingCoreFiles(in directory: URL) -> [String] {
        let fm = FileManager.default
        // Allow tokenizer.json as an alternative to vocab.json + merges.txt
        let hasTokenizerJson = fm.fileExists(atPath: directory.appending(path: "tokenizer.json").path)
        return coreFiles.filter { name in
            if hasTokenizerJson && (name == "vocab.json" || name == "merges.txt") {
                return false
            }
            return !fm.fileExists(atPath: directory.appending(path: name).path)
        }
    }

    public static func hasCompleteDrafter(in directory: URL) -> Bool {
        let fm = FileManager.default
        return drafterFiles.allSatisfy { fm.fileExists(atPath: directory.appending(path: $0).path) }
    }
}
