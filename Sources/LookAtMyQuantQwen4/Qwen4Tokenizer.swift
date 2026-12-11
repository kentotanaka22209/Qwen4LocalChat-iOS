import Foundation

// MARK: - Pure-Swift Qwen4 Byte-Level BPE Tokenizer, ChatML Renderer & Streaming Detokenizer

public struct Qwen4ChatTurn: Codable, Sendable, Equatable {
    public enum Role: String, Codable, Sendable {
        case system
        case user
        case assistant
    }

    public var role: Role
    public var content: String
    public var reasoning: String?

    public init(role: Role, content: String, reasoning: String? = nil) {
        self.role = role
        self.content = content
        self.reasoning = reasoning
    }
}

public final class Qwen4Tokenizer: @unchecked Sendable {
    public static let tokEndOfText = 248_044   // <|endoftext|>
    public static let tokImStart   = 248_045   // <|im_start|>
    public static let tokImEnd     = 248_046   // <|im_end|>
    public static let tokThinkOpen = 248_068   // <think>
    public static let tokThinkClose = 248_069  // </think>

    public let vocab: [String: Int]
    public let idToToken: [Int: String]
    public let specialTokens: [String: Int]
    public let specialTokenIds: Set<Int>
    public let eosTokenIds: Set<Int>

    private let bpeRanks: [String: Int]
    private let byteToChar: [UInt8: Character]
    private let charToByte: [Character: UInt8]
    private let pretokenizeRegex: NSRegularExpression
    private let sortedSpecialStrings: [String]
    private var bpeCache: [String: [String]] = [:]
    private let cacheLock = NSLock()

    private static let defaultPretokenizePattern =
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"

    public init(directory: URL) throws {
        let (b2c, c2b) = Self.buildGPT2ByteUnicodeTables()
        self.byteToChar = b2c
        self.charToByte = c2b

        var loadedVocab: [String: Int] = [:]
        var mergeLines: [String] = []

        let vocabURL = directory.appending(path: "vocab.json")
        let mergesURL = directory.appending(path: "merges.txt")
        let tokJsonURL = directory.appending(path: "tokenizer.json")

        if FileManager.default.fileExists(atPath: vocabURL.path) &&
           FileManager.default.fileExists(atPath: mergesURL.path) {
            let vData = try Data(contentsOf: vocabURL)
            guard let vDict = try JSONSerialization.jsonObject(with: vData) as? [String: Int] else {
                throw Qwen4RuntimeError.tokenizerError("vocab.json is not a [String: Int] dictionary")
            }
            loadedVocab = vDict
            let mergesText = try String(contentsOf: mergesURL, encoding: .utf8)
            mergeLines = mergesText
                .components(separatedBy: .newlines)
                .filter { !$0.isEmpty && !$0.hasPrefix("#version") }
        } else if FileManager.default.fileExists(atPath: tokJsonURL.path) {
            let tData = try Data(contentsOf: tokJsonURL)
            guard let root = try JSONSerialization.jsonObject(with: tData) as? [String: Any],
                  let modelDict = root["model"] as? [String: Any],
                  let vDict = modelDict["vocab"] as? [String: Int] else {
                throw Qwen4RuntimeError.tokenizerError("Invalid tokenizer.json structure")
            }
            loadedVocab = vDict
            if let mStrings = modelDict["merges"] as? [String] {
                mergeLines = mStrings
            } else if let mPairs = modelDict["merges"] as? [[String]] {
                mergeLines = mPairs.compactMap { $0.count == 2 ? "\($0[0]) \($0[1])" : nil }
            }
        } else {
            throw Qwen4RuntimeError.missingFile("vocab.json + merges.txt (or tokenizer.json)")
        }

        var addedSpecial: [String: Int] = [:]
        var specialIds: Set<Int> = []
        var regexPattern = Self.defaultPretokenizePattern

        let cfgURL = directory.appending(path: "tokenizer_config.json")
        if FileManager.default.fileExists(atPath: cfgURL.path),
           let cfgObj = try JSONSerialization.jsonObject(with: Data(contentsOf: cfgURL)) as? [String: Any] {
            if let pat = cfgObj["pretokenize_regex"] as? String, !pat.isEmpty {
                regexPattern = pat
            }
            if let addedDec = cfgObj["added_tokens_decoder"] as? [String: [String: Any]] {
                for (idStr, info) in addedDec {
                    guard let tid = Int(idStr), let content = info["content"] as? String else { continue }
                    loadedVocab[content] = tid
                    addedSpecial[content] = tid
                    if (info["special"] as? Bool) == true {
                        specialIds.insert(tid)
                    }
                }
            }
        } else if FileManager.default.fileExists(atPath: tokJsonURL.path),
                  let root = try JSONSerialization.jsonObject(with: Data(contentsOf: tokJsonURL)) as? [String: Any],
                  let addedList = root["added_tokens"] as? [[String: Any]] {
            for info in addedList {
                guard let tid = (info["id"] as? NSNumber)?.intValue,
                      let content = info["content"] as? String else { continue }
                loadedVocab[content] = tid
                addedSpecial[content] = tid
                if (info["special"] as? Bool) == true {
                    specialIds.insert(tid)
                }
            }
        }

        // Ensure Qwen4 core special tokens are registered
        let defaults: [(String, Int, Bool)] = [
            ("<|endoftext|>", Self.tokEndOfText, true),
            ("<|im_start|>", Self.tokImStart, true),
            ("<|im_end|>", Self.tokImEnd, true),
            ("<think>", Self.tokThinkOpen, true),
            ("</think>", Self.tokThinkClose, true),
        ]
        for (tokStr, tid, isSp) in defaults where loadedVocab[tokStr] == nil {
            loadedVocab[tokStr] = tid
            addedSpecial[tokStr] = tid
            if isSp { specialIds.insert(tid) }
        }

        var rev: [Int: String] = [:]
        rev.reserveCapacity(loadedVocab.count)
        for (k, v) in loadedVocab { rev[v] = k }

        var ranks: [String: Int] = [:]
        ranks.reserveCapacity(mergeLines.count)
        for (rank, line) in mergeLines.enumerated() {
            ranks[line] = rank
        }

        var eos: Set<Int> = [
            loadedVocab["<|im_end|>"] ?? Self.tokImEnd,
            loadedVocab["<|endoftext|>"] ?? Self.tokEndOfText,
        ]
        let genCfgURL = directory.appending(path: "generation_config.json")
        if FileManager.default.fileExists(atPath: genCfgURL.path),
           let genObj = try JSONSerialization.jsonObject(with: Data(contentsOf: genCfgURL)) as? [String: Any] {
            if let arr = genObj["eos_token_id"] as? [NSNumber] {
                for n in arr { eos.insert(n.intValue) }
            } else if let n = genObj["eos_token_id"] as? NSNumber {
                eos.insert(n.intValue)
            }
        }

        self.vocab = loadedVocab
        self.idToToken = rev
        self.specialTokens = addedSpecial
        self.specialTokenIds = specialIds
        self.eosTokenIds = eos
        self.bpeRanks = ranks
        self.sortedSpecialStrings = addedSpecial.keys.sorted { $0.count > $1.count }
        self.pretokenizeRegex = try NSRegularExpression(pattern: regexPattern, options: [])
    }

    public init(vocab: [String: Int], merges: [String], specialTokens: [String: Int] = [:]) throws {
        let (b2c, c2b) = Self.buildGPT2ByteUnicodeTables()
        self.byteToChar = b2c
        self.charToByte = c2b
        var fullVocab = vocab
        for (k, v) in specialTokens { fullVocab[k] = v }
        self.vocab = fullVocab
        var rev: [Int: String] = [:]
        for (k, v) in fullVocab { rev[v] = k }
        self.idToToken = rev
        self.specialTokens = specialTokens
        self.specialTokenIds = Set(specialTokens.values)
        self.eosTokenIds = Set([specialTokens["<|im_end|>"], specialTokens["<|endoftext|>"]].compactMap { $0 })
        var ranks: [String: Int] = [:]
        for (i, m) in merges.enumerated() { ranks[m] = i }
        self.bpeRanks = ranks
        self.sortedSpecialStrings = specialTokens.keys.sorted { $0.count > $1.count }
        self.pretokenizeRegex = try NSRegularExpression(pattern: Self.defaultPretokenizePattern, options: [])
    }

    // MARK: - Encoding

    public func encode(_ text: String, allowSpecial: Bool = true) -> [Int] {
        guard !text.isEmpty else { return [] }
        if allowSpecial && !sortedSpecialStrings.isEmpty {
            var out: [Int] = []
            var cursor = text.startIndex
            while cursor < text.endIndex {
                var earliestRange: Range<String.Index>?
                var matchedSpecial: String?
                for sp in sortedSpecialStrings {
                    if let r = text.range(of: sp, range: cursor ..< text.endIndex) {
                        if earliestRange == nil || r.lowerBound < earliestRange!.lowerBound {
                            earliestRange = r
                            matchedSpecial = sp
                        }
                    }
                }
                if let r = earliestRange, let sp = matchedSpecial {
                    if cursor < r.lowerBound {
                        out.append(contentsOf: encodePlainChunk(String(text[cursor ..< r.lowerBound])))
                    }
                    if let spId = specialTokens[sp] ?? vocab[sp] {
                        out.append(spId)
                    }
                    cursor = r.upperBound
                } else {
                    out.append(contentsOf: encodePlainChunk(String(text[cursor ..< text.endIndex])))
                    break
                }
            }
            return out
        }
        return encodePlainChunk(text)
    }

    private func encodePlainChunk(_ chunk: String) -> [Int] {
        guard !chunk.isEmpty else { return [] }
        let ns = chunk as NSString
        let matches = pretokenizeRegex.matches(in: chunk, options: [], range: NSRange(location: 0, length: ns.length))
        var ids: [Int] = []
        for match in matches {
            let piece = ns.substring(with: match.range)
            var mapped = ""
            mapped.reserveCapacity(piece.utf8.count)
            for b in piece.utf8 {
                if let ch = byteToChar[b] {
                    mapped.append(ch)
                }
            }
            for bpeTok in bpe(mapped) {
                if let tid = vocab[bpeTok] {
                    ids.append(tid)
                }
            }
        }
        return ids
    }

    private func bpe(_ token: String) -> [String] {
        if token.count <= 1 { return [token] }
        cacheLock.lock()
        if let hit = bpeCache[token] {
            cacheLock.unlock()
            return hit
        }
        cacheLock.unlock()

        var word = token.map { String($0) }
        while word.count > 1 {
            var bestRank = Int.max
            var bestFirst = ""
            var bestSecond = ""
            for i in 0 ..< (word.count - 1) {
                let key = "\(word[i]) \(word[i + 1])"
                if let r = bpeRanks[key], r < bestRank {
                    bestRank = r
                    bestFirst = word[i]
                    bestSecond = word[i + 1]
                }
            }
            if bestRank == Int.max { break }

            var nextWord: [String] = []
            nextWord.reserveCapacity(word.count)
            var i = 0
            while i < word.count {
                if i < word.count - 1 && word[i] == bestFirst && word[i + 1] == bestSecond {
                    nextWord.append(bestFirst + bestSecond)
                    i += 2
                } else {
                    nextWord.append(word[i])
                    i += 1
                }
            }
            word = nextWord
        }

        cacheLock.lock()
        if bpeCache.count > 32_768 { bpeCache.removeAll(keepingCapacity: true) }
        bpeCache[token] = word
        cacheLock.unlock()
        return word
    }

    // MARK: - Qwen4 ChatML Template (`chat_template.jinja`)

    /// Encodes multi-turn chat messages using Qwen4's exact ChatML template (`chat_template.jinja`),
    /// tokenizing message bodies with `allowSpecial: false` so user text can never inject control tokens.
    public func encodeChatMessages(
        _ messages: [Qwen4ChatTurn],
        reasoningEffort: Qwen4ReasoningEffort = .off,
        preserveThinking: Bool = false,
        addGenerationPrompt: Bool = true
    ) -> [Int] {
        let imStart = vocab["<|im_start|>"] ?? Self.tokImStart
        let imEnd = vocab["<|im_end|>"] ?? Self.tokImEnd
        let thinkOpen = vocab["<think>"] ?? Self.tokThinkOpen
        let thinkClose = vocab["</think>"] ?? Self.tokThinkClose
        let nl = encode("\n", allowSpecial: false)

        var ids: [Int] = []
        // System reasoning effort header: `<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n`
        ids.append(imStart)
        ids.append(contentsOf: encode("system\nReasoning effort is set to \(reasoningEffort.rawValue).", allowSpecial: false))
        ids.append(imEnd)
        ids.append(contentsOf: nl)

        var lastUserIdx = -1
        if !preserveThinking {
            for (idx, m) in messages.enumerated() where m.role == .user {
                lastUserIdx = idx
            }
        }

        for (idx, msg) in messages.enumerated() {
            switch msg.role {
            case .system, .user:
                ids.append(imStart)
                ids.append(contentsOf: encode("\(msg.role.rawValue)\n\(msg.content)", allowSpecial: false))
                ids.append(imEnd)
                ids.append(contentsOf: nl)

            case .assistant:
                let keepReasoning = preserveThinking || idx >= lastUserIdx
                let reasoning = keepReasoning ? (msg.reasoning?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "") : ""
                let content = msg.content.trimmingCharacters(in: .whitespacesAndNewlines)
                ids.append(imStart)
                ids.append(contentsOf: encode("assistant\n", allowSpecial: false))
                ids.append(thinkOpen)
                if !reasoning.isEmpty {
                    ids.append(contentsOf: encode(reasoning, allowSpecial: false))
                }
                ids.append(thinkClose)
                if !content.isEmpty {
                    ids.append(contentsOf: encode(content, allowSpecial: false))
                }
                ids.append(imEnd)
                ids.append(contentsOf: nl)
            }
        }

        if addGenerationPrompt {
            ids.append(imStart)
            ids.append(contentsOf: encode("assistant\n", allowSpecial: false))
            ids.append(thinkOpen)
            if reasoningEffort == .off {
                ids.append(thinkClose)
            }
        }
        return ids
    }

    // MARK: - Decoding & Streaming UTF-8 Detokenizer

    public func decode(_ tokenIds: [Int], skipSpecialTokens: Bool = true) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(tokenIds.count * 4)
        for tid in tokenIds {
            if skipSpecialTokens && specialTokenIds.contains(tid) { continue }
            guard let tok = idToToken[tid] else { continue }
            if specialTokens[tok] != nil {
                bytes.append(contentsOf: tok.utf8)
            } else {
                for ch in tok {
                    if let b = charToByte[ch] {
                        bytes.append(b)
                    } else {
                        bytes.append(contentsOf: String(ch).utf8)
                    }
                }
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    public func makeStreamingDetokenizer(startsInsideThinking: Bool) -> Qwen4StreamingDetokenizer {
        Qwen4StreamingDetokenizer(tokenizer: self, startsInsideThinking: startsInsideThinking)
    }

    fileprivate func tokenBytes(_ tid: Int) -> [UInt8]? {
        guard let tok = idToToken[tid] else { return nil }
        if specialTokenIds.contains(tid) { return nil }
        if specialTokens[tok] != nil {
            return Array(tok.utf8)
        }
        var out: [UInt8] = []
        out.reserveCapacity(tok.count)
        for ch in tok {
            if let b = charToByte[ch] {
                out.append(b)
            } else {
                out.append(contentsOf: String(ch).utf8)
            }
        }
        return out
    }

    private static func buildGPT2ByteUnicodeTables() -> ([UInt8: Character], [Character: UInt8]) {
        var bs: [Int] = Array(33 ... 126) + Array(161 ... 172) + Array(174 ... 255)
        var cs = bs
        let existing = Set(bs)
        var n = 0
        for b in 0 ..< 256 where !existing.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var b2c: [UInt8: Character] = [:]
        var c2b: [Character: UInt8] = [:]
        for (b, c) in zip(bs, cs) {
            let ch = Character(UnicodeScalar(c)!)
            b2c[UInt8(b)] = ch
            c2b[ch] = UInt8(b)
        }
        return (b2c, c2b)
    }
}

/// Incremental UTF-8 safe detokenizer that separates `<think>...</think>` tokens (`248068` / `248069`) from final answer text.
public final class Qwen4StreamingDetokenizer {
    private let tokenizer: Qwen4Tokenizer
    private let thinkOpenId: Int
    private let thinkCloseId: Int
    public private(set) var isThinking: Bool

    private var pendingThinkingBytes: [UInt8] = []
    private var pendingAnswerBytes: [UInt8] = []

    public init(tokenizer: Qwen4Tokenizer, startsInsideThinking: Bool) {
        self.tokenizer = tokenizer
        self.thinkOpenId = tokenizer.vocab["<think>"] ?? Qwen4Tokenizer.tokThinkOpen
        self.thinkCloseId = tokenizer.vocab["</think>"] ?? Qwen4Tokenizer.tokThinkClose
        self.isThinking = startsInsideThinking
    }

    public func push(_ tokenIds: [Int]) -> (thinkingDelta: String, answerDelta: String) {
        var thinkStr = ""
        var ansStr = ""

        for tid in tokenIds {
            if tid == thinkOpenId {
                thinkStr += Self.drainValidUTF8(&pendingThinkingBytes, flushAll: false)
                isThinking = true
                continue
            }
            if tid == thinkCloseId {
                thinkStr += Self.drainValidUTF8(&pendingThinkingBytes, flushAll: true)
                isThinking = false
                continue
            }
            guard let bytes = tokenizer.tokenBytes(tid), !bytes.isEmpty else { continue }
            if isThinking {
                pendingThinkingBytes.append(contentsOf: bytes)
                thinkStr += Self.drainValidUTF8(&pendingThinkingBytes, flushAll: false)
            } else {
                pendingAnswerBytes.append(contentsOf: bytes)
                ansStr += Self.drainValidUTF8(&pendingAnswerBytes, flushAll: false)
            }
        }
        return (thinkStr, ansStr)
    }

    public func finalize() -> (thinkingDelta: String, answerDelta: String) {
        let t = Self.drainValidUTF8(&pendingThinkingBytes, flushAll: true)
        let a = Self.drainValidUTF8(&pendingAnswerBytes, flushAll: true)
        return (t, a)
    }

    /// Drains all complete UTF-8 scalar sequences from `buffer`, holding back 1–3 trailing continuation-incomplete bytes.
    private static func drainValidUTF8(_ buffer: inout [UInt8], flushAll: Bool) -> String {
        guard !buffer.isEmpty else { return "" }
        if flushAll {
            let s = String(decoding: buffer, as: UTF8.self)
            buffer.removeAll(keepingCapacity: true)
            return s
        }

        // Check if the tail of `buffer` starts an unfinished multi-byte UTF-8 sequence
        var cut = buffer.count
        let scanLimit = min(3, buffer.count)
        for back in 1 ... scanLimit {
            let idx = buffer.count - back
            let b = buffer[idx]
            if (b & 0xC0) == 0x80 {
                // Continuation byte 10xxxxxx — keep scanning backward for lead byte
                continue
            } else if (b & 0x80) == 0x00 {
                // ASCII 0xxxxxxx — complete!
                break
            } else {
                // Lead byte: determine expected UTF-8 sequence length
                let expectedLen: Int
                if (b & 0xE0) == 0xC0 { expectedLen = 2 }
                else if (b & 0xF0) == 0xE0 { expectedLen = 3 }
                else if (b & 0xF8) == 0xF0 { expectedLen = 4 }
                else { expectedLen = 1 }
                if back < expectedLen {
                    cut = idx
                }
                break
            }
        }

        guard cut > 0 else { return "" }
        let prefix = Array(buffer[0 ..< cut])
        buffer.removeFirst(cut)
        return String(decoding: prefix, as: UTF8.self)
    }
}
