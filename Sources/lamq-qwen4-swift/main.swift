import Foundation
import LookAtMyQuantQwen4
import MLX

// Minimal macOS CLI runner for LookAtMyQuant Qwen4-35B-A3B (`qwen4-packed-1-split`)
enum LamqQwen4CLI {
    static func run() throws {
        var args = Array(CommandLine.arguments.dropFirst())
        guard !args.isEmpty else {
            print("""
            Usage: lamq-qwen4-swift <model_dir> [-p "prompt"] [--router-mode stock|fast] [--max-tokens 256] [--thinking] [--kv bf16|q8_0|q4_0]
            """)
            return
        }

        let modelPath = args.removeFirst()
        var prompt = "What is 17 times 23? Show the steps."
        var routerMode = "stock"
        var maxTokens = 256
        var thinking = false
        var kvMode: Qwen4KVMode = .q8_0
        var temp: Float = 0.0

        var i = 0
        while i < args.count {
            switch args[i] {
            case "-p", "--prompt":
                if i + 1 < args.count { prompt = args[i + 1]; i += 1 }
            case "--router-mode":
                if i + 1 < args.count { routerMode = args[i + 1]; i += 1 }
            case "--max-tokens":
                if i + 1 < args.count, let v = Int(args[i + 1]) { maxTokens = v; i += 1 }
            case "--temp":
                if i + 1 < args.count, let v = Float(args[i + 1]) { temp = v; i += 1 }
            case "--kv":
                if i + 1 < args.count, let m = Qwen4KVMode(rawValue: args[i + 1]) { kvMode = m; i += 1 }
            case "--thinking":
                thinking = true
            default:
                break
            }
            i += 1
        }

        let dir = URL(fileURLWithPath: modelPath)
        print("Loading Qwen4 model from \(dir.path) (router=\(routerMode), kv=\(kvMode.rawValue))...")
        let tokenizer = try Qwen4Tokenizer(directory: dir)
        let model = try Qwen4Model(
            directory: dir,
            routerMode: routerMode,
            kvMode: kvMode
        ) { pct, msg in
            let bar = Int(pct * 20)
            print(String(format: "\r[%@%@] %3.0f%% %@", String(repeating: "#", count: bar), String(repeating: "-", count: 20 - bar), pct * 100, msg), terminator: "")
            fflush(stdout)
        }
        print("")

        let effort: Qwen4ReasoningEffort = thinking ? .high : .off
        let promptIds = tokenizer.encodeChatMessages(
            [Qwen4ChatTurn(role: .user, content: prompt)],
            reasoningEffort: effort
        )
        let detok = tokenizer.makeStreamingDetokenizer(startsInsideThinking: thinking)

        var printedThinkHeader = false
        var printedAnswerHeader = false

        let stats = try model.generateStream(
            promptIds: promptIds,
            maxTokens: maxTokens,
            temperature: temp,
            eosIds: tokenizer.eosTokenIds
        ) { event in
            let (tDelta, aDelta) = detok.push(event.tokenIds)
            if !tDelta.isEmpty {
                if !printedThinkHeader {
                    print("\n[Thinking]\n", terminator: "")
                    printedThinkHeader = true
                }
                print(tDelta, terminator: "")
                fflush(stdout)
            }
            if !aDelta.isEmpty {
                if printedThinkHeader && !printedAnswerHeader {
                    print("\n\n[Answer]\n", terminator: "")
                    printedAnswerHeader = true
                }
                print(aDelta, terminator: "")
                fflush(stdout)
            }
        }
        let tail = detok.finalize()
        if !tail.thinkingDelta.isEmpty { print(tail.thinkingDelta, terminator: "") }
        if !tail.answerDelta.isEmpty { print(tail.answerDelta, terminator: "") }
        print("\n\n--- Stats ---")
        print(String(format: "Prompt: %d tokens (%.2f s, %.1f tok/s)", stats.promptTokens, stats.promptSeconds, stats.promptTokensPerSecond))
        print(String(format: "Decode: %d tokens (%.2f s, %.2f tok/s)", stats.generatedTokens, stats.decodeSeconds, stats.decodeTokensPerSecond))
        print(String(format: "Flash read: %.1f MB/tok (cold hits=%d, misses=%d)", stats.flashReadMBPerToken, stats.coldExpertHits, stats.coldExpertMisses))
        print(String(format: "Memory footprint: current=%.2f GB, peak=%.2f GB", stats.memoryCurrentGB, stats.memoryPeakGB))
    }
}

try LamqQwen4CLI.run()
