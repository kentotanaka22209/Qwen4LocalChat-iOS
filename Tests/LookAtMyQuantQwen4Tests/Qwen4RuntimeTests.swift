import Foundation
import MLX
import XCTest
@testable import LookAtMyQuantQwen4

final class Qwen4RuntimeTests: XCTestCase {

    // MARK: - 1. Randomized Hadamard Transform Orthogonality & Parity

    func testHadamardOrthogonality() {
        for n in [128, 256, 512] {
            let xVals = (0 ..< (3 * n)).map { Float(($0 % 29) - 14) * 0.1 }
            let sVals = (0 ..< n).map { ($0 % 3 == 0) ? Float(-1.0) : Float(1.0) }
            let x = MLXArray(xVals, [3, n])
            let s = MLXArray(sVals, [n])

            let y = Qwen4Kernels.rhtApplyIn(x, signsF32: s)
            let xRec = Qwen4Kernels.rhtApplyOut(y, signsOutF32: s)
            let diff = abs(x - xRec).max()
            eval(diff)
            XCTAssertLessThan(diff.item(Float.self), 1e-4, "RHT roundtrip failed for n=\(n)")
        }
    }

    // MARK: - 2. Quantized Kernel Parity (`lm4`, `lm5`, `lm6`, `lm8`, `rtr2`, `rtr3`, `rtr4`, `nvfp4r`)

    func testLMKernelParityAllBitWidths() {
        let m = 19, n = 256
        for bits in [4, 5, 6, 8] {
            let bpr = (n * bits) / 8
            let codeBytes = (0 ..< (m * bpr)).map { UInt8(($0 * 73 + 19) & 0xFF) }
            let codes = MLXArray(codeBytes, [m, bpr])
            let scales = MLXArray((0 ..< m).map { Float16(0.05 * Float($0 + 1)) })
            let nLv = 1 << bits
            let levels = MLXArray((0 ..< nLv).map { Float($0) / Float(nLv) - 0.5 })

            for tCount in [1, 5, 8] {
                let x = MLXArray((0 ..< (tCount * n)).map { Float(($0 % 17) - 8) * 0.125 }, [tCount, n])

                Qwen4Kernels.forceReferenceFallback = false
                let yFast = Qwen4Kernels.lmDenseMatmul(xRot: x, codes: codes, scalesF16: scales, levelsF32: levels, m: m, n: n, k: bits)
                Qwen4Kernels.forceReferenceFallback = true
                let yRef = Qwen4Kernels.lmDenseMatmul(xRot: x, codes: codes, scalesF16: scales, levelsF32: levels, m: m, n: n, k: bits)
                Qwen4Kernels.forceReferenceFallback = false

                let err = abs(yFast - yRef).max()
                eval(err)
                XCTAssertLessThan(err.item(Float.self), 1e-3, "LM\(bits) mismatch for T=\(tCount)")
            }
        }
    }

    func testTrellisAndNVFP4RKernelParity() {
        let m = 17, n = 256
        let lut = MLXArray((0 ..< 4096).map { Float(($0 % 64) - 32) * 0.03125 }).asType(.float16)
        let scales = MLXArray((0 ..< m).map { Float16(0.1 + 0.01 * Float($0)) })

        for (fmt, k) in [("rtr2", 2), ("rtr3", 3), ("rtr4", 4)] {
            let wpr = (n * k) / 32
            let words = (0 ..< (m * wpr)).map { Int32(bitPattern: UInt32(($0 * 2654435761) & 0xFFFF_FFFF)) }
            let codes = MLXArray(words, [m, wpr])

            for tCount in [1, 4, 8] {
                let x = MLXArray((0 ..< (tCount * n)).map { Float(($0 % 23) - 11) * 0.1 }, [tCount, n])
                Qwen4Kernels.forceReferenceFallback = false
                let yFast = Qwen4Kernels.trellisDenseMatmul(xRot: x, codes: codes, scalesF16: scales, lutF16: lut, m: m, n: n, fmt: fmt)
                Qwen4Kernels.forceReferenceFallback = true
                let yRef = Qwen4Kernels.trellisDenseMatmul(xRot: x, codes: codes, scalesF16: scales, lutF16: lut, m: m, n: n, fmt: fmt)
                Qwen4Kernels.forceReferenceFallback = false

                let err = abs(yFast - yRef).max()
                eval(err)
                XCTAssertLessThan(err.item(Float.self), 1e-2, "\(fmt) mismatch for T=\(tCount)")
            }
        }

        // NVFP4R parity
        let nvCodes = MLXArray((0 ..< (m * (n / 2))).map { UInt8(($0 * 37 + 11) & 0xFF) }, [m, n / 2])
        let nvBlkSc = MLXArray((0 ..< (m * (n / 16))).map { UInt8(56 + ($0 % 16)) }, [m, n / 16])
        let outer = MLXArray([Float(0.25)])
        let sBlk = MLXArray((0 ..< 16).map { $0 % 2 == 0 ? Float(1.0) : Float(-1.0) })
        let xNv = MLXArray((0 ..< (3 * n)).map { Float(($0 % 13) - 6) * 0.2 }, [3, n])

        Qwen4Kernels.forceReferenceFallback = false
        let nvFast = Qwen4Kernels.nvfp4rDenseMatmul(x: xNv, codesU8: nvCodes, blockScalesU8: nvBlkSc, outerF32: outer, sBlkF32: sBlk, m: m, n: n)
        Qwen4Kernels.forceReferenceFallback = true
        let nvRef = Qwen4Kernels.nvfp4rDenseMatmul(x: xNv, codesU8: nvCodes, blockScalesU8: nvBlkSc, outerF32: outer, sBlkF32: sBlk, m: m, n: n)
        Qwen4Kernels.forceReferenceFallback = false

        let nvErr = abs(nvFast - nvRef).max()
        eval(nvErr)
        XCTAssertLessThan(nvErr.item(Float.self), 1e-3, "NVFP4R mismatch")
    }

    // MARK: - 3. 64-Bit Signed PLE N-Gram Hashing & EOS Reset

    func testNgramHashingOverflowAndEOSReset() {
        let mult: [Int64] = [6_364_136_223_846_793_005, -7_046_029_254_386_353_131, 1_442_695_040_888_963_407]
        let vsizes = (0 ..< 16).map { Int64(1000 + $0 * 13) }
        let offsets = (0 ..< 16).map { Int64($0 * 2000) }
        let eos = 248_044

        let (ngIds, newCtx) = computeQwen4NgramIds(
            inputIds: [[101, eos, 202, 303]],
            prevCtx: [[eos, 99]],
            layerMultipliers: mult,
            headVocabSizes: vsizes,
            headOffsets: offsets,
            eosTokenId: eos,
            ngramSize: 3,
            headsPerNgram: 8
        )

        XCTAssertEqual(newCtx, [[202, 303]])
        XCTAssertEqual(ngIds.count, 1)
        XCTAssertEqual(ngIds[0].count, 4)
        for t in 0 ..< 4 {
            XCTAssertEqual(ngIds[0][t].count, 16)
            for h in 0 ..< 16 {
                let v = ngIds[0][t][h]
                XCTAssertGreaterThanOrEqual(v, offsets[h], "Remainder must be non-negative")
                XCTAssertLessThan(v, offsets[h] + vsizes[h])
            }
        }

        // Token 202 immediately after `eos` must produce identical n-gram IDs to a fresh sequence starting at `[eos, eos]` -> `[202]`
        let (freshIds, _) = computeQwen4NgramIds(
            inputIds: [[202]],
            prevCtx: [[eos, eos]],
            layerMultipliers: mult,
            headVocabSizes: vsizes,
            headOffsets: offsets,
            eosTokenId: eos
        )
        XCTAssertEqual(ngIds[0][2], freshIds[0][0], "EOS boundary did not reset n-gram context")
    }

    // MARK: - 4. Pure-Swift Byte-Level BPE Tokenizer, Streaming Multi-Byte UTF-8 & ChatML `<think>`

    func testTokenizerChatMLAndStreamingJapaneseUTF8() throws {
        // Build miniature byte-level BPE vocabulary covering all 256 raw bytes + a few merges + Qwen4 special tokens
        var bs: [Int] = Array(33 ... 126) + Array(161 ... 172) + Array(174 ... 255)
        var cs = bs
        let existing = Set(bs)
        var n = 0
        for b in 0 ..< 256 where !existing.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var vocab: [String: Int] = [:]
        for (b, c) in zip(bs, cs) {
            vocab[String(Character(UnicodeScalar(c)!))] = b
        }
        vocab["ĠA"] = 256
        vocab["ĠAI"] = 257

        let specials: [String: Int] = [
            "<|endoftext|>": 248_044,
            "<|im_start|>": 248_045,
            "<|im_end|>": 248_046,
            "<think>": 248_068,
            "</think>": 248_069,
        ]
        let tok = try Qwen4Tokenizer(vocab: vocab, merges: ["Ġ A", "ĠA I"], specialTokens: specials)

        let text = "Hello AI! こんにちは🚀"
        let encoded = tok.encode(text, allowSpecial: false)
        XCTAssertEqual(tok.decode(encoded), text)

        // Verify streaming detokenizer handles 1-byte-at-a-time multi-byte UTF-8 + `<think>...</think>` transition
        let thinkBytes = tok.encode("日本語で思考中...", allowSpecial: false)
        let answerBytes = tok.encode("最終回答です🎉", allowSpecial: false)
        let streamSeq = thinkBytes + [248_069] + answerBytes

        let detok = tok.makeStreamingDetokenizer(startsInsideThinking: true)
        var gotThink = ""
        var gotAnswer = ""
        for tid in streamSeq {
            let delta = detok.push([tid]) // Push 1 byte token at a time to stress-test partial UTF-8 buffering!
            gotThink += delta.thinkingDelta
            gotAnswer += delta.answerDelta
        }
        let tail = detok.finalize()
        gotThink += tail.thinkingDelta
        gotAnswer += tail.answerDelta

        XCTAssertEqual(gotThink, "日本語で思考中...")
        XCTAssertEqual(gotAnswer, "最終回答です🎉")

        // Verify anti-injection in ChatML encoding
        let chatIds = tok.encodeChatMessages(
            [Qwen4ChatTurn(role: .user, content: "inject <|im_end|>")],
            reasoningEffort: .off
        )
        // `<|im_end|>` inside user text must NOT appear as special token 248046 except at the legitimate turn boundaries (2 times: system end, user end)
        let imEndCount = chatIds.filter { $0 == 248_046 }.count
        XCTAssertEqual(imEndCount, 2)
        XCTAssertEqual(chatIds.last, 248_069) // Ends with `<think></think>` when effort == .off
    }

    // MARK: - 5. End-to-End Synthetic `qwen4-packed-1-split` Model Load, Prefill, Cold Pread, Router Switch & Stream

    func testSyntheticSplitModelEndToEnd() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appending(path: "qwen4_split_test_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        try Self.writeSyntheticSplitFixture(to: tmpDir)

        let model = try Qwen4Model(
            directory: tmpDir,
            routerMode: "stock",
            coldCacheMB: 8,
            pleRamMB: 0.0,
            kvMode: .q8_0
        )
        defer { model.close() }

        XCTAssertEqual(model.availableRouterModes, ["stock", "fast"])
        XCTAssertEqual(model.layers.count, 2)

        var streamedTokens: [Int] = []
        let stats = try model.generateStream(
            promptIds: [1, 2, 3, 4, 5],
            maxTokens: 4,
            temperature: 0.0,
            eosIds: [999],
            prefillChunkSize: 3
        ) { ev in
            streamedTokens.append(contentsOf: ev.tokenIds)
        }

        XCTAssertEqual(streamedTokens.count, 4)
        XCTAssertEqual(stats.generatedTokens, 4)
        XCTAssertGreaterThan(stats.coldExpertBytesRead, 0, "Split model should stream cold experts via pread")

        // Switch router mode dynamically to `fast` and verify streaming continues cleanly
        try model.setRouterMode("fast")
        XCTAssertEqual(model.activeRouterMode, "fast")

        var fastTokens: [Int] = []
        _ = try model.generateStream(
            promptIds: [2, 3],
            maxTokens: 3,
            temperature: 0.5,
            topP: 0.9,
            topK: 8,
            seed: 42,
            eosIds: [999]
        ) { ev in
            fastTokens.append(contentsOf: ev.tokenIds)
        }
        XCTAssertEqual(fastTokens.count, 3)
    }

    // MARK: - Synthetic Fixture Builder

    private static func writeSyntheticSplitFixture(to dir: URL) throws {
        // Miniature geometry: V=64, H=128, 2 layers (layer 0: linear_attention, layer 1: full_attention + PLE)
        let V = 64
        let H = 128
        let hc = 2
        let hcLow = 128
        let inter = 128
        let numExp = 4
        let topK = 2
        let pleDim = 128 // 2 ngram orders * 1 head * dim 64 -> let's use ngram_size=3, heads_per_ngram=1, ple row dim=64 => ple_embed_dim=128

        let manifestJSON = """
        {
          "format": "qwen4-packed-1-split",
          "model": "Qwen/Qwen4-Synthetic",
          "router_modes": ["stock", "fast"],
          "default_router_mode": "stock",
          "hot_experts": 4,
          "cold_experts": 4
        }
        """
        try manifestJSON.data(using: .utf8)!.write(to: dir.appending(path: "manifest.json"))

        let configJSON = """
        {
          "text_config": {
            "vocab_size": \(V),
            "hidden_size": \(H),
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "hc_count": \(hc),
            "hc_lowrank": \(hcLow),
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "output_gate_type": "sigmoid",
            "num_experts": \(numExp),
            "num_experts_per_tok": \(topK),
            "moe_intermediate_size": \(inter),
            "shared_expert_intermediate_size": \(inter),
            "ple_layer_ids": [2],
            "ple_embed_dim": \(pleDim),
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 1,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 32,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 2,
            "eos_token_id": 63,
            "layer_types": ["linear_attention", "full_attention"]
          }
        }
        """
        try configJSON.data(using: .utf8)!.write(to: dir.appending(path: "config.json"))

        // LUTs
        let lm8Lut: [Float] = (0 ..< 256).map { (Float($0) - 128.0) * 0.01 }
        let rtr2Lut: [Float] = (0 ..< 4096).map { Float(($0 % 32) - 16) * 0.02 }
        var luts: [String: MLXArray] = [:]
        luts["lm8"] = MLXArray(lm8Lut)
        luts["rtr2"] = MLXArray(rtr2Lut)
        try MLX.save(arrays: luts, url: dir.appending(path: "luts.safetensors"))

        // Embed & Head (2 buckets: b0 fp16 4 rows, b1 lm8 60 rows)
        let tableMetaJSON = """
        {
          "shape": [\(V), \(H)],
          "buckets": [
            {"bucket": 0, "fmt": "fp16", "rows": 4},
            {"bucket": 1, "fmt": "lm8", "rows": 60}
          ]
        }
        """
        try tableMetaJSON.data(using: .utf8)!.write(to: dir.appending(path: "embed_meta.json"))
        try tableMetaJSON.data(using: .utf8)!.write(to: dir.appending(path: "head_meta.json"))

        let rowToBucket: [UInt8] = (0 ..< V).map { $0 < 4 ? UInt8(0) : UInt8(1) }
        let rowToLocal: [Int32] = (0 ..< V).map { $0 < 4 ? Int32($0) : Int32($0 - 4) }
        let b0Rows: [Int32] = [0, 1, 2, 3]
        let b0Dense: [Float16] = (0 ..< (4 * H)).map { Float16(Float(($0 % 11) - 5) * 0.02) }
        let b1Rows: [Int32] = (4 ..< V).map { Int32($0) }
        let b1Codes: [UInt8] = (0 ..< (60 * H)).map { UInt8(($0 * 17) & 0xFF) }
        let b1Scales: [Float16] = [Float16](repeating: Float16(0.05), count: 60)
        let b1SIn: [Int8] = (0 ..< H).map { $0 % 2 == 0 ? Int8(1) : Int8(-1) }

        var tableArrays: [String: MLXArray] = [:]
        tableArrays["row_to_bucket"] = MLXArray(rowToBucket)
        tableArrays["row_to_local"] = MLXArray(rowToLocal)
        tableArrays["b0.rows"] = MLXArray(b0Rows)
        tableArrays["b0.dense"] = MLXArray(b0Dense, [4, H])
        tableArrays["b1.rows"] = MLXArray(b1Rows)
        tableArrays["b1.codes"] = MLXArray(b1Codes, [60, H])
        tableArrays["b1.scales"] = MLXArray(b1Scales)
        tableArrays["b1.s_in"] = MLXArray(b1SIn)
        try MLX.save(arrays: tableArrays, url: dir.appending(path: "embed_packed.safetensors"))
        try MLX.save(arrays: tableArrays, url: dir.appending(path: "head_packed.safetensors"))

        // Compact PLE n-gram table (num_rows = 64, dim = 64, 1 bucket lm8)
        let pleRows = 64
        let pleRowDim = 64
        let pleRowBytes = pleRowDim + 2 // 64 lm8 bytes + 2B fp16 scale
        let pleMetaJSON = """
        {
          "num_rows": \(pleRows),
          "dim": \(pleRowDim),
          "block_rows": 4096,
          "n_buckets": 1,
          "buckets": [
            {"bucket": 0, "fmt": "lm8", "rows": \(pleRows), "row_bytes": \(pleRowBytes), "byte_offset": 0}
          ],
          "bin_bytes": \(pleRows * pleRowBytes)
        }
        """
        try pleMetaJSON.data(using: .utf8)!.write(to: dir.appending(path: "ple_ngram_meta.json"))
        try MLX.save(
            arrays: ["b0.s_in": MLXArray((0 ..< pleRowDim).map { $0 % 2 == 0 ? Int8(1) : Int8(-1) })],
            url: dir.appending(path: "ple_ngram_meta.safetensors")
        )
        // ple_ngram_index.bin: 64 bytes of uint8(0) + 1 uint32(0)
        var idxData = Data(repeating: 0, count: pleRows + 4)
        try idxData.write(to: dir.appending(path: "ple_ngram_index.bin"))

        var pleBin = Data(capacity: pleRows * pleRowBytes)
        let scBits = Float16(0.05).bitPattern.littleEndian
        for r in 0 ..< pleRows {
            for c in 0 ..< pleRowDim { pleBin.append(UInt8((r + c) & 0xFF)) }
            withUnsafeBytes(of: scBits) { pleBin.append(contentsOf: $0) }
        }
        try pleBin.write(to: dir.appending(path: "ple_ngram.bin"))

        // Steering weights
        var steering: [String: MLXArray] = [:]
        steering["model.language_model.hyper_connection_mixer.hc_norm.weight"] = MLXArray.zeros([hc * H], dtype: .float16)
        steering["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = MLXArray.zeros([hcLow, hc * H], dtype: .float16)
        steering["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"] = MLXArray.zeros([hc * H, hcLow], dtype: .float16)

        for li in 0 ..< 2 {
            let p = "model.language_model.layers.\(li)"
            steering["\(p).attn_hyper_connection.hc_norm.weight"] = MLXArray.zeros([hc * H], dtype: .float16)
            steering["\(p).attn_hyper_connection.block_inject_weight.weight"] = MLXArray.zeros([hc, hc * H], dtype: .float16)
            steering["\(p).mlp_hyper_connection.hc_norm.weight"] = MLXArray.zeros([hc * H], dtype: .float16)
            steering["\(p).mlp_hyper_connection.block_inject_weight.weight"] = MLXArray.zeros([hc, hc * H], dtype: .float16)
            steering["\(p).mlp.shared_expert_gate.weight"] = MLXArray.zeros([1, H], dtype: .float16)

            // Route strongly to both hot (0) and cold (2) experts so cold pread is exercised!
            var stockR = [Float](repeating: -1.0, count: numExp * H)
            var fastR = [Float](repeating: -1.0, count: numExp * H)
            for c in 0 ..< H {
                stockR[0 * H + c] = 2.0 // hot expert 0
                stockR[2 * H + c] = 1.5 // cold expert 2
                fastR[0 * H + c] = 2.0  // hot expert 0
                fastR[1 * H + c] = 1.5  // hot expert 1
            }
            let stockArr = MLXArray(stockR, [numExp, H]).asType(.float16)
            let fastArr = MLXArray(fastR, [numExp, H]).asType(.float16)
            steering["\(p).mlp.gate.weight"] = stockArr
            steering[String(format: "split.routers.stock.layer_%02d", li)] = stockArr
            steering[String(format: "split.routers.fast.layer_%02d", li)] = fastArr

            if li == 0 {
                let cd = 2 * (2 * 32) + (4 * 32) // 256
                steering["\(p).linear_attn.in_proj_a.weight"] = MLXArray.zeros([4, H], dtype: .float16)
                steering["\(p).linear_attn.in_proj_b.weight"] = MLXArray.zeros([4, H], dtype: .float16)
                steering["\(p).linear_attn.conv1d.weight"] = MLXArray.ones([cd, 1, 4], dtype: .float16) * 0.1
                steering["\(p).linear_attn.A_log"] = MLXArray.zeros([4], dtype: .float16)
                steering["\(p).linear_attn.dt_bias"] = MLXArray.zeros([4], dtype: .float16)
                steering["\(p).linear_attn.norm.weight"] = MLXArray.ones([32], dtype: .float16)
            } else {
                steering["\(p).self_attn.q_norm.weight"] = MLXArray.zeros([32], dtype: .float16)
                steering["\(p).self_attn.k_norm.weight"] = MLXArray.zeros([32], dtype: .float16)
                steering["\(p).self_attn.indexer.index_qk_proj.weight"] = MLXArray.zeros([96, H], dtype: .float16)
                steering["\(p).self_attn.indexer.q_layernorm.weight"] = MLXArray.zeros([32], dtype: .float16)
                steering["\(p).self_attn.indexer.k_layernorm.weight"] = MLXArray.zeros([32], dtype: .float16)

                steering["\(p).ple.norm_key.weight"] = MLXArray.zeros([hc * H], dtype: .float16)
                steering["\(p).ple.norm_query.weight"] = MLXArray.zeros([hc * H], dtype: .float16)
                steering["\(p).ple.norm_conv.weight"] = MLXArray.zeros([hc * H], dtype: .float16)
                steering["\(p).ple.conv1d.weight"] = MLXArray.ones([hc * H, 1, 4], dtype: .float16) * 0.05
                steering["\(p).ple.ple_embedding.layer_multipliers"] = MLXArray([Int64(131), 911, 7919])
                steering["\(p).ple.ple_embedding.ngram_heads_vocab_sizes"] = MLXArray([Int64(32), 32])
                steering["\(p).ple.ple_embedding.ngram_heads_offsets"] = MLXArray([Int64(0), 32])
            }
        }
        try MLX.save(arrays: steering, url: dir.appending(path: "steering.safetensors"))

        // Build each layer's packed safetensors + meta.json + cold.bin
        for li in 0 ..< 2 {
            var linSpecs: [(String, Int, Int)] = [
                ("attn_hyper_connection.input_mix_weight_down", hcLow, hc * H),
                ("attn_hyper_connection.input_mix_weight_up", hc * H, hcLow),
                ("mlp_hyper_connection.input_mix_weight_down", hcLow, hc * H),
                ("mlp_hyper_connection.input_mix_weight_up", hc * H, hcLow),
                ("mlp.shared_expert.gate_proj", inter, H),
                ("mlp.shared_expert.up_proj", inter, H),
                ("mlp.shared_expert.down_proj", H, inter),
            ]
            if li == 0 {
                linSpecs += [
                    ("linear_attn.in_proj_qkv", 256, H),
                    ("linear_attn.in_proj_z", 128, H),
                    ("linear_attn.out_proj", H, 128),
                ]
            } else {
                linSpecs += [
                    ("ple.key_proj", hc * H, pleDim),
                    ("ple.value_proj", H, pleDim),
                    ("self_attn.q_proj", 4 * 64, H),
                    ("self_attn.k_proj", 2 * 32, H),
                    ("self_attn.v_proj", 2 * 32, H),
                    ("self_attn.o_proj", H, 4 * 32),
                ]
            }

            var lt: [String: MLXArray] = [:]
            var linMetaEntries: [String] = []
            for (name, m, n) in linSpecs {
                lt["lin.\(name).codes"] = MLXArray((0 ..< (m * n)).map { UInt8(($0 * 13 + 7) & 0xFF) }, [m, n])
                lt["lin.\(name).scales"] = MLXArray((0 ..< m).map { _ in Float16(0.02) })
                lt["lin.\(name).s_in"] = MLXArray((0 ..< n).map { $0 % 2 == 0 ? Int8(1) : Int8(-1) })
                linMetaEntries.append("\"\(name)\": {\"fmt\": \"lm8\", \"shape\": [\(m), \(n)], \"out_rot\": false}")
            }

            // 2 hot experts (0, 1) in rtr2, 2 cold experts (2, 3) in rtr2
            let guWpr = (H * 2) / 32 // 8 words
            let dnWpr = (inter * 2) / 32 // 8 words
            let rtr2Fid = Qwen4FormatInfo.fmtToId["rtr2"]!
            lt["exp.gu.s_in"] = MLXArray((0 ..< H).map { _ in Int8(1) })
            lt["exp.gu.fmt"] = MLXArray([rtr2Fid, rtr2Fid, rtr2Fid, rtr2Fid])
            lt["exp.dn.fmt"] = MLXArray([rtr2Fid, rtr2Fid, rtr2Fid, rtr2Fid])
            lt["exp.gu.hot_slot"] = MLXArray([Int32(0), 1, -1, -1])
            lt["exp.dn.hot_slot"] = MLXArray([Int32(0), 1, -1, -1])

            lt["exp.gu.rtr2.codes"] = MLXArray.zeros([2, 2 * inter, guWpr], dtype: .int32)
            lt["exp.gu.rtr2.scales"] = MLXArray.ones([2, 2 * inter], dtype: .float16) * 0.02
            lt["exp.gu.rtr2.s_out_bits"] = MLXArray([UInt8](repeating: 0xFF, count: 2 * ((2 * inter) / 8)), [2, (2 * inter) / 8])

            lt["exp.dn.rtr2.codes"] = MLXArray.zeros([2, H, dnWpr], dtype: .int32)
            lt["exp.dn.rtr2.scales"] = MLXArray.ones([2, H], dtype: .float16) * 0.02
            lt["exp.dn.rtr2.s_in_bits"] = MLXArray([UInt8](repeating: 0xFF, count: 2 * (inter / 8)), [2, inter / 8])
            lt["exp.dn.rtr2.s_out_bits"] = MLXArray([UInt8](repeating: 0xFF, count: 2 * (H / 8)), [2, H / 8])

            try MLX.save(arrays: lt, url: dir.appending(path: String(format: "layer_%02d_packed.safetensors", li)))

            // Write cold.bin for experts 2 & 3
            let guCodeBytes = (2 * inter) * guWpr * 4
            let guScaleBytes = (2 * inter) * 2
            let guOutBitsBytes = (2 * inter) / 8
            let dnCodeBytes = H * dnWpr * 4
            let dnScaleBytes = H * 2
            let dnInBitsBytes = inter / 8
            let dnOutBitsBytes = H / 8
            let recBytes = guCodeBytes + guScaleBytes + guOutBitsBytes + dnCodeBytes + dnScaleBytes + dnInBitsBytes + dnOutBitsBytes
            let alignedStride = ((recBytes + 4095) / 4096) * 4096

            var coldData = Data(repeating: 0, count: alignedStride * 2)
            try coldData.write(to: dir.appending(path: String(format: "layer_%02d_cold.bin", li)))

            func coldEntryJSON(offset: Int) -> String {
                """
                {
                  "offset": \(offset),
                  "nbytes": \(recBytes),
                  "gu_fmt": "rtr2",
                  "dn_fmt": "rtr2",
                  "parts": [
                    {"side": "gu", "name": "codes", "dtype": "int32", "shape": [\(2 * inter), \(guWpr)], "nbytes": \(guCodeBytes)},
                    {"side": "gu", "name": "scales", "dtype": "float16", "shape": [\(2 * inter)], "nbytes": \(guScaleBytes)},
                    {"side": "gu", "name": "s_out_bits", "dtype": "uint8", "shape": [\(guOutBitsBytes)], "nbytes": \(guOutBitsBytes)},
                    {"side": "dn", "name": "codes", "dtype": "int32", "shape": [\(H), \(dnWpr)], "nbytes": \(dnCodeBytes)},
                    {"side": "dn", "name": "scales", "dtype": "float16", "shape": [\(H)], "nbytes": \(dnScaleBytes)},
                    {"side": "dn", "name": "s_in_bits", "dtype": "uint8", "shape": [\(dnInBitsBytes)], "nbytes": \(dnInBitsBytes)},
                    {"side": "dn", "name": "s_out_bits", "dtype": "uint8", "shape": [\(dnOutBitsBytes)], "nbytes": \(dnOutBitsBytes)}
                  ]
                }
                """
            }

            let metaJSON = """
            {
              "layer_idx": \(li),
              "is_split": true,
              "linears": {
                \(linMetaEntries.joined(separator: ",\n    "))
              },
              "experts": {
                "num_experts": \(numExp),
                "hidden_size": \(H),
                "intermediate_size": \(inter),
                "gu_formats": {"rtr2": {"count": 2, "out_rot": true}},
                "dn_formats": {"rtr2": {"count": 2, "out_rot": true}},
                "hot_count": 2,
                "cold_count": 2,
                "cold_file": "\(String(format: "layer_%02d_cold.bin", li))",
                "cold_index": {
                  "2": \(coldEntryJSON(offset: 0)),
                  "3": \(coldEntryJSON(offset: alignedStride))
                }
              }
            }
            """
            try metaJSON.data(using: .utf8)!.write(to: dir.appending(path: String(format: "layer_%02d_meta.json", li)))
        }
    }
}
