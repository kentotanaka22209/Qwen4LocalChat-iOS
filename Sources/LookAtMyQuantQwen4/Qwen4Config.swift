import Foundation

// MARK: - Packed Checkpoint Format Constants & IDs

public enum Qwen4FormatInfo {
    /// On-disk format IDs used by `qwen4-packed-1` and `qwen4-packed-1-split` (`exp.gu.fmt` / `exp.dn.fmt`).
    public static let fmtToId: [String: UInt8] = [
        "rtr1": 0, "rtr2": 1, "rtr3": 2, "rtr4": 3,
        "lm4": 4, "lm5": 5, "lm6": 6, "lm8": 7,
        "nvfp4r": 8, "fp16": 9, "mean": 10,
        "rtr1p5": 11, "rtr2p25": 12, "rtr2p5": 13, "rtr2p75": 14, "rtr3p5": 15, "rtr5": 16,
    ]

    public static let idToFmt: [UInt8: String] = {
        var out: [UInt8: String] = [:]
        for (k, v) in fmtToId { out[v] = k }
        return out
    }()

    public static let periodicRtrKSeq: [String: [Int]] = [
        "rtr1": [1], "rtr2": [2], "rtr3": [3], "rtr4": [4],
        "rtr1p5": [1, 2], "rtr2p25": [2, 2, 2, 3], "rtr2p5": [2, 3],
        "rtr2p75": [2, 3, 3, 3], "rtr3p5": [3, 4], "rtr5": [5],
    ]

    public static let e2m1Table: [Float] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ]

    public static let e4m3Table: [Float] = {
        var t = [Float](repeating: 0, count: 256)
        for b in 0 ..< 256 {
            let sign: Float = (b & 0x80) != 0 ? -1.0 : 1.0
            let exp = (b >> 3) & 0xF
            let mant = b & 0x7
            if exp == 15 && mant == 7 {
                t[b] = 0.0
            } else if exp == 0 {
                t[b] = sign * (Float(mant) / 8.0) * pow(2.0, -6.0)
            } else {
                t[b] = sign * (1.0 + Float(mant) / 8.0) * pow(2.0, Float(exp - 7))
            }
        }
        return t
    }()

    public static func isRtr(_ fmt: String) -> Bool {
        periodicRtrKSeq[fmt] != nil
    }

    public static func uniformRtrBits(_ fmt: String) -> Int? {
        guard let seq = periodicRtrKSeq[fmt], seq.count == 1, seq[0] <= 4 else { return nil }
        return seq[0]
    }

    public static func lmBits(_ fmt: String) -> Int? {
        guard fmt.hasPrefix("lm"), let b = Int(fmt.dropFirst(2)), [4, 5, 6, 8].contains(b) else {
            return nil
        }
        return b
    }

    /// Unpacks bit-packed +/-1 sign array `uint8[..., (n + 7)/8]` (little-endian bit order) into `Float` +/-1.0.
    public static func unpackSigns(_ packedBytes: [UInt8], rowCount: Int, width: Int) -> [Float] {
        let bytesPerRow = (width + 7) / 8
        precondition(packedBytes.count >= rowCount * bytesPerRow)
        var out = [Float](repeating: 1.0, count: rowCount * width)
        for r in 0 ..< rowCount {
            let rowByteBase = r * bytesPerRow
            let rowOutBase = r * width
            for col in 0 ..< width {
                let byteVal = packedBytes[rowByteBase + (col >> 3)]
                let bit = (byteVal >> (col & 7)) & 1
                out[rowOutBase + col] = bit != 0 ? 1.0 : -1.0
            }
        }
        return out
    }
}

// MARK: - Router & KV Cache Modes

public enum Qwen4RouterMode: String, CaseIterable, Codable, Sendable, Identifiable {
    /// Highest quality routing (85.17% combined accuracy on Qwen4-35B-A3B 3.5+10.6GB split).
    case stock
    /// Reduced storage traffic routing (59.3 MB/token cold flash reads — 2.4x less I/O).
    case fast

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .stock: return "Stock (高精度 85.2%)"
        case .fast: return "Fast (省I/O 2.4x高速)"
        }
    }
}

public enum Qwen4KVMode: String, CaseIterable, Codable, Sendable, Identifiable {
    case bf16
    case q8_0
    case q4_0

    public var id: String { rawValue }

    public var quantizationBits: Int {
        switch self {
        case .bf16: return 0
        case .q8_0: return 8
        case .q4_0: return 4
        }
    }

    public var displayName: String {
        switch self {
        case .bf16: return "BF16 (無圧縮・最高精度)"
        case .q8_0: return "Q8_0 (8-bit・省メモリ推奨)"
        case .q4_0: return "Q4_0 (4-bit・長文超省メモリ)"
        }
    }
}

public enum Qwen4ReasoningEffort: String, CaseIterable, Codable, Sendable, Identifiable {
    case off
    case low
    case high
    case xhigh

    public var id: String { rawValue }

    public var isThinkingEnabled: Bool { self != .off }

    public var displayName: String {
        switch self {
        case .off: return "Off (即答モード)"
        case .low: return "Low (軽量思考)"
        case .high: return "High (標準思考)"
        case .xhigh: return "X-High (深層思考)"
        }
    }
}

// MARK: - Manifest & Model Configuration

public struct Qwen4Manifest: Codable, Sendable {
    public let format: String
    public let model: String?
    public let split_tag: String?
    public let router_modes: [String]?
    public let default_router_mode: String?
    public let hot_experts: Int?
    public let cold_experts: Int?
    public let hot_layers_gb: Double?
    public let cold_experts_gb: Double?
    public let head_gb: Double?
    public let embed_gb: Double?
    public let ple_gb: Double?
    public let steering_gb: Double?
    public let ple_version: String?
    public let ram_weights_gb: Double?
    public let flash_cold_gb: Double?
    public let total_disk_gb: Double?
    public let ple_table_repo: String?
    public let mtp_repo: String?

    public var isSplit: Bool {
        format.hasSuffix("-split")
    }
}

public struct Qwen4Config: Sendable {
    public var vocabSize: Int = 248_320
    public var hiddenSize: Int = 2048
    public var numHiddenLayers: Int = 40
    public var numAttentionHeads: Int = 16
    public var numKeyValueHeads: Int = 2
    public var headDim: Int = 256
    public var hcCount: Int = 4
    public var hcLowrank: Int = 256
    public var linearConvKernelDim: Int = 4
    public var linearKeyHeadDim: Int = 128
    public var linearValueHeadDim: Int = 128
    public var linearNumKeyHeads: Int = 16
    public var linearNumValueHeads: Int = 32
    public var outputGateType: String = "sigmoid"
    public var numExperts: Int = 256
    public var numExpertsPerTok: Int = 8
    public var moeIntermediateSize: Int = 512
    public var sharedExpertIntermediateSize: Int = 512
    public var normTopkProb: Bool = true
    public var rmsNormEps: Float = 1e-6
    public var partialRotaryFactor: Float = 0.25
    public var ropeTheta: Float = 10_000_000.0
    public var indexerBudget: Int = 2048
    public var indexerCompressRatio: Int = 4
    public var indexerHeadDim: Int = 128
    public var indexerKvHeads: Int = 1
    public var indexerNHeads: Int = 4
    public var pleLayerIds: [Int] = [2]
    public var pleEmbedDim: Int = 2048
    public var pleConvKernelSize: Int = 4
    public var ngramSize: Int = 3
    public var headsPerNgram: Int = 8
    public var eosTokenId: Int = 248_044
    public var maxPositionEmbeddings: Int = 1_048_576
    public var layerTypes: [String] = []
    public var mropeSection: [Int] = [11, 11, 10]

    public init() {
        if layerTypes.isEmpty {
            layerTypes = (0 ..< numHiddenLayers).map { ($0 + 1) % 4 == 0 ? "full_attention" : "linear_attention" }
        }
    }

    public static func load(from url: URL) throws -> Qwen4Config {
        let data = try Data(contentsOf: url)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw Qwen4RuntimeError.invalidConfiguration("config.json is not a JSON dictionary")
        }
        return fromDictionary(root)
    }

    public static func fromDictionary(_ root: [String: Any]) -> Qwen4Config {
        let tc = (root["text_config"] as? [String: Any]) ?? root
        let rp = (tc["rope_parameters"] as? [String: Any]) ?? [:]

        func intVal(_ dict: [String: Any], _ key: String, _ def: Int) -> Int {
            if let v = dict[key] as? Int { return v }
            if let v = dict[key] as? NSNumber { return v.intValue }
            if let arr = dict[key] as? [Any], let first = arr.first as? NSNumber { return first.intValue }
            return def
        }
        func floatVal(_ dict: [String: Any], _ key: String, _ def: Float) -> Float {
            if let v = dict[key] as? Double { return Float(v) }
            if let v = dict[key] as? Float { return v }
            if let v = dict[key] as? NSNumber { return v.floatValue }
            return def
        }
        func boolVal(_ dict: [String: Any], _ key: String, _ def: Bool) -> Bool {
            if let v = dict[key] as? Bool { return v }
            if let v = dict[key] as? NSNumber { return v.boolValue }
            return def
        }

        var cfg = Qwen4Config()
        cfg.vocabSize = intVal(tc, "vocab_size", 248_320)
        cfg.hiddenSize = intVal(tc, "hidden_size", 2048)
        cfg.numHiddenLayers = intVal(tc, "num_hidden_layers", 40)
        cfg.numAttentionHeads = intVal(tc, "num_attention_heads", 16)
        cfg.numKeyValueHeads = intVal(tc, "num_key_value_heads", 2)
        cfg.headDim = intVal(tc, "head_dim", 256)
        cfg.hcCount = intVal(tc, "hc_count", 4)
        cfg.hcLowrank = intVal(tc, "hc_lowrank", 256)
        cfg.linearConvKernelDim = intVal(tc, "linear_conv_kernel_dim", 4)
        cfg.linearKeyHeadDim = intVal(tc, "linear_key_head_dim", 128)
        cfg.linearValueHeadDim = intVal(tc, "linear_value_head_dim", 128)
        cfg.linearNumKeyHeads = intVal(tc, "linear_num_key_heads", 16)
        cfg.linearNumValueHeads = intVal(tc, "linear_num_value_heads", 32)
        cfg.outputGateType = (tc["output_gate_type"] as? String) ?? "sigmoid"
        cfg.numExperts = intVal(tc, "num_experts", 256)
        cfg.numExpertsPerTok = intVal(tc, "num_experts_per_tok", 8)
        cfg.moeIntermediateSize = intVal(tc, "moe_intermediate_size", 512)
        cfg.sharedExpertIntermediateSize = intVal(tc, "shared_expert_intermediate_size", 512)
        cfg.normTopkProb = boolVal(tc, "norm_topk_prob", true)
        cfg.rmsNormEps = floatVal(tc, "rms_norm_eps", 1e-6)
        let prfDef = floatVal(tc, "partial_rotary_factor", 0.25)
        cfg.partialRotaryFactor = floatVal(rp, "partial_rotary_factor", prfDef)
        let thetaDef = floatVal(tc, "rope_theta", 10_000_000.0)
        cfg.ropeTheta = floatVal(rp, "rope_theta", thetaDef)
        cfg.indexerBudget = intVal(tc, "indexer_budget", 2048)
        cfg.indexerCompressRatio = intVal(tc, "indexer_compress_ratio", 4)
        cfg.indexerHeadDim = intVal(tc, "indexer_head_dim", 128)
        cfg.indexerKvHeads = intVal(tc, "indexer_kv_heads", 1)
        cfg.indexerNHeads = intVal(tc, "indexer_n_heads", 4)
        if let pleArr = tc["ple_layer_ids"] as? [Any] {
            cfg.pleLayerIds = pleArr.compactMap { ($0 as? NSNumber)?.intValue }
        }
        cfg.pleEmbedDim = intVal(tc, "ple_embed_dim", 2048)
        cfg.pleConvKernelSize = intVal(tc, "ple_conv_kernel_size", 4)
        cfg.ngramSize = intVal(tc, "ngram_size", 3)
        cfg.headsPerNgram = intVal(tc, "heads_per_ngram", 8)
        cfg.eosTokenId = intVal(tc, "eos_token_id", 248_044)
        cfg.maxPositionEmbeddings = intVal(tc, "max_position_embeddings", 1_048_576)

        if let lt = tc["layer_types"] as? [String], lt.count == cfg.numHiddenLayers {
            cfg.layerTypes = lt
        } else {
            let interval = max(1, intVal(tc, "full_attention_interval", 4))
            cfg.layerTypes = (0 ..< cfg.numHiddenLayers).map {
                ($0 + 1) % interval == 0 ? "full_attention" : "linear_attention"
            }
        }
        if let mr = rp["mrope_section"] as? [Any] {
            let parsed = mr.compactMap { ($0 as? NSNumber)?.intValue }
            if !parsed.isEmpty { cfg.mropeSection = parsed }
        }
        return cfg
    }
}

// MARK: - Layer, Embed/Head, and PLE Metadata Schemas

public struct Qwen4LinearMeta: Codable, Sendable {
    public let fmt: String
    public let shape: [Int]
    public let out_rot: Bool?
    public let has_row_scale: Bool?
    public let lora_rank: Int?
}

public struct Qwen4ExpertFormatInfo: Codable, Sendable {
    public let count: Int?
    public let out_rot: Bool?
    public let lut_key: String?
}

public struct Qwen4ColdPartMeta: Codable, Sendable {
    public let side: String
    public let name: String
    public let dtype: String
    public let shape: [Int]
    public let nbytes: Int
}

public struct Qwen4ColdEntryMeta: Codable, Sendable {
    public let offset: Int
    public let nbytes: Int
    public let gu_fmt: String
    public let dn_fmt: String
    public let parts: [Qwen4ColdPartMeta]
}

public struct Qwen4ExpertsMeta: Codable, Sendable {
    public let num_experts: Int
    public let hidden_size: Int
    public let intermediate_size: Int
    public let gu_formats: [String: Qwen4ExpertFormatInfo]
    public let dn_formats: [String: Qwen4ExpertFormatInfo]
    public let hot_count: Int?
    public let cold_count: Int?
    public let cold_file: String?
    public let cold_index: [String: Qwen4ColdEntryMeta]?
}

public struct Qwen4LayerMeta: Codable, Sendable {
    public let layer_idx: Int
    public let is_split: Bool?
    public let linears: [String: Qwen4LinearMeta]
    public let experts: Qwen4ExpertsMeta
}

public struct Qwen4BucketMeta: Codable, Sendable {
    public let bucket: Int
    public let fmt: String
    public let rows: Int
}

public struct Qwen4TableMeta: Codable, Sendable {
    public let shape: [Int]
    public let buckets: [Qwen4BucketMeta]
}

public struct Qwen4PLENgramBucketMeta: Codable, Sendable {
    public let bucket: Int
    public let fmt: String
    public let rows: Int?
    public let row_bytes: Int?
    public let byte_offset: Int?
    public let nbytes: Int?
}

public struct Qwen4PLENgramMeta: Codable, Sendable {
    public let num_rows: Int
    public let dim: Int
    public let block_rows: Int?
    public let n_buckets: Int?
    public let buckets: [Qwen4PLENgramBucketMeta]?
    public let bin_bytes: Int?
    public let version: String?
    public let format: String?
    public let dtype: String?
    public let rows_per_shard: Int?
    public let total_bytes: Int?
    public let shards: [String]?
}

public enum Qwen4RuntimeError: LocalizedError, Sendable {
    case missingFile(String)
    case invalidConfiguration(String)
    case ioError(String)
    case unsupportedFormat(String)
    case tokenizerError(String)

    public var errorDescription: String? {
        switch self {
        case .missingFile(let f): return "必要なモデルファイルが見つかりません: \(f)"
        case .invalidConfiguration(let msg): return "モデル設定エラー: \(msg)"
        case .ioError(let msg): return "ストレージ I/O エラー: \(msg)"
        case .unsupportedFormat(let fmt): return "未対応の量子化フォーマットです: \(fmt)"
        case .tokenizerError(let msg): return "トークナイザーエラー: \(msg)"
        }
    }
}
