import Darwin
import Foundation
import MLX
import MLXNN

// MARK: - Process Memory & Thermal Telemetry

public enum Qwen4MemoryInfo {
    /// Current and peak physical memory footprint in decimal gigabytes (`1e9` bytes).
    public static func footprintGB() -> (current: Double, peak: Double) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return (0, 0) }
        return (Double(info.phys_footprint) / 1e9, Double(info.ledger_phys_footprint_peak) / 1e9)
    }

    public static var totalPhysicalMemoryGB: Double {
        Double(ProcessInfo.processInfo.physicalMemory) / 1e9
    }

    public static var thermalStateLabel: String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }
}

// MARK: - Deterministic SplitMix64 PRNG & Qwen4 Sampler

public struct Qwen4Sampler: Sendable {
    private var state: UInt64

    public init(seed: UInt64? = nil) {
        self.state = seed ?? UInt64.random(in: 1 ... UInt64.max)
    }

    public mutating func nextDouble() -> Double {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        z = z ^ (z >> 31)
        return Double(z >> 11) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Samples next token ID from 1D logits `[V]` with FP64 temperature, top-k (keeping ties), and inclusive nucleus top-p.
    public mutating func sample(
        logits1D: MLXArray,
        temperature: Float = 0.0,
        topP: Float = 1.0,
        topK: Int = 0
    ) -> Int {
        if temperature <= 0.0 {
            let best = logits1D.argMax(axis: -1)
            eval(best)
            return Int(best.item(Int32.self))
        }

        let V = logits1D.dim(0)
        // Fast GPU top-k prefilter when topK is small and no ties beyond 2*topK matter
        if topK > 0 && topK < V && topK <= 256 && topP >= 1.0 {
            let kFetch = min(V, max(topK * 2, 64))
            let idx = argPartition(-logits1D, kth: min(kFetch - 1, V - 1), axis: -1)[0 ..< kFetch]
            let vals = logits1D.take(idx, axis: 0).asType(.float32)
            eval(idx, vals)
            let hostIdx = idx.asArray(Int32.self)
            let hostVals = vals.asArray(Float.self)
            let pairs = zip(hostIdx, hostVals).sorted { $0.1 > $1.1 }
            let threshold = pairs[min(topK - 1, pairs.count - 1)].1
            let kept = pairs.filter { $0.1 >= threshold }
            return drawFromSorted(kept, temperature: Double(temperature), topP: 1.0)
        }

        let f32 = logits1D.asType(.float32)
        eval(f32)
        let host = f32.asArray(Float.self)
        var pairs: [(Int32, Float)] = []
        pairs.reserveCapacity(V)
        for i in 0 ..< V {
            pairs.append((Int32(i), host[i]))
        }
        pairs.sort { a, b in
            if a.1 != b.1 { return a.1 > b.1 }
            return a.0 < b.0
        }
        if topK > 0 && topK < pairs.count {
            let threshold = pairs[topK - 1].1
            pairs = pairs.filter { $0.1 >= threshold }
        }
        return drawFromSorted(pairs, temperature: Double(temperature), topP: Double(topP))
    }

    private mutating func drawFromSorted(
        _ sortedDesc: [(Int32, Float)],
        temperature: Double,
        topP: Double
    ) -> Int {
        guard let maxLogit = sortedDesc.first?.1 else { return 0 }
        let invT = 1.0 / max(temperature, 1e-12)
        var weights = [Double](repeating: 0, count: sortedDesc.count)
        var sumW = 0.0
        for (i, item) in sortedDesc.enumerated() {
            let w = exp((Double(item.1) - Double(maxLogit)) * invT)
            weights[i] = w
            sumW += w
        }
        guard sumW > 0 else { return Int(sortedDesc[0].0) }

        var keptCount = sortedDesc.count
        if topP > 0.0 && topP < 1.0 {
            var cum = 0.0
            keptCount = 0
            for i in 0 ..< sortedDesc.count {
                let p = weights[i] / sumW
                if cum <= topP || i == 0 {
                    keptCount = i + 1
                } else {
                    break
                }
                cum += p
            }
        }

        var keptSum = 0.0
        for i in 0 ..< keptCount { keptSum += weights[i] }
        let target = nextDouble() * keptSum
        var acc = 0.0
        for i in 0 ..< keptCount {
            acc += weights[i]
            if target <= acc {
                return Int(sortedDesc[i].0)
            }
        }
        return Int(sortedDesc[max(0, keptCount - 1)].0)
    }
}

// MARK: - Split Routers Manager (`steering.safetensors` -> `split.routers.stock.*` / `split.routers.fast.*`)

public struct Qwen4SplitRouters: @unchecked Sendable {
    public let modes: [String]
    private let weightsByMode: [String: [MLXArray]]

    public init(steering: [String: MLXArray], manifest: Qwen4Manifest, numLayers: Int) {
        let prefix = "split.routers."
        let suffix = ".layer_00"
        var discovered: Set<String> = []
        for k in steering.keys where k.hasPrefix(prefix) && k.hasSuffix(suffix) {
            let start = k.index(k.startIndex, offsetBy: prefix.count)
            let end = k.index(k.endIndex, offsetBy: -suffix.count)
            discovered.insert(String(k[start ..< end]))
        }
        let declared = (manifest.router_modes ?? []).filter { discovered.contains($0) }
        let extras = discovered.subtracting(declared).sorted()
        let allModes = declared + extras

        var map: [String: [MLXArray]] = [:]
        for mode in allModes {
            var list: [MLXArray] = []
            list.reserveCapacity(numLayers)
            var ok = true
            for li in 0 ..< numLayers {
                let key = String(format: "split.routers.%@.layer_%02d", mode, li)
                if let w = steering[key] {
                    list.append(w)
                } else {
                    ok = false
                    break
                }
            }
            if ok {
                map[mode] = list
            }
        }
        self.modes = allModes.filter { map[$0] != nil }
        self.weightsByMode = map
    }

    public func weights(for mode: String) throws -> [MLXArray] {
        guard let list = weightsByMode[mode] else {
            throw Qwen4RuntimeError.invalidConfiguration(
                "Router mode '\(mode)' not found. Available: \(modes.joined(separator: ", "))"
            )
        }
        return list
    }
}

// MARK: - Optional 51.9 MB 4-Bit `nvfp4r` Eagle-3 Companion Speculative Drafter

public final class Qwen4DrafterCache: @unchecked Sendable {
    public let nLayers: Int
    public let nKvHeads: Int
    public let headDim: Int
    public private(set) var capacity: Int
    public var seen: Int = 0
    public var lastHidden: MLXArray?
    public var k: [MLXArray]
    public var v: [MLXArray]

    public init(nLayers: Int, nKvHeads: Int, headDim: Int, maxSeq: Int = 2048) {
        self.nLayers = nLayers
        self.nKvHeads = nKvHeads
        self.headDim = headDim
        self.capacity = max(64, maxSeq)
        self.k = (0 ..< nLayers).map { _ in MLXArray.zeros([1, nKvHeads, max(64, maxSeq), headDim], dtype: .bfloat16) }
        self.v = (0 ..< nLayers).map { _ in MLXArray.zeros([1, nKvHeads, max(64, maxSeq), headDim], dtype: .bfloat16) }
    }

    public func ensureCapacity(_ needed: Int) {
        guard needed > capacity else { return }
        let newCap = qwen4GrownCapacity(current: capacity, needed: needed)
        for li in 0 ..< nLayers {
            k[li] = qwen4PadCapacity(k[li], axis: 2, capacity: newCap)
            v[li] = qwen4PadCapacity(v[li], axis: 2, capacity: newCap)
        }
        capacity = newCap
    }

    public func truncate(_ pos: Int) {
        seen = max(0, min(pos, seen))
    }

    public var pendingArrays: [MLXArray] {
        k + v + (lastHidden.map { [$0] } ?? [])
    }
}

public final class Qwen4Drafter: @unchecked Sendable {
    private struct Block {
        let norm1: MLXArray
        let qProj: PackedQwen4Linear
        let kProj: PackedQwen4Linear
        let vProj: PackedQwen4Linear
        let oProj: PackedQwen4Linear
        let norm2: MLXArray
        let gateProj: PackedQwen4Linear
        let upProj: PackedQwen4Linear
        let downProj: PackedQwen4Linear
    }

    public let dModel: Int
    public let nHeads: Int
    public let nKvHeads: Int
    public let headDim: Int
    public let nLayers: Int
    public let defaultDraftSteps: Int = 2

    private let fcFuse: PackedQwen4Linear
    private let normOut: MLXArray
    private let blocks: [Block]

    public init(directory: URL) throws {
        let cfgURL = directory.appending(path: "config.json")
        let stURL = directory.appending(path: "drafter_4bit.safetensors")
        guard FileManager.default.fileExists(atPath: cfgURL.path),
              FileManager.default.fileExists(atPath: stURL.path) else {
            throw Qwen4RuntimeError.missingFile("drafter config.json / drafter_4bit.safetensors")
        }
        guard let cfg = try JSONSerialization.jsonObject(with: Data(contentsOf: cfgURL)) as? [String: Any],
              let linears = cfg["linears"] as? [String: [String: Any]] else {
            throw Qwen4RuntimeError.invalidConfiguration("Invalid drafter config.json")
        }
        self.dModel = (cfg["d_model"] as? NSNumber)?.intValue ?? 2048
        self.nHeads = (cfg["n_heads"] as? NSNumber)?.intValue ?? 16
        self.nKvHeads = (cfg["n_kv_heads"] as? NSNumber)?.intValue ?? 2
        self.headDim = dModel / nHeads
        self.nLayers = (cfg["n_layers"] as? NSNumber)?.intValue ?? 2

        let st = try MLX.loadArrays(url: stURL)
        func makeLin(_ name: String) throws -> PackedQwen4Linear {
            guard let info = linears[name],
                  let shp = (info["shape"] as? [NSNumber])?.map(\.intValue) else {
                throw Qwen4RuntimeError.invalidConfiguration("Missing drafter linear \(name)")
            }
            let pfx = name + "."
            var td: [String: MLXArray] = [:]
            for (k, v) in st where k.hasPrefix(pfx) {
                td[String(k.dropFirst(pfx.count))] = v
            }
            return try PackedQwen4Linear(fmt: "nvfp4r", shape: shp, tensors: td, luts: [:])
        }

        self.fcFuse = try makeLin("fc_fuse")
        self.normOut = st["norm_out.weight"]!.asType(.bfloat16)
        var blks: [Block] = []
        for i in 0 ..< nLayers {
            let bp = "blocks.\(i)"
            blks.append(Block(
                norm1: st["\(bp).norm1.weight"]!.asType(.bfloat16),
                qProj: try makeLin("\(bp).q_proj"),
                kProj: try makeLin("\(bp).k_proj"),
                vProj: try makeLin("\(bp).v_proj"),
                oProj: try makeLin("\(bp).o_proj"),
                norm2: st["\(bp).norm2.weight"]!.asType(.bfloat16),
                gateProj: try makeLin("\(bp).gate_proj"),
                upProj: try makeLin("\(bp).up_proj"),
                downProj: try makeLin("\(bp).down_proj")
            ))
        }
        self.blocks = blks
    }

    public func makeCache(maxSeq: Int = 2048) -> Qwen4DrafterCache {
        Qwen4DrafterCache(nLayers: nLayers, nKvHeads: nKvHeads, headDim: headDim, maxSeq: maxSeq)
    }

    private static func plainRms(_ x: MLXArray, weight: MLXArray, eps: Float = 1e-6) -> MLXArray {
        let xf = x.asType(.float32)
        let ms = mean(xf * xf, axes: [-1], keepDims: true)
        return (xf * rsqrt(ms + eps)).asType(x.dtype) * weight
    }

    @discardableResult
    public func step(tokEmb: MLXArray, hPrev: MLXArray, kvCache: Qwen4DrafterCache?) -> MLXArray {
        var x = fcFuse(concatenated([tokEmb, hPrev], axis: -1))
        let B = x.dim(0)
        let T = x.dim(1)
        let D = x.dim(2)
        let scale = Float(1.0 / Double(headDim).squareRoot())
        let pos = kvCache?.seen ?? 0
        let end = pos + T
        kvCache?.ensureCapacity(end)

        for (bi, blk) in blocks.enumerated() {
            let u = Self.plainRms(x, weight: blk.norm1)
            let q = blk.qProj(u).reshaped(B, T, nHeads, headDim).transposed(0, 2, 1, 3)
            let k = blk.kProj(u).reshaped(B, T, nKvHeads, headDim).transposed(0, 2, 1, 3)
            let v = blk.vProj(u).reshaped(B, T, nKvHeads, headDim).transposed(0, 2, 1, 3)

            let kAll: MLXArray
            let vAll: MLXArray
            if let kvCache {
                kvCache.k[bi][0..., 0..., pos ..< end, 0...] = k
                kvCache.v[bi][0..., 0..., pos ..< end, 0...] = v
                kAll = kvCache.k[bi][0..., 0..., 0 ..< end, 0...]
                vAll = kvCache.v[bi][0..., 0..., 0 ..< end, 0...]
            } else {
                kAll = k
                vAll = v
            }
            let maskMode: MLXFast.ScaledDotProductAttentionMaskMode = T > 1 ? .causal : .none
            let att = MLXFast.scaledDotProductAttention(
                queries: q, keys: kAll, values: vAll, scale: scale, mask: maskMode
            ).transposed(0, 2, 1, 3).reshaped(B, T, D)
            x = x + blk.oProj(att)
            let m = Self.plainRms(x, weight: blk.norm2)
            x = x + blk.downProj(silu(blk.gateProj(m)) * blk.upProj(m))
        }
        kvCache?.seen = end
        return Self.plainRms(x, weight: normOut)
    }
}

// MARK: - Complete Qwen4-35B-A3B Split Inference Engine (`qwen4-packed-1` & `qwen4-packed-1-split`)

public struct Qwen4StreamStats: Sendable {
    public var promptTokens: Int = 0
    public var generatedTokens: Int = 0
    public var promptSeconds: Double = 0.0
    public var decodeSeconds: Double = 0.0
    public var coldExpertHits: Int = 0
    public var coldExpertMisses: Int = 0
    public var coldExpertBytesRead: Int = 0
    public var pleDiskBytesRead: Int = 0
    public var memoryCurrentGB: Double = 0.0
    public var memoryPeakGB: Double = 0.0
    public var activeRouterMode: String = "stock"

    public var promptTokensPerSecond: Double {
        promptSeconds > 0 ? Double(promptTokens) / promptSeconds : 0
    }

    public var decodeTokensPerSecond: Double {
        decodeSeconds > 0 && generatedTokens > 1 ? Double(generatedTokens - 1) / decodeSeconds : 0
    }

    public var flashReadMBPerToken: Double {
        let totalBytes = Double(coldExpertBytesRead + pleDiskBytesRead)
        let denom = Double(max(1, generatedTokens))
        return (totalBytes / 1_000_000.0) / denom
    }
}

public struct Qwen4StreamEvent: Sendable {
    public let tokenIds: [Int]
    public let isDone: Bool
    public let stats: Qwen4StreamStats
}

public final class Qwen4Model: @unchecked Sendable {
    public let directory: URL
    public let manifest: Qwen4Manifest
    public let config: Qwen4Config
    public let isSplit: Bool
    public var kvMode: Qwen4KVMode

    public let embed: PackedQwen4Embed
    public let lmHead: PackedQwen4LMHead
    public let pleReader: Qwen4PLETableReader?
    public let coldStore: Qwen4ColdExpertStore?
    public let layers: [Qwen4DecoderLayer]
    public let finalMixer: Qwen4GatedResidual

    public let availableRouterModes: [String]
    public private(set) var activeRouterMode: String
    private let splitRouters: Qwen4SplitRouters

    // Precomputed rotary frequency tables
    private let rotDim: Int
    private let invFreq: MLXArray
    private var ropeLen: Int = 0
    private var cosTable: MLXArray
    private var sinTable: MLXArray

    public init(
        directory: URL,
        routerMode: String? = nil,
        coldCacheMB: Int = 256,
        pleRamMB: Double = 0.0,
        kvMode: Qwen4KVMode = .q8_0,
        pleTableDirectory: URL? = nil,
        onProgress: ((Double, String) -> Void)? = nil
    ) throws {
        self.directory = directory
        self.kvMode = kvMode

        onProgress?(0.02, "マニフェストとモデル設定を読み込み中...")
        let manifestURL = directory.appending(path: "manifest.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            throw Qwen4RuntimeError.missingFile("manifest.json")
        }
        let manifest = try JSONDecoder().decode(Qwen4Manifest.self, from: Data(contentsOf: manifestURL))
        self.manifest = manifest
        self.isSplit = manifest.isSplit

        let configURL = directory.appending(path: "config.json")
        guard FileManager.default.fileExists(atPath: configURL.path) else {
            throw Qwen4RuntimeError.missingFile("config.json")
        }
        let cfg = try Qwen4Config.load(from: configURL)
        self.config = cfg

        onProgress?(0.05, "量子化コードブック (LUTs) と Steering 重みをロード中...")
        let lutsURL = directory.appending(path: "luts.safetensors")
        guard FileManager.default.fileExists(atPath: lutsURL.path) else {
            throw Qwen4RuntimeError.missingFile("luts.safetensors")
        }
        let luts = try MLX.loadArrays(url: lutsURL)
        var lutsHost: [String: [Float]] = [:]
        for (k, v) in luts {
            let vf = v.asType(.float32)
            eval(vf)
            lutsHost[k] = vf.asArray(Float.self)
        }

        let steeringURL = directory.appending(path: "steering.safetensors")
        guard FileManager.default.fileExists(atPath: steeringURL.path) else {
            throw Qwen4RuntimeError.missingFile("steering.safetensors")
        }
        var steering = try MLX.loadArrays(url: steeringURL)

        let routers = Qwen4SplitRouters(steering: steering, manifest: manifest, numLayers: cfg.numHiddenLayers)
        self.splitRouters = routers
        self.availableRouterModes = routers.modes.isEmpty ? ["stock"] : routers.modes
        let chosenMode = routerMode ?? manifest.default_router_mode ?? "stock"
        self.activeRouterMode = chosenMode
        if isSplit && routers.modes.contains(chosenMode) {
            for (li, w) in try routers.weights(for: chosenMode).enumerated() {
                steering["model.language_model.layers.\(li).mlp.gate.weight"] = w
            }
        }

        onProgress?(0.10, "メモリマップ埋め込みテーブルと 248K LM Head を準備中...")
        self.embed = try PackedQwen4Embed(directory: directory, lutsHost: lutsHost)
        self.lmHead = try PackedQwen4LMHead(directory: directory, luts: luts)

        let needsPLE = cfg.pleLayerIds.contains { $0 >= 1 && $0 <= cfg.numHiddenLayers }
        let resolvedPLEDir: URL? = {
            if let explicit = pleTableDirectory { return explicit }
            if FileManager.default.fileExists(atPath: directory.appending(path: "ple_ngram_meta.json").path) {
                return directory
            }
            if let rel = manifest.ple_table_repo {
                let candidate = directory.appending(path: rel)
                if FileManager.default.fileExists(atPath: candidate.appending(path: "ple_ngram_meta.json").path) {
                    return candidate
                }
            }
            return nil
        }()

        let localPleReader: Qwen4PLETableReader?
        if needsPLE {
            guard let pleDir = resolvedPLEDir else {
                throw Qwen4RuntimeError.missingFile("ple_ngram_meta.json / ple_ngram.bin")
            }
            onProgress?(0.15, "Layer-2 100M n-gram テーブルをインデックスマップ中...")
            localPleReader = try Qwen4PLETableReader(directory: pleDir, lutsHost: lutsHost, pleRamMB: pleRamMB)
        } else {
            localPleReader = nil
        }
        self.pleReader = localPleReader

        var layerMetas: [Qwen4LayerMeta] = []
        layerMetas.reserveCapacity(cfg.numHiddenLayers)
        for li in 0 ..< cfg.numHiddenLayers {
            let metaName = String(format: "layer_%02d_meta.json", li)
            let metaURL = directory.appending(path: metaName)
            guard FileManager.default.fileExists(atPath: metaURL.path) else {
                throw Qwen4RuntimeError.missingFile(metaName)
            }
            layerMetas.append(try JSONDecoder().decode(Qwen4LayerMeta.self, from: Data(contentsOf: metaURL)))
        }

        let localColdStore: Qwen4ColdExpertStore?
        if isSplit {
            onProgress?(0.18, "コールドエキスパート Flash I/O ストア (\(coldCacheMB) MB LRU) を初期化中...")
            localColdStore = try Qwen4ColdExpertStore(
                directory: directory,
                layerMetas: layerMetas,
                maxCacheBytes: coldCacheMB * 1024 * 1024
            )
        } else {
            localColdStore = nil
        }
        self.coldStore = localColdStore

        // Load all 40 layers one-by-one inside autoreleasepool, clearing MLX buffer cache between layers to bound peak RAM
        var builtLayers: [Qwen4DecoderLayer] = []
        builtLayers.reserveCapacity(cfg.numHiddenLayers)
        for li in 0 ..< cfg.numHiddenLayers {
            let pct = 0.20 + 0.76 * (Double(li + 1) / Double(max(1, cfg.numHiddenLayers)))
            onProgress?(pct, "デコーダレイヤーをロード中 (\(li + 1) / \(cfg.numHiddenLayers))...")
            let layer = try autoreleasepool { () -> Qwen4DecoderLayer in
                let stName = String(format: "layer_%02d_packed.safetensors", li)
                let stURL = directory.appending(path: stName)
                guard FileManager.default.fileExists(atPath: stURL.path) else {
                    throw Qwen4RuntimeError.missingFile(stName)
                }
                let lt = try MLX.loadArrays(url: stURL)
                let decodedLayer = try Qwen4DecoderLayer(
                    layerIdx: li,
                    layerTensors: lt,
                    layerMeta: layerMetas[li],
                    steering: steering,
                    luts: luts,
                    cfg: cfg,
                    pleReader: localPleReader,
                    coldStore: localColdStore
                )
                eval(decodedLayer.allArrays)
                return decodedLayer
            }
            Memory.clearCache()
            builtLayers.append(layer)
        }
        self.layers = builtLayers

        self.finalMixer = try Qwen4GatedResidual(
            prefix: "model.language_model.hyper_connection_mixer",
            layerIdx: nil,
            layerTensors: nil,
            layerMeta: nil,
            steering: steering,
            luts: luts,
            cfg: cfg,
            useCombine: false
        )
        eval(finalMixer.allArrays)

        let rDim = Int(Float(cfg.headDim) * cfg.partialRotaryFactor)
        self.rotDim = rDim
        let exponents = MLXArray(stride(from: 0, to: rDim, by: 2).map { Float($0) / Float(rDim) })
        self.invFreq = 1.0 / pow(MLXArray(cfg.ropeTheta), exponents)
        self.cosTable = MLXArray.zeros([0, rDim], dtype: .bfloat16)
        self.sinTable = MLXArray.zeros([0, rDim], dtype: .bfloat16)
        ensureRope(needed: min(max(2048, cfg.maxPositionEmbeddings), 8192))
        Memory.clearCache()
        onProgress?(1.0, "ロード完了")
    }

    public func close() {
        coldStore?.close()
        pleReader?.close()
        Memory.clearCache()
    }

    public func purgeTransientCaches() {
        coldStore?.purgeCache()
        Memory.clearCache()
    }

    public func setRouterMode(_ mode: String) throws {
        if !isSplit {
            guard mode == "stock" else {
                throw Qwen4RuntimeError.invalidConfiguration("Non-split pack only supports 'stock' router mode")
            }
            return
        }
        let weights = try splitRouters.weights(for: mode)
        for (layer, w) in zip(layers, weights) {
            layer.mlp.setRouterWeight(w)
        }
        activeRouterMode = mode
    }

    public func makeCache(maxSeq: Int = 2048) -> Qwen4Cache {
        Qwen4Cache(cfg: config, maxSeq: maxSeq, kvMode: kvMode)
    }

    private func ensureRope(needed: Int) {
        guard needed > ropeLen else { return }
        let newLen = max(needed, ropeLen * 2, 2048)
        let pos = MLXArray(0 ..< Int32(newLen)).asType(.float32).expandedDimensions(axis: 1)
        let freqs = pos * invFreq.expandedDimensions(axis: 0)
        let emb = concatenated([freqs, freqs], axis: -1)
        cosTable = cos(emb).asType(.bfloat16)
        sinTable = sin(emb).asType(.bfloat16)
        eval(cosTable, sinTable)
        ropeLen = newLen
    }

    private func angles(startPos: Int, length: Int, delta: Int = 0) -> (cos: MLXArray, sin: MLXArray) {
        let endPos = startPos + length
        ensureRope(needed: endPos + delta + config.indexerCompressRatio + 16)
        let lo = startPos + delta
        let hi = endPos + delta
        return (
            cosTable[lo ..< hi].expandedDimensions(axis: 0),
            sinTable[lo ..< hi].expandedDimensions(axis: 0)
        )
    }

    public enum LogitsMode {
        case all
        case last
        case greedyLast
        case none
    }

    /// Runs a forward pass over `inputIds` (`[B, T]`), updating `cache` when provided.
    public func forward(
        inputIds: [[Int]],
        cache: Qwen4Cache? = nil,
        logitsMode: LogitsMode = .last,
        returnHidden: Bool = false,
        recordHist: Bool = false,
        precomputedEmbeds: MLXArray? = nil
    ) throws -> (logitsOrArgmax: MLXArray?, hidden: MLXArray?) {
        let T = inputIds.first?.count ?? 0
        let startPos = cache?.seenTokens ?? 0
        let endPos = startPos + T
        let delta = cache?.ropeDelta ?? 0
        let (cosAng, sinAng) = angles(startPos: startPos, length: T, delta: delta)

        let x = precomputedEmbeds ?? embed.lookup(inputIds)
        cache?.ensureCapacity(endPos)
        var h = tiled(x, repetitions: [1, 1, config.hcCount])

        for layer in layers {
            h = try layer.forward(
                hiddenStates: h,
                inputIds: inputIds,
                cos: cosAng,
                sin: sinAng,
                cosTable: cosTable,
                sinTable: sinTable,
                cache: cache,
                startPos: startPos,
                recordHist: recordHist
            )
        }
        if let cache {
            cache.seenTokens += T
        }

        if logitsMode == .none && !returnHidden {
            return (nil, nil)
        }
        let hFinal = finalMixer.mixOnly(h)
        let out: MLXArray?
        switch logitsMode {
        case .none:
            out = nil
        case .all:
            out = lmHead(hFinal)
        case .last:
            out = lmHead(hFinal[0..., (T - 1) ..< T, 0...])
        case .greedyLast:
            out = lmHead.greedyArgmax(hFinal[0..., (T - 1) ..< T, 0...])
        }
        return (out, returnHidden ? hFinal : nil)
    }

    /// Chunked prompt prefill with bounded intermediate memory footprint for iPhone & iPad.
    public func prefill(
        promptIds: [Int],
        cache: Qwen4Cache,
        chunkSize: Int = 128,
        greedy: Bool = false,
        drafter: Qwen4Drafter? = nil,
        drafterCache: Qwen4DrafterCache? = nil,
        onPrefillProgress: ((Int, Int) -> Void)? = nil
    ) throws -> (lastOutput: MLXArray, lastHidden: MLXArray?) {
        precondition(!promptIds.isEmpty, "Prompt must contain at least one token")
        let step = max(1, chunkSize)
        var lastOut: MLXArray?
        var hCur: MLXArray?

        var i = 0
        while i < promptIds.count {
            let hi = min(promptIds.count, i + step)
            let part = [Array(promptIds[i ..< hi])]
            let isLast = (hi == promptIds.count)
            let needHidden = (drafter != nil)
            let embeddings = (drafter != nil) ? embed.lookup(part) : nil
            let mode: LogitsMode = isLast ? (greedy && drafter == nil ? .greedyLast : .last) : .none

            try autoreleasepool {
                let (out, h) = try forward(
                    inputIds: part,
                    cache: cache,
                    logitsMode: mode,
                    returnHidden: needHidden,
                    precomputedEmbeds: embeddings
                )
                if let out { lastOut = out }
                if needHidden, let h {
                    let tail = contiguous(h[0..., (part[0].count - 1) ..< part[0].count, 0...])
                    if let drafter, let dKv = drafterCache, let embeddings {
                        let offset = (dKv.lastHidden == nil) ? 1 : 0
                        if offset < part[0].count {
                            let prev: MLXArray
                            if offset == 1 {
                                prev = h[0..., 0 ..< (part[0].count - 1), 0...]
                            } else {
                                prev = concatenated([dKv.lastHidden!, h[0..., 0 ..< (part[0].count - 1), 0...]], axis: 1)
                            }
                            let tokEmb = embeddings[0..., offset ..< part[0].count, 0...]
                            drafter.step(tokEmb: tokEmb, hPrev: prev, kvCache: dKv)
                        }
                        dKv.lastHidden = tail
                    }
                    hCur = tail
                }
                var extras: [MLXArray] = []
                if let lastOut { extras.append(lastOut) }
                if let hCur { extras.append(hCur) }
                if let dKv = drafterCache { extras += dKv.pendingArrays }
                cache.materialize(extras)
            }
            Memory.clearCache()
            onPrefillProgress?(hi, promptIds.count)
            i = hi
        }
        return (lastOut!, hCur)
    }

    /// Streams generated token batches with live performance, flash I/O, and memory telemetry.
    public func generateStream(
        promptIds: [Int],
        maxTokens: Int = 512,
        temperature: Float = 0.0,
        topP: Float = 0.95,
        topK: Int = 20,
        seed: UInt64? = nil,
        eosIds: Set<Int> = [248_046, 248_044],
        prefillChunkSize: Int = 128,
        drafter: Qwen4Drafter? = nil,
        draftSteps: Int? = nil,
        shouldStop: (() -> Bool)? = nil,
        onPrefillProgress: ((Int, Int) -> Void)? = nil,
        onEvent: (Qwen4StreamEvent) -> Void
    ) throws -> Qwen4StreamStats {
        guard !promptIds.isEmpty, maxTokens > 0 else {
            return Qwen4StreamStats(promptTokens: promptIds.count, activeRouterMode: activeRouterMode)
        }

        coldStore?.resetStats()
        let pleBefore = pleReader?.stats.diskBytes ?? 0
        var sampler = Qwen4Sampler(seed: seed)
        let isGreedy = (temperature <= 0.0)
        let kDraft = (drafter != nil) ? max(0, draftSteps ?? drafter!.defaultDraftSteps) : 0
        let activeDrafter = kDraft > 0 ? drafter : nil

        let maxSeq = min(promptIds.count + maxTokens + 64, max(2048, promptIds.count + 1024))
        let cache = makeCache(maxSeq: maxSeq)
        let dKv = activeDrafter?.makeCache(maxSeq: maxSeq)

        let t0 = CFAbsoluteTimeGetCurrent()
        var (firstOut, hCur) = try prefill(
            promptIds: promptIds,
            cache: cache,
            chunkSize: prefillChunkSize,
            greedy: isGreedy,
            drafter: activeDrafter,
            drafterCache: dKv,
            onPrefillProgress: onPrefillProgress
        )
        let promptSeconds = CFAbsoluteTimeGetCurrent() - t0

        var nextId: Int
        if isGreedy && activeDrafter == nil {
            eval(firstOut)
            nextId = Int(firstOut[0, 0].item(Int32.self))
        } else {
            nextId = sampler.sample(logits1D: firstOut[0, 0], temperature: temperature, topP: topP, topK: topK)
        }

        func snapshotStats(generated: Int, decodeSec: Double) -> Qwen4StreamStats {
            let cs = coldStore?.stats
            let pleAfter = pleReader?.stats.diskBytes ?? 0
            let mem = Qwen4MemoryInfo.footprintGB()
            return Qwen4StreamStats(
                promptTokens: promptIds.count,
                generatedTokens: generated,
                promptSeconds: promptSeconds,
                decodeSeconds: decodeSec,
                coldExpertHits: cs?.hits ?? 0,
                coldExpertMisses: cs?.misses ?? 0,
                coldExpertBytesRead: cs?.bytesRead ?? 0,
                pleDiskBytesRead: max(0, pleAfter - pleBefore),
                memoryCurrentGB: mem.current,
                memoryPeakGB: mem.peak,
                activeRouterMode: activeRouterMode
            )
        }

        if eosIds.contains(nextId) {
            let finalStats = snapshotStats(generated: 0, decodeSec: 0)
            onEvent(Qwen4StreamEvent(tokenIds: [], isDone: true, stats: finalStats))
            return finalStats
        }

        var generated = 1
        onEvent(Qwen4StreamEvent(tokenIds: [nextId], isDone: generated >= maxTokens, stats: snapshotStats(generated: 1, decodeSec: 0)))
        if generated >= maxTokens || (shouldStop?() == true) {
            return snapshotStats(generated: generated, decodeSec: 0)
        }

        let tDec0 = CFAbsoluteTimeGetCurrent()

        while generated < maxTokens {
            if shouldStop?() == true { break }
            let curDraftSteps = activeDrafter != nil ? min(kDraft, maxTokens - generated) : 0

            if curDraftSteps <= 0 || !isGreedy {
                var hitEOS = false
                try autoreleasepool {
                    let mode: LogitsMode = isGreedy ? .greedyLast : .last
                    let (stepOut, _) = try forward(inputIds: [[nextId]], cache: cache, logitsMode: mode)
                    let outArr = stepOut!
                    if isGreedy {
                        eval(outArr)
                        cache.materialize()
                        nextId = Int(outArr[0, 0].item(Int32.self))
                    } else {
                        cache.materialize([outArr])
                        nextId = sampler.sample(logits1D: outArr[0, 0], temperature: temperature, topP: topP, topK: topK)
                    }
                    if eosIds.contains(nextId) {
                        hitEOS = true
                    } else {
                        generated += 1
                    }
                }
                if generated % 16 == 0 { Memory.clearCache() }
                let decSec = CFAbsoluteTimeGetCurrent() - tDec0
                if hitEOS {
                    onEvent(Qwen4StreamEvent(tokenIds: [], isDone: true, stats: snapshotStats(generated: generated, decodeSec: decSec)))
                    break
                } else {
                    let done = generated >= maxTokens
                    onEvent(Qwen4StreamEvent(tokenIds: [nextId], isDone: done, stats: snapshotStats(generated: generated, decodeSec: decSec)))
                    if done { break }
                }
            } else {
                // Greedy speculative draft + single-pass verification
                let drafter = activeDrafter!
                let dCache = dKv!
                let dBase = dCache.seen
                var draftIds: [Int] = []
                var hD = hCur!
                var tD = nextId

                for _ in 0 ..< curDraftSteps {
                    let embD = embed.lookup([[tD]])
                    hD = drafter.step(tokEmb: embD, hPrev: hD, kvCache: dCache)
                    let tokArr = lmHead.greedyArgmax(hD)[0, 0]
                    eval(tokArr, hD)
                    tD = Int(tokArr.item(Int32.self))
                    draftIds.append(tD)
                }

                let startPos = cache.seenTokens
                let verifyIds = [nextId] + draftIds
                let (vLogitsOpt, vHOpt) = try forward(
                    inputIds: [verifyIds],
                    cache: cache,
                    logitsMode: .all,
                    returnHidden: true,
                    recordHist: true
                )
                let vToksArr = vLogitsOpt![0].argMax(axis: -1)
                let vH = vHOpt!
                eval(vToksArr, vH)
                let vTokList = vToksArr.asArray(Int32.self).map(Int.init)

                var accepted: [Int] = []
                var nMatch = 0
                var allMatched = true
                for j in 0 ..< curDraftSteps {
                    let tgt = vTokList[j]
                    if tgt == draftIds[j] {
                        accepted.append(tgt)
                        nMatch += 1
                    } else {
                        accepted.append(tgt)
                        allMatched = false
                        break
                    }
                }
                if allMatched && (generated + accepted.count < maxTokens) {
                    accepted.append(vTokList[curDraftSteps])
                }

                var emit: [Int] = []
                var hitEOS = false
                for tid in accepted {
                    if eosIds.contains(tid) {
                        hitEOS = true
                        break
                    }
                    emit.append(tid)
                    generated += 1
                    nextId = tid
                    if generated >= maxTokens { break }
                }

                let nKeep = min(nMatch + 1, max(1, emit.count))
                if nKeep < verifyIds.count {
                    cache.rollbackVerify(nKeep: nKeep, startPos: startPos)
                } else {
                    cache.clearVerifyHistory()
                }
                hCur = contiguous(vH[0..., (nKeep - 1) ..< nKeep, 0...])

                dCache.truncate(dBase + 1)
                if nKeep > 1 {
                    let accEmb = embed.lookup([Array(verifyIds[1 ..< nKeep])])
                    drafter.step(tokEmb: accEmb, hPrev: vH[0..., 0 ..< (nKeep - 1), 0...], kvCache: dCache)
                }
                dCache.lastHidden = hCur
                cache.materialize(dCache.pendingArrays + [hCur!])

                let decSec = CFAbsoluteTimeGetCurrent() - tDec0
                let done = hitEOS || generated >= maxTokens
                onEvent(Qwen4StreamEvent(tokenIds: emit, isDone: done, stats: snapshotStats(generated: generated, decodeSec: decSec)))
                if done { break }
            }
        }

        Memory.clearCache()
        return snapshotStats(generated: generated, decodeSec: CFAbsoluteTimeGetCurrent() - tDec0)
    }
}
