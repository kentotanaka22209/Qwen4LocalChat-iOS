import Foundation
import MLX
import MLXNN

// MARK: - Helper Linear & Padding Functions

@inline(__always)
func qwen4SteeringLinear(_ x: MLXArray, weight: MLXArray) -> MLXArray {
    if weight.dtype == x.dtype {
        return matmul(x, weight.transposed(1, 0))
    }
    return matmul(x.asType(weight.dtype), weight.transposed(1, 0)).asType(x.dtype)
}

@inline(__always)
func qwen4GrownCapacity(current: Int, needed: Int, alignment: Int = 1) -> Int {
    let n = max(needed, current + min(current, 4096))
    return ((n + alignment - 1) / alignment) * alignment
}

func qwen4PadCapacity(_ arr: MLXArray, axis: Int, capacity: Int) -> MLXArray {
    let cur = arr.dim(axis)
    if cur >= capacity { return arr }
    var widths = [IntOrPair](repeating: IntOrPair((0, 0)), count: arr.ndim)
    widths[axis] = IntOrPair((0, capacity - cur))
    let grown = padded(arr, widths: widths)
    eval(grown)
    return grown
}

func qwen4WriteRing(ring: MLXArray, raw: MLXArray, start: Int) -> MLXArray {
    let size = ring.dim(1)
    let rawLen = raw.dim(1)
    if rawLen <= 0 || size <= 0 { return ring }
    let count = min(size, rawLen)
    let offset = (start + rawLen - count) % size
    let first = min(count, size - offset)
    let tail = raw[0..., (rawLen - count) ..< rawLen, 0...]
    var parts: [MLXArray] = []
    if first < count {
        let wrap = count - first
        parts.append(tail[0..., first ..< count, 0...])
        if wrap < offset {
            parts.append(ring[0..., wrap ..< offset, 0...])
        }
        parts.append(tail[0..., 0 ..< first, 0...])
    } else {
        if offset > 0 {
            parts.append(ring[0..., 0 ..< offset, 0...])
        }
        parts.append(tail[0..., 0 ..< first, 0...])
        if offset + first < size {
            parts.append(ring[0..., (offset + first) ..< size, 0...])
        }
    }
    return parts.count == 1 ? parts[0] : concatenated(parts, axis: 1)
}

// MARK: - Memory-Mapped Zero-Dirty-RAM Packed Token Embedding (`embed_packed.safetensors`)

public final class PackedQwen4Embed: @unchecked Sendable {
    private struct TensorSlice {
        let start: Int
        let end: Int
        let dtype: String
        let shape: [Int]
    }

    private struct BucketInfo {
        let bucketId: Int
        let fmt: String
        let rows: Int
        let denseSlice: TensorSlice?
        let codesSlice: TensorSlice?
        let scalesSlice: TensorSlice?
        let sInHost: [Float]
        let lutHost: [Float]
    }

    public let vocabSize: Int
    public let hiddenSize: Int

    private let mappedData: Data
    private let rowToBucketOffset: Int?
    private let rowToLocalOffset: Int?
    private let rowToLocalDType: String
    private let buckets: [BucketInfo]

    public init(directory: URL, lutsHost: [String: [Float]]) throws {
        let metaURL = directory.appending(path: "embed_meta.json")
        guard FileManager.default.fileExists(atPath: metaURL.path) else {
            throw Qwen4RuntimeError.missingFile("embed_meta.json")
        }
        let meta = try JSONDecoder().decode(Qwen4TableMeta.self, from: Data(contentsOf: metaURL))
        self.vocabSize = meta.shape[0]
        self.hiddenSize = meta.shape[1]

        let stURL = directory.appending(path: "embed_packed.safetensors")
        guard FileManager.default.fileExists(atPath: stURL.path) else {
            throw Qwen4RuntimeError.missingFile("embed_packed.safetensors")
        }
        let data = try Data(contentsOf: stURL, options: .alwaysMapped)
        self.mappedData = data

        let headerLen: Int = data.withUnsafeBytes { raw in
            Int(UInt64(littleEndian: raw.loadUnaligned(fromByteOffset: 0, as: UInt64.self)))
        }
        let baseDataStart = 8 + headerLen
        let headerJSON = data.subdata(in: 8 ..< baseDataStart)
        guard let rawObj = try JSONSerialization.jsonObject(with: headerJSON) as? [String: Any] else {
            throw Qwen4RuntimeError.invalidConfiguration("Invalid safetensors header in embed_packed.safetensors")
        }

        var slices: [String: TensorSlice] = [:]
        for (k, v) in rawObj where k != "__metadata__" {
            guard let d = v as? [String: Any],
                  let offs = d["data_offsets"] as? [Int], offs.count == 2,
                  let dt = d["dtype"] as? String,
                  let shp = d["shape"] as? [Int] else { continue }
            slices[k] = TensorSlice(start: baseDataStart + offs[0], end: baseDataStart + offs[1], dtype: dt, shape: shp)
        }

        self.rowToBucketOffset = slices["row_to_bucket"]?.start
        if let rtl = slices["row_to_local"] {
            self.rowToLocalOffset = rtl.start
            self.rowToLocalDType = rtl.dtype
        } else {
            self.rowToLocalOffset = nil
            self.rowToLocalDType = "I32"
        }

        let D = self.hiddenSize
        var built: [BucketInfo] = []
        built.reserveCapacity(meta.buckets.count)

        for bm in meta.buckets {
            let kb = bm.bucket
            let fmt = bm.fmt
            if fmt == "fp16" {
                guard let ds = slices["b\(kb).dense"] else {
                    throw Qwen4RuntimeError.invalidConfiguration("Missing b\(kb).dense in embed_packed.safetensors")
                }
                built.append(BucketInfo(
                    bucketId: kb, fmt: fmt, rows: bm.rows,
                    denseSlice: ds, codesSlice: nil, scalesSlice: nil, sInHost: [], lutHost: []
                ))
            } else {
                guard let cs = slices["b\(kb).codes"],
                      let scs = slices["b\(kb).scales"],
                      let sins = slices["b\(kb).s_in"] else {
                    throw Qwen4RuntimeError.invalidConfiguration("Missing tensors for bucket b\(kb) in embed_packed.safetensors")
                }
                var sIn = [Float](repeating: 1.0, count: D)
                data.withUnsafeBytes { raw in
                    switch sins.dtype {
                    case "I8":
                        for j in 0 ..< D {
                            sIn[j] = Float(raw.loadUnaligned(fromByteOffset: sins.start + j, as: Int8.self))
                        }
                    case "F16":
                        for j in 0 ..< D {
                            let bits = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: sins.start + j * 2, as: UInt16.self))
                            sIn[j] = Float(Float16(bitPattern: bits))
                        }
                    case "BF16":
                        for j in 0 ..< D {
                            let bits = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: sins.start + j * 2, as: UInt16.self))
                            sIn[j] = Float(bitPattern: UInt32(bits) << 16)
                        }
                    default:
                        for j in 0 ..< D {
                            let bits = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: sins.start + j * 4, as: UInt32.self))
                            sIn[j] = Float(bitPattern: bits)
                        }
                    }
                }

                let lut: [Float]
                if let ls = slices["b\(kb).lut"] {
                    let count = (ls.end - ls.start) / 4
                    var custom = [Float](repeating: 0, count: count)
                    data.withUnsafeBytes { raw in
                        for j in 0 ..< count {
                            let bits = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: ls.start + j * 4, as: UInt32.self))
                            custom[j] = Float(bitPattern: bits)
                        }
                    }
                    lut = custom
                } else if let shared = lutsHost[fmt] {
                    lut = shared
                } else {
                    throw Qwen4RuntimeError.unsupportedFormat(fmt)
                }

                built.append(BucketInfo(
                    bucketId: kb, fmt: fmt, rows: bm.rows,
                    denseSlice: nil, codesSlice: cs, scalesSlice: scs, sInHost: sIn, lutHost: lut
                ))
            }
        }
        self.buckets = built
    }

    /// Decodes token IDs `[B, T]` into `.bfloat16` embeddings `[B, T, D]` directly from the `mmap`'d file.
    public func lookup(_ ids: [[Int]]) -> MLXArray {
        let B = ids.count
        let T = ids.first?.count ?? 0
        let total = B * T
        let D = hiddenSize
        if total == 0 {
            return MLXArray.zeros([B, 0, D], dtype: .bfloat16)
        }

        var flatOut = [Float](repeating: 0, count: total * D)
        var rowTemp = [Float](repeating: 0, count: D)

        mappedData.withUnsafeBytes { raw in
            let base = raw.baseAddress!
            var flatIdx = 0
            for b in 0 ..< B {
                for t in 0 ..< T {
                    let tok = ids[b][t]
                    let kb: Int
                    if let rtb = rowToBucketOffset {
                        kb = Int(raw.loadUnaligned(fromByteOffset: rtb + tok, as: UInt8.self))
                    } else {
                        kb = 0
                    }
                    let loc: Int
                    if let rtl = rowToLocalOffset {
                        if rowToLocalDType == "I16" {
                            loc = Int(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: rtl + tok * 2, as: Int16.self)))
                        } else if rowToLocalDType == "U16" {
                            loc = Int(UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: rtl + tok * 2, as: UInt16.self)))
                        } else {
                            loc = Int(Int32(littleEndian: raw.loadUnaligned(fromByteOffset: rtl + tok * 4, as: Int32.self)))
                        }
                    } else {
                        loc = tok
                    }

                    let bk = buckets[kb]
                    let dstBase = flatIdx * D
                    if bk.fmt == "fp16", let ds = bk.denseSlice {
                        let rOff = ds.start + loc * D * 2
                        if ds.dtype == "BF16" {
                            for d in 0 ..< D {
                                let u16 = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: rOff + d * 2, as: UInt16.self))
                                flatOut[dstBase + d] = Float(bitPattern: UInt32(u16) << 16)
                            }
                        } else {
                            for d in 0 ..< D {
                                let u16 = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: rOff + d * 2, as: UInt16.self))
                                flatOut[dstBase + d] = Float(Float16(bitPattern: u16))
                            }
                        }
                    } else if let cs = bk.codesSlice, let scs = bk.scalesSlice {
                        var scU16 = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: scs.start + loc * 2, as: UInt16.self))
                        rowTemp.withUnsafeMutableBufferPointer { qPtr in
                            withUnsafePointer(to: &scU16) { scPtr in
                                if Qwen4FormatInfo.isRtr(bk.fmt) {
                                    let steps = Qwen4FormatInfo.periodicRtrKSeq[bk.fmt]!
                                    let wpr = ((D / steps.count) * steps.reduce(0, +)) / 32
                                    let cPtr = base + cs.start + loc * wpr * 4
                                    Qwen4Kernels.decodeTrellisRowsCPU(
                                        rawBytes: cPtr, scalesF16: scPtr, lut: bk.lutHost,
                                        rows: 1, n: D, fmt: bk.fmt, out: qPtr.baseAddress!
                                    )
                                } else if let bits = Qwen4FormatInfo.lmBits(bk.fmt) {
                                    let rBytes = (D * bits) / 8
                                    let cPtr = base + cs.start + loc * rBytes
                                    Qwen4Kernels.decodeLMRowsCPU(
                                        rawBytes: cPtr, scalesF16: scPtr, levels: bk.lutHost,
                                        rows: 1, n: D, bits: bits, out: qPtr.baseAddress!
                                    )
                                }
                            }
                            Qwen4Kernels.fwhtPow2InPlace(qPtr.baseAddress!, rows: 1, dim: D)
                        }
                        for d in 0 ..< D {
                            flatOut[dstBase + d] = rowTemp[d] * bk.sInHost[d]
                        }
                    }
                    flatIdx += 1
                }
            }
        }

        let arr = MLXArray(flatOut, [B, T, D]).asType(.bfloat16)
        eval(arr)
        return arr
    }
}

// MARK: - Packed Qwen4 Linear Projection (+ Optional Row Scale & Rank-16 LoRA)

public final class PackedQwen4Linear: @unchecked Sendable {
    public let fmt: String
    public let m: Int
    public let n: Int

    private let codes: MLXArray
    private let scales: MLXArray?
    private let lut: MLXArray?
    private let sIn: MLXArray?
    private let sOut: MLXArray?
    private let blockScales: MLXArray?
    private let outer: MLXArray?
    private let sBlk: MLXArray?
    private let loraAT: MLXArray?
    private let loraBT: MLXArray?
    private let rowScale: MLXArray?

    public init(
        fmt: String,
        shape: [Int],
        tensors: [String: MLXArray],
        luts: [String: MLXArray],
        outRot: Bool = false,
        loraA: MLXArray? = nil,
        loraB: MLXArray? = nil,
        rowScale: MLXArray? = nil
    ) throws {
        self.fmt = fmt
        self.m = shape[0]
        self.n = shape[1]

        let codeKey = (fmt == "fp16") ? "dense" : "codes"
        guard let c = tensors[codeKey] else {
            throw Qwen4RuntimeError.invalidConfiguration("Missing \(codeKey) for linear [\(m)x\(n)] (\(fmt))")
        }
        self.codes = c
        self.scales = tensors["scales"]?.asType(.float16)
        if fmt == "fp16" || fmt == "nvfp4r" {
            self.lut = nil
        } else if let customLut = tensors["lut"] {
            self.lut = Qwen4FormatInfo.isRtr(fmt) ? customLut.asType(.float16) : customLut.asType(.float32)
        } else if let sharedLut = luts[fmt] {
            self.lut = Qwen4FormatInfo.isRtr(fmt) ? sharedLut.asType(.float16) : sharedLut.asType(.float32)
        } else {
            throw Qwen4RuntimeError.unsupportedFormat(fmt)
        }

        self.sIn = tensors["s_in"]?.asType(.float32)
        self.sOut = outRot ? tensors["s_out"]?.asType(.float32) : nil
        self.blockScales = tensors["block_scales"]
        self.outer = tensors["outer"]?.asType(.float32)
        self.sBlk = tensors["s_blk"]?.asType(.float32)

        if let loraA, let loraB {
            self.loraAT = contiguous(loraA.asType(.float32).transposed(1, 0))
            self.loraBT = contiguous(loraB.asType(.float32).transposed(1, 0))
        } else {
            self.loraAT = nil
            self.loraBT = nil
        }
        self.rowScale = rowScale?.asType(.float32)
    }

    public var allArrays: [MLXArray] {
        [codes, scales, lut, sIn, sOut, blockScales, outer, sBlk, loraAT, loraBT, rowScale].compactMap { $0 }
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let origLead = Array(x.shape.dropLast())
        let dt = x.dtype
        let x2 = x.reshaped(-1, n)
        var y: MLXArray

        if fmt == "fp16" {
            y = matmul(x2.asType(codes.dtype), codes.transposed(1, 0)).asType(dt)
        } else if fmt == "nvfp4r" {
            y = Qwen4Kernels.nvfp4rDenseMatmul(
                x: x2,
                codesU8: codes,
                blockScalesU8: blockScales!,
                outerF32: outer!,
                sBlkF32: sBlk!,
                m: m,
                n: n
            )
            if let sOut {
                y = Qwen4Kernels.rhtApplyOut(y, signsOutF32: sOut)
            }
            y = y.asType(dt)
        } else {
            let xr = sIn != nil ? Qwen4Kernels.rhtApplyIn(x2, signsF32: sIn!) : x2.asType(.float32)
            if Qwen4FormatInfo.isRtr(fmt) {
                y = Qwen4Kernels.trellisDenseMatmul(
                    xRot: xr, codes: codes, scalesF16: scales!, lutF16: lut!,
                    m: m, n: n, fmt: fmt
                )
            } else if let bits = Qwen4FormatInfo.lmBits(fmt) {
                y = Qwen4Kernels.lmDenseMatmul(
                    xRot: xr, codes: codes, scalesF16: scales!, levelsF32: lut!,
                    m: m, n: n, k: bits
                )
            } else {
                fatalError("Unsupported linear format \(fmt)")
            }
            if let sOut {
                y = Qwen4Kernels.rhtApplyOut(y, signsOutF32: sOut)
            }
            y = y.asType(dt)
        }

        y = y.reshaped(origLead + [m])
        if let rowScale {
            y = (y.asType(.float32) * rowScale).asType(dt)
        }
        if let loraAT, let loraBT {
            let dx = matmul(x2.asType(.float32), loraAT)
            let dy = matmul(dx, loraBT).reshaped(origLead + [m]).asType(dt)
            y = y + dy
        }
        return y
    }
}

// MARK: - Bucketed 248,320-Vocab Output LM Head (`head_packed.safetensors`)

public final class PackedQwen4LMHead: @unchecked Sendable {
    private struct Bucket {
        let fmt: String
        let m: Int
        let dense: MLXArray?
        let codes: MLXArray?
        let scales: MLXArray?
        let sIn: MLXArray?
        let lut: MLXArray?
    }

    public let vocabSize: Int
    public let hiddenSize: Int

    private let buckets: [Bucket]
    private let fullOrder: MLXArray
    private let invPerm: MLXArray

    public init(directory: URL, luts: [String: MLXArray]) throws {
        let metaURL = directory.appending(path: "head_meta.json")
        guard FileManager.default.fileExists(atPath: metaURL.path) else {
            throw Qwen4RuntimeError.missingFile("head_meta.json")
        }
        let meta = try JSONDecoder().decode(Qwen4TableMeta.self, from: Data(contentsOf: metaURL))
        self.vocabSize = meta.shape[0]
        self.hiddenSize = meta.shape[1]

        let stURL = directory.appending(path: "head_packed.safetensors")
        guard FileManager.default.fileExists(atPath: stURL.path) else {
            throw Qwen4RuntimeError.missingFile("head_packed.safetensors")
        }
        let st = try MLX.loadArrays(url: stURL)

        var orderHost: [Int32] = []
        orderHost.reserveCapacity(vocabSize)
        var built: [Bucket] = []
        built.reserveCapacity(meta.buckets.count)

        for bm in meta.buckets {
            let kb = bm.bucket
            let fmt = bm.fmt
            guard let rowsArr = st["b\(kb).rows"] else {
                throw Qwen4RuntimeError.invalidConfiguration("Missing b\(kb).rows in head_packed.safetensors")
            }
            let rI32 = rowsArr.asType(.int32)
            eval(rI32)
            orderHost.append(contentsOf: rI32.asArray(Int32.self))

            if fmt == "fp16" {
                let dense = st["b\(kb).dense"]!
                built.append(Bucket(fmt: fmt, m: bm.rows, dense: dense, codes: nil, scales: nil, sIn: nil, lut: nil))
            } else {
                let codes = st["b\(kb).codes"]!
                let scales = st["b\(kb).scales"]!.asType(.float16)
                let sIn = st["b\(kb).s_in"]!.asType(.float32)
                let rawLut = st["b\(kb).lut"] ?? luts[fmt]!
                let lut = Qwen4FormatInfo.isRtr(fmt) ? rawLut.asType(.float16) : rawLut.asType(.float32)
                built.append(Bucket(fmt: fmt, m: bm.rows, dense: nil, codes: codes, scales: scales, sIn: sIn, lut: lut))
            }
        }

        var inv = [Int32](repeating: 0, count: vocabSize)
        for (packedIdx, tokId) in orderHost.enumerated() {
            inv[Int(tokId)] = Int32(packedIdx)
        }
        self.buckets = built
        self.fullOrder = MLXArray(orderHost)
        self.invPerm = MLXArray(inv)
        eval(allArrays)
    }

    public var allArrays: [MLXArray] {
        var out = [fullOrder, invPerm]
        for b in buckets {
            out += [b.dense, b.codes, b.scales, b.sIn, b.lut].compactMap { $0 }
        }
        return out
    }

    private func computePackedLogits(_ x2: MLXArray) -> MLXArray {
        let D = hiddenSize
        var parts: [MLXArray] = []
        parts.reserveCapacity(buckets.count)
        for b in buckets {
            if b.fmt == "fp16", let dense = b.dense {
                let y = matmul(x2.asType(dense.dtype), dense.transposed(1, 0)).asType(.float32)
                parts.append(y)
            } else {
                let xr = Qwen4Kernels.rhtApplyIn(x2, signsF32: b.sIn!)
                let y: MLXArray
                if Qwen4FormatInfo.isRtr(b.fmt) {
                    y = Qwen4Kernels.trellisDenseMatmul(
                        xRot: xr, codes: b.codes!, scalesF16: b.scales!, lutF16: b.lut!,
                        m: b.m, n: D, fmt: b.fmt
                    )
                } else if let bits = Qwen4FormatInfo.lmBits(b.fmt) {
                    y = Qwen4Kernels.lmDenseMatmul(
                        xRot: xr, codes: b.codes!, scalesF16: b.scales!, levelsF32: b.lut!,
                        m: b.m, n: D, k: bits
                    )
                } else {
                    fatalError("Unsupported head bucket format \(b.fmt)")
                }
                parts.append(y)
            }
        }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: -1)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let origLead = Array(x.shape.dropLast())
        let x2 = x.reshaped(-1, hiddenSize)
        let packed = computePackedLogits(x2)
        return packed.take(invPerm, axis: -1).reshaped(origLead + [vocabSize])
    }

    /// Exact greedy argmax over all 248,320 tokens without materializing the 248K `invPerm` gather.
    public func greedyArgmax(_ x: MLXArray) -> MLXArray {
        let origLead = Array(x.shape.dropLast())
        let x2 = x.reshaped(-1, hiddenSize)
        let packed = computePackedLogits(x2)
        let bestPacked = packed.argMax(axis: -1)
        return fullOrder.take(bestPacked, axis: 0).reshaped(origLead)
    }
}

// MARK: - HyperConnection Gated Residual Mixer (`attn_hyper_connection`, `mlp_hyper_connection`, `hyper_connection_mixer`)

public final class Qwen4GatedResidual: @unchecked Sendable {
    private let hcCount: Int
    private let invHc: Float
    private let hiddenSize: Int
    private let eps: Float
    private let hcNorm: MLXArray
    private let blockInject: MLXArray?
    private let useCombine: Bool

    private let packedDown: PackedQwen4Linear?
    private let packedUp: PackedQwen4Linear?
    private let steeringDownW: MLXArray?
    private let steeringUpW: MLXArray?

    public init(
        prefix: String,
        layerIdx: Int?,
        layerTensors: [String: MLXArray]?,
        layerMeta: Qwen4LayerMeta?,
        steering: [String: MLXArray],
        luts: [String: MLXArray],
        cfg: Qwen4Config,
        useCombine: Bool
    ) throws {
        self.hcCount = cfg.hcCount
        self.invHc = 1.0 / Float(cfg.hcCount)
        self.hiddenSize = cfg.hiddenSize
        self.eps = cfg.rmsNormEps
        self.useCombine = useCombine

        guard let normW = steering["\(prefix).hc_norm.weight"] else {
            throw Qwen4RuntimeError.invalidConfiguration("Missing \(prefix).hc_norm.weight")
        }
        self.hcNorm = normW.asType(.bfloat16)
        self.blockInject = useCombine ? steering["\(prefix).block_inject_weight.weight"]?.asType(.bfloat16) : nil

        if let li = layerIdx, let lt = layerTensors, let lm = layerMeta {
            let subBase = prefix.components(separatedBy: "layers.\(li).").last ?? prefix
            func makeSub(_ name: String) throws -> PackedQwen4Linear {
                let sub = "\(subBase).\(name)"
                guard let info = lm.linears[sub] else {
                    throw Qwen4RuntimeError.invalidConfiguration("Missing linear metadata \(sub) in layer \(li)")
                }
                let pfx = "lin.\(sub)."
                var td: [String: MLXArray] = [:]
                for (k, v) in lt where k.hasPrefix(pfx) {
                    td[String(k.dropFirst(pfx.count))] = v
                }
                return try PackedQwen4Linear(
                    fmt: info.fmt,
                    shape: info.shape,
                    tensors: td,
                    luts: luts,
                    outRot: info.out_rot ?? false,
                    loraA: steering["lora.\(li).\(sub).A"],
                    loraB: steering["lora.\(li).\(sub).B"],
                    rowScale: steering["stage4_row_scale.\(li).\(sub)"]
                )
            }
            self.packedDown = try makeSub("input_mix_weight_down")
            self.packedUp = try makeSub("input_mix_weight_up")
            self.steeringDownW = nil
            self.steeringUpW = nil
        } else {
            self.packedDown = nil
            self.packedUp = nil
            self.steeringDownW = steering["\(prefix).input_mix_weight_down.weight"]?.asType(.bfloat16)
            self.steeringUpW = steering["\(prefix).input_mix_weight_up.weight"]?.asType(.bfloat16)
        }
    }

    public var allArrays: [MLXArray] {
        var out: [MLXArray] = [hcNorm]
        if let blockInject { out.append(blockInject) }
        if let steeringDownW { out.append(steeringDownW) }
        if let steeringUpW { out.append(steeringUpW) }
        if let packedDown { out += packedDown.allArrays }
        if let packedUp { out += packedUp.allArrays }
        return out
    }

    private func runDown(_ hNorm: MLXArray) -> MLXArray {
        if let packedDown { return packedDown(hNorm) }
        return qwen4SteeringLinear(hNorm, weight: steeringDownW!)
    }

    private func runUp(_ mixW: MLXArray) -> MLXArray {
        if let packedUp { return packedUp(mixW) }
        return qwen4SteeringLinear(mixW, weight: steeringUpW!)
    }

    public func mixOnly(_ hyperInput: MLXArray) -> MLXArray {
        let hNorm = Qwen4Kernels.qwen4RmsNorm(hyperInput, weight: hcNorm, eps: eps, groupSize: hiddenSize)
        let mixW = silu(runDown(hNorm) * invHc)
        let upOut = runUp(mixW)
        let lead = Array(hNorm.shape.dropLast())
        let w = sigmoid(upOut).reshaped(lead + [hcCount, hiddenSize])
        return mean(w * hNorm.reshaped(lead + [hcCount, hiddenSize]), axes: [-2])
    }

    public func mixForCombine(_ hyperInput: MLXArray) -> (mixed: MLXArray, hyperIn: MLXArray, inj: MLXArray) {
        let hNorm = Qwen4Kernels.qwen4RmsNorm(hyperInput, weight: hcNorm, eps: eps, groupSize: hiddenSize)
        let mixW = silu(runDown(hNorm) * invHc)
        let upOut = runUp(mixW)
        let lead = Array(hNorm.shape.dropLast())
        let w = sigmoid(upOut).reshaped(lead + [hcCount, hiddenSize])
        let mixed = mean(w * hNorm.reshaped(lead + [hcCount, hiddenSize]), axes: [-2])
        let inj = 2.0 * sigmoid(qwen4SteeringLinear(hNorm, weight: blockInject!) * invHc)
        return (mixed, hyperInput, inj)
    }

    public static func combine(hyperIn: MLXArray, delta: MLXArray, inj: MLXArray) -> MLXArray {
        let scaled = delta.expandedDimensions(axis: -2) * inj.expandedDimensions(axis: -1)
        return hyperIn + scaled.reshaped(hyperIn.shape)
    }
}

// MARK: - 256-Expert Hot+Cold Split MoE + Gated Shared Expert

public final class PackedQwen4MoE: @unchecked Sendable {
    private struct HotSlab {
        let codes: MLXArray
        let scales: MLXArray?
        let sIn: MLXArray?
        let sOut: MLXArray?
        let blockScales: MLXArray?
        let outer: MLXArray?
        let sBlk: MLXArray?
    }

    public let layerIdx: Int
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let numExperts: Int
    public let isSplit: Bool

    private let cfg: Qwen4Config
    private var routerWT: MLXArray
    private let sharedGateW: MLXArray
    private let sharedGate: PackedQwen4Linear
    private let sharedUp: PackedQwen4Linear
    private let sharedDown: PackedQwen4Linear

    private let guSIn: MLXArray
    private let guFmtIds: [UInt8]
    private let dnFmtIds: [UInt8]
    private let guSlots: [Int32]
    private let dnSlots: [Int32]
    private let guLuts: [String: MLXArray]
    private let dnLuts: [String: MLXArray]
    private let guSlabs: [String: HotSlab]
    private let dnSlabs: [String: HotSlab]
    private let coldStore: Qwen4ColdExpertStore?

    public init(
        layerIdx: Int,
        layerTensors: [String: MLXArray],
        layerMeta: Qwen4LayerMeta,
        steering: [String: MLXArray],
        luts: [String: MLXArray],
        cfg: Qwen4Config,
        coldStore: Qwen4ColdExpertStore?
    ) throws {
        let splitLayer = layerMeta.is_split ?? false
        self.layerIdx = layerIdx
        self.cfg = cfg
        self.isSplit = splitLayer
        self.coldStore = coldStore
        let pref = "model.language_model.layers.\(layerIdx)"

        guard let rw = steering["\(pref).mlp.gate.weight"],
              let sgw = steering["\(pref).mlp.shared_expert_gate.weight"] else {
            throw Qwen4RuntimeError.invalidConfiguration("Missing router or shared_expert_gate in layer \(layerIdx)")
        }
        self.routerWT = contiguous(rw.asType(.float32).transposed(1, 0))
        self.sharedGateW = sgw.asType(.bfloat16)

        func makeLinear(_ sub: String) throws -> PackedQwen4Linear {
            guard let info = layerMeta.linears[sub] else {
                throw Qwen4RuntimeError.invalidConfiguration("Missing \(sub) in layer \(layerIdx)")
            }
            let pfx = "lin.\(sub)."
            var td: [String: MLXArray] = [:]
            for (k, v) in layerTensors where k.hasPrefix(pfx) {
                td[String(k.dropFirst(pfx.count))] = v
            }
            return try PackedQwen4Linear(
                fmt: info.fmt,
                shape: info.shape,
                tensors: td,
                luts: luts,
                outRot: info.out_rot ?? false,
                loraA: steering["lora.\(layerIdx).\(sub).A"],
                loraB: steering["lora.\(layerIdx).\(sub).B"],
                rowScale: steering["stage4_row_scale.\(layerIdx).\(sub)"]
            )
        }

        self.sharedGate = try makeLinear("mlp.shared_expert.gate_proj")
        self.sharedUp = try makeLinear("mlp.shared_expert.up_proj")
        self.sharedDown = try makeLinear("mlp.shared_expert.down_proj")

        self.guSIn = layerTensors["exp.gu.s_in"]!.asType(.float32)

        let guFmtArr = layerTensors["exp.gu.fmt"]!.asType(.uint8)
        let dnFmtArr = layerTensors["exp.dn.fmt"]!.asType(.uint8)
        let guSlotKey = splitLayer ? "exp.gu.hot_slot" : "exp.gu.slot"
        let dnSlotKey = splitLayer ? "exp.dn.hot_slot" : "exp.dn.slot"
        let guSlotArr = layerTensors[guSlotKey]!.asType(.int32)
        let dnSlotArr = layerTensors[dnSlotKey]!.asType(.int32)
        eval(guFmtArr, dnFmtArr, guSlotArr, dnSlotArr)

        self.guFmtIds = guFmtArr.asArray(UInt8.self)
        self.dnFmtIds = dnFmtArr.asArray(UInt8.self)
        self.guSlots = guSlotArr.asArray(Int32.self)
        self.dnSlots = dnSlotArr.asArray(Int32.self)

        let em = layerMeta.experts
        self.hiddenSize = em.hidden_size
        self.intermediateSize = em.intermediate_size
        self.numExperts = self.guFmtIds.count

        func resolveSideLuts(side: String, metaMap: [String: Qwen4ExpertFormatInfo], fmtIds: [UInt8]) throws -> [String: MLXArray] {
            var out = luts
            let uniqFids = Set(fmtIds)
            for fid in uniqFids {
                guard let fmt = Qwen4FormatInfo.idToFmt[fid] else { continue }
                let info = metaMap[fmt]
                let key = info?.lut_key
                let local = "exp.\(side).\(fmt).lut"
                if let key, let t = layerTensors[key] {
                    out[fmt] = t
                } else if let key, key != fmt, let t = luts[key] {
                    out[fmt] = t
                } else if let t = layerTensors[local] {
                    out[fmt] = t
                } else if let key, key != fmt {
                    throw Qwen4RuntimeError.invalidConfiguration("Missing \(side) LUT \(key) for \(fmt)")
                }
            }
            return out
        }

        self.guLuts = try resolveSideLuts(side: "gu", metaMap: em.gu_formats, fmtIds: self.guFmtIds)
        self.dnLuts = try resolveSideLuts(side: "dn", metaMap: em.dn_formats, fmtIds: self.dnFmtIds)

        func buildSlabs(
            side: String,
            metaMap: [String: Qwen4ExpertFormatInfo],
            fmtIds: [UInt8],
            slots: [Int32],
            outWidth: Int
        ) -> [String: HotSlab] {
            var unrotated: Set<String> = ["nvfp4r"]
            for (fmt, info) in metaMap where info.out_rot == false {
                unrotated.insert(fmt)
            }
            var residentFormats: Set<String> = []
            if splitLayer {
                for (e, slot) in slots.enumerated() where slot >= 0 {
                    if let f = Qwen4FormatInfo.idToFmt[fmtIds[e]] {
                        residentFormats.insert(f)
                    }
                }
            } else {
                residentFormats = Set(metaMap.keys)
            }

            var slabs: [String: HotSlab] = [:]
            for fmt in residentFormats {
                let pfx = "exp.\(side).\(fmt)."
                guard let codes = layerTensors[pfx + "codes"] else { continue }
                if fmt == "nvfp4r" {
                    slabs[fmt] = HotSlab(
                        codes: codes,
                        scales: nil,
                        sIn: nil,
                        sOut: nil,
                        blockScales: layerTensors[pfx + "block_scales"],
                        outer: layerTensors[pfx + "outer"]?.asType(.float32),
                        sBlk: layerTensors[pfx + "s_blk"]?.asType(.float32)
                    )
                } else {
                    let scales = layerTensors[pfx + "scales"]?.asType(.float16)
                    let count = codes.dim(0)
                    var sIn: MLXArray?
                    if side == "dn", let inBitsArr = layerTensors[pfx + "s_in_bits"] {
                        let u8 = inBitsArr.asType(.uint8)
                        eval(u8)
                        let signs = Qwen4FormatInfo.unpackSigns(u8.asArray(UInt8.self), rowCount: count, width: em.intermediate_size)
                        sIn = MLXArray(signs, [count, em.intermediate_size])
                    }
                    var sOut: MLXArray?
                    if !unrotated.contains(fmt), let outBitsArr = layerTensors[pfx + "s_out_bits"] {
                        let u8 = outBitsArr.asType(.uint8)
                        eval(u8)
                        let signs = Qwen4FormatInfo.unpackSigns(u8.asArray(UInt8.self), rowCount: count, width: outWidth)
                        sOut = MLXArray(signs, [count, outWidth])
                    }
                    slabs[fmt] = HotSlab(
                        codes: codes, scales: scales, sIn: sIn, sOut: sOut,
                        blockScales: nil, outer: nil, sBlk: nil
                    )
                }
            }
            return slabs
        }

        self.guSlabs = buildSlabs(
            side: "gu", metaMap: em.gu_formats, fmtIds: self.guFmtIds, slots: self.guSlots, outWidth: 2 * em.intermediate_size
        )
        self.dnSlabs = buildSlabs(
            side: "dn", metaMap: em.dn_formats, fmtIds: self.dnFmtIds, slots: self.dnSlots, outWidth: em.hidden_size
        )
    }

    public var allArrays: [MLXArray] {
        var out = [routerWT, sharedGateW, guSIn]
        out += sharedGate.allArrays + sharedUp.allArrays + sharedDown.allArrays
        for s in guSlabs.values {
            out += [s.codes, s.scales, s.sIn, s.sOut, s.blockScales, s.outer, s.sBlk].compactMap { $0 }
        }
        for s in dnSlabs.values {
            out += [s.codes, s.scales, s.sIn, s.sOut, s.blockScales, s.outer, s.sBlk].compactMap { $0 }
        }
        return out
    }

    public func setRouterWeight(_ weight: MLXArray) {
        let wt = contiguous(weight.asType(.float32).transposed(1, 0))
        eval(wt)
        self.routerWT = wt
    }

    private func projectExpertSide(
        fmt: String,
        codes: MLXArray,
        scales: MLXArray?,
        sIn: MLXArray?,
        sOut: MLXArray?,
        blockScales: MLXArray?,
        outer: MLXArray?,
        sBlk: MLXArray?,
        x: MLXArray,
        xPreRotated: MLXArray?,
        m: Int,
        n: Int,
        tables: [String: MLXArray]
    ) -> MLXArray {
        if fmt == "nvfp4r" {
            var y = Qwen4Kernels.nvfp4rDenseMatmul(
                x: x, codesU8: codes, blockScalesU8: blockScales!, outerF32: outer!, sBlkF32: sBlk!, m: m, n: n
            )
            if let sOut { y = Qwen4Kernels.rhtApplyOut(y, signsOutF32: sOut) }
            return y
        }
        let xr = xPreRotated ?? Qwen4Kernels.rhtApplyIn(x, signsF32: sIn!)
        let lut = tables[fmt]!
        var y: MLXArray
        if Qwen4FormatInfo.isRtr(fmt) {
            y = Qwen4Kernels.trellisDenseMatmul(
                xRot: xr, codes: codes, scalesF16: scales!, lutF16: lut.asType(.float16), m: m, n: n, fmt: fmt
            )
        } else if let bits = Qwen4FormatInfo.lmBits(fmt) {
            y = Qwen4Kernels.lmDenseMatmul(
                xRot: xr, codes: codes, scalesF16: scales!, levelsF32: lut.asType(.float32), m: m, n: n, k: bits
            )
        } else {
            fatalError("Unsupported expert format \(fmt)")
        }
        if let sOut {
            y = Qwen4Kernels.rhtApplyOut(y, signsOutF32: sOut)
        }
        return y
    }

    private func runSingleExpert(eid: Int, x: MLXArray, xrGU: MLXArray) throws -> MLXArray {
        let gf = Qwen4FormatInfo.idToFmt[guFmtIds[eid]]!
        let df = Qwen4FormatInfo.idToFmt[dnFmtIds[eid]]!
        let I = intermediateSize
        let H = hiddenSize

        if guSlots[eid] >= 0 {
            let gSlot = Int(guSlots[eid])
            let dSlot = Int(dnSlots[eid])
            let gs = guSlabs[gf]!
            let ds = dnSlabs[df]!
            let guOut = projectExpertSide(
                fmt: gf,
                codes: gs.codes[gSlot],
                scales: gs.scales?[gSlot],
                sIn: nil,
                sOut: gs.sOut?[gSlot],
                blockScales: gs.blockScales?[gSlot],
                outer: gs.outer?[gSlot],
                sBlk: gs.sBlk?[gSlot],
                x: x,
                xPreRotated: xrGU,
                m: 2 * I,
                n: H,
                tables: guLuts
            ).asType(x.dtype)
            let mid = silu(guOut[0..., 0 ..< I]) * guOut[0..., I ..< (2 * I)]
            return projectExpertSide(
                fmt: df,
                codes: ds.codes[dSlot],
                scales: ds.scales?[dSlot],
                sIn: ds.sIn?[dSlot],
                sOut: ds.sOut?[dSlot],
                blockScales: ds.blockScales?[dSlot],
                outer: ds.outer?[dSlot],
                sBlk: ds.sBlk?[dSlot],
                x: mid,
                xPreRotated: nil,
                m: H,
                n: I,
                tables: dnLuts
            )
        } else {
            guard let store = coldStore else {
                throw Qwen4RuntimeError.ioError("Cold expert \(eid) requested on layer \(layerIdx) without ColdExpertStore")
            }
            let cold = try store.getExpert(layerIdx: layerIdx, expertId: eid)
            let guOut = projectExpertSide(
                fmt: cold.gu.fmt,
                codes: cold.gu.codes,
                scales: cold.gu.scales,
                sIn: nil,
                sOut: cold.gu.sOut,
                blockScales: cold.gu.blockScales,
                outer: cold.gu.outer,
                sBlk: cold.gu.sBlk,
                x: x,
                xPreRotated: xrGU,
                m: 2 * I,
                n: H,
                tables: guLuts
            ).asType(x.dtype)
            let mid = silu(guOut[0..., 0 ..< I]) * guOut[0..., I ..< (2 * I)]
            return projectExpertSide(
                fmt: cold.dn.fmt,
                codes: cold.dn.codes,
                scales: cold.dn.scales,
                sIn: cold.dn.sIn,
                sOut: cold.dn.sOut,
                blockScales: cold.dn.blockScales,
                outer: cold.dn.outer,
                sBlk: cold.dn.sBlk,
                x: mid,
                xPreRotated: nil,
                m: H,
                n: I,
                tables: dnLuts
            )
        }
    }

    public func callAsFunction(_ hiddenStates: MLXArray) throws -> MLXArray {
        let B = hiddenStates.dim(0)
        let T = hiddenStates.dim(1)
        let H = hiddenStates.dim(2)
        let x = hiddenStates.reshaped(-1, H)
        let N = x.dim(0)
        let k = min(cfg.numExpertsPerTok, numExperts)
        let kth = min(k, numExperts - 1)

        // Gated shared expert
        let shG = sharedGate(x)
        let shU = sharedUp(x)
        var sh = sharedDown(silu(shG) * shU)
        sh = sigmoid(qwen4SteeringLinear(x, weight: sharedGateW)) * sh

        // Router top-k selection
        let logits = matmul(x.asType(.float32), routerWT)
        let probs = softmax(logits, axis: -1)
        let part: MLXArray
        if k == numExperts {
            part = broadcast(MLXArray(0 ..< Int32(numExperts)).reshaped(1, numExperts), to: [N, numExperts])
        } else {
            part = argPartition(-probs, kth: kth, axis: -1)[0..., 0 ..< k]
        }
        var topW = takeAlong(probs, part, axis: -1)
        if cfg.normTopkProb {
            topW = topW / sum(topW, axes: [-1], keepDims: true)
        }

        // Chunk prefill into bounded 32-token windows (32 * 8 = 256 routed slots) so cold experts never pile up in RAM
        let chunkN = max(1, 256 / max(1, k))
        if N <= chunkN {
            return try streamExpertsChunk(x: x, part: part, topW: topW, sh: sh).reshaped(B, T, H)
        }
        var chunks: [MLXArray] = []
        var start = 0
        while start < N {
            let end = min(N, start + chunkN)
            let cOut = try streamExpertsChunk(
                x: x[start ..< end],
                part: part[start ..< end],
                topW: topW[start ..< end],
                sh: sh[start ..< end]
            )
            eval(cOut)
            chunks.append(cOut)
            start = end
        }
        return concatenated(chunks, axis: 0).reshaped(B, T, H)
    }

    private func streamExpertsChunk(x: MLXArray, part: MLXArray, topW: MLXArray, sh: MLXArray) throws -> MLXArray {
        let N = x.dim(0)
        let H = x.dim(1)
        let k = part.dim(1)

        let partI32 = part.reshaped(-1).asType(.int32)
        let xrAll = Qwen4Kernels.rhtApplyIn(x, signsF32: guSIn)
        eval(partI32, xrAll)
        let flatIds = partI32.asArray(Int32.self)

        // Group flat slot positions [0 ..< N*k] by unique expert ID so each cold expert is loaded at most once per chunk
        var byExpert: [Int: [Int]] = [:]
        for (slotPos, rawEid) in flatIds.enumerated() {
            byExpert[Int(rawEid), default: []].append(slotPos)
        }
        let sortedEids = byExpert.keys.sorted()

        var allPositions: [Int] = []
        allPositions.reserveCapacity(flatIds.count)
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(sortedEids.count)

        for eid in sortedEids {
            let positions = byExpert[eid]!
            let tokIndices = MLXArray(positions.map { Int32($0 / k) })
            let xSub = x.take(tokIndices, axis: 0)
            let xrSub = xrAll.take(tokIndices, axis: 0)
            let y = try runSingleExpert(eid: eid, x: xSub, xrGU: xrSub).asType(.float32)
            if guSlots[eid] < 0 {
                // Break lazy graph reference to cold weights immediately before staging another cold expert
                eval(y)
            }
            allPositions.append(contentsOf: positions)
            outputs.append(y)
        }

        // Compute inverse permutation to restore router slot order [N * k, H]
        var invOrder = [Int32](repeating: 0, count: allPositions.count)
        for (concatIdx, origSlot) in allPositions.enumerated() {
            invOrder[origSlot] = Int32(concatIdx)
        }
        let orderArr = MLXArray(invOrder)
        let catOut = outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 0)
        let routed = catOut.take(orderArr, axis: 0).reshaped(N, k, H)
        let reduced = sum(routed * topW.expandedDimensions(axis: -1), axes: [1]).asType(sh.dtype)
        return reduced + sh
    }
}

// MARK: - Inference Cache (BF16 / Q8_0 / Q4_0 KV + GDN + QSA Sparse Indexer + PLE + Speculative Rollback)

public final class Qwen4Cache: @unchecked Sendable {
    public let cfg: Qwen4Config
    public let kvMode: Qwen4KVMode
    public let bits: Int
    public let rawRingSize: Int
    public private(set) var capacity: Int
    public var seenTokens: Int = 0
    public var ropeDelta: Int = 0

    public var gdnConv: [Int: MLXArray] = [:]
    public var gdnRec: [Int: MLXArray] = [:]
    public var kCache: [Int: MLXArray] = [:]
    public var vCache: [Int: MLXArray] = [:]
    public var kScale: [Int: MLXArray] = [:]
    public var vScale: [Int: MLXArray] = [:]
    public var kBias: [Int: MLXArray] = [:]
    public var vBias: [Int: MLXArray] = [:]
    public var qsaKRaw: [Int: MLXArray] = [:]
    public var qsaKCmp: [Int: MLXArray] = [:]
    public var pleCtx: [Int: [[Int]]] = [:]
    public var pleConv: [Int: MLXArray] = [:]

    // Speculative verification rollback history
    public var gdnConvHist: [Int: [MLXArray]] = [:]
    public var gdnRecHist: [Int: [MLXArray]] = [:]
    public var pleConvHist: [Int: [MLXArray]] = [:]
    public var qsaRawHist: [Int: (oldRing: MLXArray, incoming: MLXArray)] = [:]
    public var pleCtxHist: [Int: [[Int]]] = [:]

    public init(cfg: Qwen4Config, maxSeq: Int = 2048, kvMode: Qwen4KVMode = .bf16) {
        self.cfg = cfg
        self.kvMode = kvMode
        self.bits = kvMode.quantizationBits
        self.rawRingSize = max(8, 2 * cfg.indexerCompressRatio)
        let gs = max(1, cfg.indexerCompressRatio)
        self.capacity = ((max(64, maxSeq) + gs - 1) / gs) * gs
    }

    public func clear() {
        seenTokens = 0
        ropeDelta = 0
        gdnConv.removeAll()
        gdnRec.removeAll()
        kCache.removeAll()
        vCache.removeAll()
        kScale.removeAll()
        vScale.removeAll()
        kBias.removeAll()
        vBias.removeAll()
        qsaKRaw.removeAll()
        qsaKCmp.removeAll()
        pleCtx.removeAll()
        pleConv.removeAll()
        clearVerifyHistory()
    }

    public func clearVerifyHistory() {
        gdnConvHist.removeAll()
        gdnRecHist.removeAll()
        pleConvHist.removeAll()
        qsaRawHist.removeAll()
        pleCtxHist.removeAll()
    }

    public func rollbackVerify(nKeep: Int, startPos: Int) {
        let idx = max(0, nKeep - 1)
        for (li, hl) in gdnConvHist where idx < hl.count { gdnConv[li] = hl[idx] }
        for (li, hl) in gdnRecHist where idx < hl.count { gdnRec[li] = hl[idx] }
        for (li, hl) in pleConvHist where idx < hl.count { pleConv[li] = hl[idx] }
        for (li, pair) in qsaRawHist {
            qsaKRaw[li] = qwen4WriteRing(ring: pair.oldRing, raw: pair.incoming[0..., 0 ..< nKeep], start: startPos)
        }
        let ctxLen = cfg.ngramSize - 1
        for (li, hist) in pleCtxHist {
            pleCtx[li] = hist.map { row in
                Array(row[nKeep ..< (nKeep + ctxLen)])
            }
        }
        seenTokens = startPos + nKeep
        clearVerifyHistory()
    }

    public func ensureCapacity(_ needed: Int) {
        guard needed > capacity else { return }
        let gs = max(1, cfg.indexerCompressRatio)
        let newCap = qwen4GrownCapacity(current: capacity, needed: needed, alignment: gs)
        for li in Array(kCache.keys) { kCache[li] = qwen4PadCapacity(kCache[li]!, axis: 2, capacity: newCap) }
        for li in Array(vCache.keys) { vCache[li] = qwen4PadCapacity(vCache[li]!, axis: 2, capacity: newCap) }
        for li in Array(kScale.keys) { kScale[li] = qwen4PadCapacity(kScale[li]!, axis: 2, capacity: newCap) }
        for li in Array(vScale.keys) { vScale[li] = qwen4PadCapacity(vScale[li]!, axis: 2, capacity: newCap) }
        for li in Array(kBias.keys) { kBias[li] = qwen4PadCapacity(kBias[li]!, axis: 2, capacity: newCap) }
        for li in Array(vBias.keys) { vBias[li] = qwen4PadCapacity(vBias[li]!, axis: 2, capacity: newCap) }
        for li in Array(qsaKCmp.keys) { qsaKCmp[li] = qwen4PadCapacity(qsaKCmp[li]!, axis: 1, capacity: newCap / gs) }
        capacity = newCap
    }

    public func appendKV(layerIdx: Int, start: Int, k: MLXArray, v: MLXArray) -> (kParts: [MLXArray], vParts: [MLXArray]) {
        let len = k.dim(2)
        if bits == 0 {
            if kCache[layerIdx] == nil {
                kCache[layerIdx] = MLXArray.zeros([k.dim(0), k.dim(1), capacity, k.dim(3)], dtype: k.dtype)
                vCache[layerIdx] = MLXArray.zeros([v.dim(0), v.dim(1), capacity, v.dim(3)], dtype: v.dtype)
            }
            kCache[layerIdx]![0..., 0..., start ..< (start + len), 0...] = k
            vCache[layerIdx]![0..., 0..., start ..< (start + len), 0...] = v
            return ([kCache[layerIdx]!], [vCache[layerIdx]!])
        } else {
            let (kq, ks, kbOpt) = quantized(k, groupSize: 32, bits: bits)
            let (vq, vs, vbOpt) = quantized(v, groupSize: 32, bits: bits)
            let kb = kbOpt!
            let vb = vbOpt!
            if kCache[layerIdx] == nil {
                kCache[layerIdx] = MLXArray.zeros([kq.dim(0), kq.dim(1), capacity, kq.dim(3)], dtype: kq.dtype)
                kScale[layerIdx] = MLXArray.zeros([ks.dim(0), ks.dim(1), capacity, ks.dim(3)], dtype: ks.dtype)
                kBias[layerIdx] = MLXArray.zeros([kb.dim(0), kb.dim(1), capacity, kb.dim(3)], dtype: kb.dtype)
                vCache[layerIdx] = MLXArray.zeros([vq.dim(0), vq.dim(1), capacity, vq.dim(3)], dtype: vq.dtype)
                vScale[layerIdx] = MLXArray.zeros([vs.dim(0), vs.dim(1), capacity, vs.dim(3)], dtype: vs.dtype)
                vBias[layerIdx] = MLXArray.zeros([vb.dim(0), vb.dim(1), capacity, vb.dim(3)], dtype: vb.dtype)
            }
            kCache[layerIdx]![0..., 0..., start ..< (start + len), 0...] = kq
            kScale[layerIdx]![0..., 0..., start ..< (start + len), 0...] = ks
            kBias[layerIdx]![0..., 0..., start ..< (start + len), 0...] = kb
            vCache[layerIdx]![0..., 0..., start ..< (start + len), 0...] = vq
            vScale[layerIdx]![0..., 0..., start ..< (start + len), 0...] = vs
            vBias[layerIdx]![0..., 0..., start ..< (start + len), 0...] = vb
            return (
                [kCache[layerIdx]!, kScale[layerIdx]!, kBias[layerIdx]!],
                [vCache[layerIdx]!, vScale[layerIdx]!, vBias[layerIdx]!]
            )
        }
    }

    public func materialize(_ extras: [MLXArray] = []) {
        var all = extras
        all += gdnRec.values
        all += gdnConv.values
        all += pleConv.values
        all += qsaKRaw.values
        all += qsaKCmp.values
        all += kCache.values
        all += vCache.values
        all += kScale.values
        all += vScale.values
        all += kBias.values
        all += vBias.values
        if !all.isEmpty {
            eval(all)
        }
    }
}

// MARK: - QSA Sparse & Causal Full Attention Helper

private func unpackKV(_ parts: [MLXArray], bits: Int) -> MLXArray {
    if bits == 0 { return parts[0] }
    return dequantized(parts[0], scales: parts[1], biases: parts[2], groupSize: 32, bits: bits)
}

private func gatherKV(_ parts: [MLXArray], indices: MLXArray, bits: Int) -> MLXArray {
    // indices: [1, nQueries, selectedCount], parts[0]: [1, kvHeads, cap, D]
    let n = indices.dim(1)
    let count = indices.dim(2)
    let kvHeads = parts[0].dim(1)
    let flatIdx = indices.reshaped(-1) // [n * count]
    let gatheredParts = parts.map { arr -> MLXArray in
        // arr[0]: [kvHeads, cap, D] -> take along axis 1 -> [kvHeads, n * count, D]
        let sub = arr[0].take(flatIdx, axis: 1)
        return sub.reshaped(kvHeads, n, count, -1).transposed(1, 0, 2, 3) // [n, kvHeads, count, D]
    }
    return unpackKV(gatheredParts, bits: bits)
}

private func runQSAAttention(
    q: MLXArray,
    iq: MLXArray,
    groups: MLXArray?,
    kParts: [MLXArray],
    vParts: [MLXArray],
    start: Int,
    gs: Int,
    budget: Int,
    bits: Int
) -> MLXArray {
    let b = q.dim(0)
    let heads = q.dim(1)
    let length = q.dim(2)
    let dim = q.dim(3)
    let end = start + length
    let scale = Float(1.0 / Double(dim).squareRoot())

    if end <= budget || groups == nil || b != 1 {
        let k = unpackKV(kParts.map { $0[0..., 0..., 0 ..< end, 0...] }, bits: bits)
        let v = unpackKV(vParts.map { $0[0..., 0..., 0 ..< end, 0...] }, bits: bits)
        var tiles: [MLXArray] = []
        var t = 0
        while t < length {
            let hi = min(t + 8, length)
            let maskMode: MLXFast.ScaledDotProductAttentionMaskMode = (hi - t > 1) ? .causal : .none
            let out = MLXFast.scaledDotProductAttention(
                queries: q[0..., 0..., t ..< hi, 0...],
                keys: k[0..., 0..., 0 ..< (start + hi), 0...],
                values: v[0..., 0..., 0 ..< (start + hi), 0...],
                scale: scale,
                mask: maskMode
            )
            tiles.append(out)
            t += 8
        }
        return tiles.count == 1 ? tiles[0] : concatenated(tiles, axis: 2)
    }

    // Long-context (> 2048 tokens) QSA compressed-group sparse attention
    let cmpGroups = groups!
    let offsets = MLXArray(0 ..< Int32(gs)).reshaped(1, 1, 1, gs)
    let keys = (end / gs > budget / gs)
        ? cmpGroups[0..., 0 ..< (end / gs), 0...].asType(.float32).transposed(0, 2, 1)
        : nil

    var outputs: [MLXArray] = []
    var t = 0
    while t < length {
        let n = min(16, length - t)
        let counts = MLXArray(Int32(start + t + 1) ..< Int32(start + t + n + 1)).reshaped(1, n, 1)
        let complete = counts / Int32(gs)
        let nGroups = (start + t + n) / gs
        let keep = min(budget / gs, nGroups)
        let candidates = MLXArray(0 ..< Int32(nGroups))

        let selected: MLXArray
        if keep == nGroups || keys == nil {
            selected = broadcast(candidates.reshaped(1, 1, keep), to: [1, n, keep])
        } else {
            let iqTile = iq[0..., t ..< (t + n), 0..., 0...].reshaped(1, n * iq.dim(2), -1).asType(.float32)
            let rawScores = maximum(matmul(iqTile, keys![0..., 0..., 0 ..< nGroups]), MLXArray(Float(0.0)))
                .reshaped(1, n, iq.dim(2), nGroups)
                .sum(axes: [2])
            let maskedScores = which(
                candidates.reshaped(1, 1, nGroups) .< complete,
                rawScores,
                MLXArray(-Float.infinity)
            )
            selected = argSort(-maskedScores, axis: -1)[0..., 0..., 0 ..< keep].asType(.int32)
        }

        let tokens = (selected.expandedDimensions(axis: -1) * Int32(gs) + offsets).reshaped(1, n, keep * gs)
        let tails = broadcast(complete * Int32(gs), to: [1, n, gs]) + MLXArray(0 ..< Int32(gs)).reshaped(1, 1, gs)
        var indices = concatenated([tokens, tails], axis: -1)
        let valid = concatenated([tokens .< (complete * Int32(gs)), tails .< counts], axis: -1)
        indices = minimum(indices, MLXArray(Int32(end - 1)))

        let gatherTile = 4
        var lo = 0
        while lo < n {
            let hi = min(lo + gatherTile, n)
            let batch = hi - lo
            let qt = q[0..., 0..., (t + lo) ..< (t + hi), 0...].transposed(0, 2, 1, 3).reshaped(batch, heads, 1, dim)
            let kt = gatherKV(kParts, indices: indices[0..., lo ..< hi, 0...], bits: bits)
            let vt = gatherKV(vParts, indices: indices[0..., lo ..< hi, 0...], bits: bits)
            let maskFloat = which(
                valid[0..., lo ..< hi, 0...].reshaped(batch, 1, 1, -1),
                MLXArray(Float(0.0)),
                MLXArray(-Float.infinity)
            ).asType(qt.dtype)
            let out = MLXFast.scaledDotProductAttention(
                queries: qt, keys: kt, values: vt, scale: scale, mask: maskFloat
            )
            if length > gatherTile { eval(out) }
            outputs.append(out.reshaped(1, batch, heads, dim).transposed(0, 2, 1, 3))
            lo += gatherTile
        }
        t += 16
    }
    return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 2)
}

// MARK: - Hybrid Qwen4 Decoder Layer (PLE + HyperConnections + GatedDeltaNet / Full Attention + 256-Expert MoE)

public final class Qwen4DecoderLayer: @unchecked Sendable {
    public let layerIdx: Int
    public let layerType: String
    public let hasPLE: Bool

    private let cfg: Qwen4Config
    private let attnHC: Qwen4GatedResidual
    private let mlpHC: Qwen4GatedResidual
    public let mlp: PackedQwen4MoE

    // Optional Layer-2 PLE fields (`(layerIdx + 1) in cfg.pleLayerIds`)
    private let pleReader: Qwen4PLETableReader?
    private let pleKeyProj: PackedQwen4Linear?
    private let pleValueProj: PackedQwen4Linear?
    private let pleNormKey: MLXArray?
    private let pleNormQuery: MLXArray?
    private let pleNormConv: MLXArray?
    private let pleConvW: MLXArray?
    private let pleMult: [Int64]
    private let pleVSizes: [Int64]
    private let pleOffsets: [Int64]
    private let pleDilation: Int
    private let pleStateLen: Int

    // Linear Attention (GatedDeltaNet) fields
    private let inProjQKV: PackedQwen4Linear?
    private let inProjZ: PackedQwen4Linear?
    private let outProj: PackedQwen4Linear?
    private let inProjA: MLXArray?
    private let inProjB: MLXArray?
    private let convW: MLXArray?
    private let aExpNeg: MLXArray?
    private let dtBias: MLXArray?
    private let gdnNormW: MLXArray?
    private let keyDim: Int
    private let valDim: Int

    // Full Attention + QSA Indexer fields
    private let qProj: PackedQwen4Linear?
    private let kProj: PackedQwen4Linear?
    private let vProj: PackedQwen4Linear?
    private let oProj: PackedQwen4Linear?
    private let qNorm: MLXArray?
    private let kNorm: MLXArray?
    private let idxQKW: MLXArray?
    private let idxQNorm: MLXArray?
    private let idxKNorm: MLXArray?

    public init(
        layerIdx: Int,
        layerTensors: [String: MLXArray],
        layerMeta: Qwen4LayerMeta,
        steering: [String: MLXArray],
        luts: [String: MLXArray],
        cfg: Qwen4Config,
        pleReader: Qwen4PLETableReader?,
        coldStore: Qwen4ColdExpertStore?
    ) throws {
        self.layerIdx = layerIdx
        self.cfg = cfg
        self.layerType = cfg.layerTypes[layerIdx]
        let pref = "model.language_model.layers.\(layerIdx)"

        func makeLinear(_ sub: String) throws -> PackedQwen4Linear {
            guard let info = layerMeta.linears[sub] else {
                throw Qwen4RuntimeError.invalidConfiguration("Missing \(sub) in layer \(layerIdx)")
            }
            let pfx = "lin.\(sub)."
            var td: [String: MLXArray] = [:]
            for (k, v) in layerTensors where k.hasPrefix(pfx) {
                td[String(k.dropFirst(pfx.count))] = v
            }
            return try PackedQwen4Linear(
                fmt: info.fmt,
                shape: info.shape,
                tensors: td,
                luts: luts,
                outRot: info.out_rot ?? false,
                loraA: steering["lora.\(layerIdx).\(sub).A"],
                loraB: steering["lora.\(layerIdx).\(sub).B"],
                rowScale: steering["stage4_row_scale.\(layerIdx).\(sub)"]
            )
        }

        self.attnHC = try Qwen4GatedResidual(
            prefix: "\(pref).attn_hyper_connection", layerIdx: layerIdx,
            layerTensors: layerTensors, layerMeta: layerMeta, steering: steering, luts: luts, cfg: cfg, useCombine: true
        )
        self.mlpHC = try Qwen4GatedResidual(
            prefix: "\(pref).mlp_hyper_connection", layerIdx: layerIdx,
            layerTensors: layerTensors, layerMeta: layerMeta, steering: steering, luts: luts, cfg: cfg, useCombine: true
        )
        self.mlp = try PackedQwen4MoE(
            layerIdx: layerIdx, layerTensors: layerTensors, layerMeta: layerMeta,
            steering: steering, luts: luts, cfg: cfg, coldStore: coldStore
        )

        self.hasPLE = cfg.pleLayerIds.contains(layerIdx + 1)
        self.pleDilation = cfg.ngramSize
        self.pleStateLen = (cfg.pleConvKernelSize - 1) * cfg.ngramSize

        if self.hasPLE {
            guard let pleReader else {
                throw Qwen4RuntimeError.missingFile("ple_ngram_meta.json (required by layer \(layerIdx))")
            }
            self.pleReader = pleReader
            self.pleKeyProj = try makeLinear("ple.key_proj")
            self.pleValueProj = try makeLinear("ple.value_proj")
            self.pleNormKey = steering["\(pref).ple.norm_key.weight"]!.asType(.bfloat16)
            self.pleNormQuery = steering["\(pref).ple.norm_query.weight"]!.asType(.bfloat16)
            self.pleNormConv = steering["\(pref).ple.norm_conv.weight"]!.asType(.bfloat16)
            let rawPleConv = steering["\(pref).ple.conv1d.weight"]!
            self.pleConvW = contiguous(rawPleConv.squeezed(axis: 1).transposed(1, 0).asType(.float32))

            let multArr = steering["\(pref).ple.ple_embedding.layer_multipliers"]!.asType(.int64)
            let vsArr = steering["\(pref).ple.ple_embedding.ngram_heads_vocab_sizes"]!.asType(.int64)
            let offArr = steering["\(pref).ple.ple_embedding.ngram_heads_offsets"]!.asType(.int64)
            eval(multArr, vsArr, offArr)
            self.pleMult = multArr.asArray(Int64.self)
            self.pleVSizes = vsArr.asArray(Int64.self)
            self.pleOffsets = offArr.asArray(Int64.self)
        } else {
            self.pleReader = nil
            self.pleKeyProj = nil
            self.pleValueProj = nil
            self.pleNormKey = nil
            self.pleNormQuery = nil
            self.pleNormConv = nil
            self.pleConvW = nil
            self.pleMult = []
            self.pleVSizes = []
            self.pleOffsets = []
        }

        self.keyDim = cfg.linearNumKeyHeads * cfg.linearKeyHeadDim
        self.valDim = cfg.linearNumValueHeads * cfg.linearValueHeadDim

        if self.layerType == "linear_attention" {
            self.inProjQKV = try makeLinear("linear_attn.in_proj_qkv")
            self.inProjZ = try makeLinear("linear_attn.in_proj_z")
            self.outProj = try makeLinear("linear_attn.out_proj")
            self.inProjA = steering["\(pref).linear_attn.in_proj_a.weight"]!.asType(.bfloat16)
            self.inProjB = steering["\(pref).linear_attn.in_proj_b.weight"]!.asType(.bfloat16)
            let rawConv = steering["\(pref).linear_attn.conv1d.weight"]!
            self.convW = contiguous(rawConv.squeezed(axis: 1).transposed(1, 0).asType(.float32))
            let aLog = steering["\(pref).linear_attn.A_log"]!.asType(.float32)
            self.aExpNeg = -exp(aLog)
            self.dtBias = steering["\(pref).linear_attn.dt_bias"]!.asType(.float32)
            self.gdnNormW = steering["\(pref).linear_attn.norm.weight"]!.asType(.bfloat16)

            self.qProj = nil; self.kProj = nil; self.vProj = nil; self.oProj = nil
            self.qNorm = nil; self.kNorm = nil; self.idxQKW = nil; self.idxQNorm = nil; self.idxKNorm = nil
        } else {
            self.qProj = try makeLinear("self_attn.q_proj")
            self.kProj = try makeLinear("self_attn.k_proj")
            self.vProj = try makeLinear("self_attn.v_proj")
            self.oProj = try makeLinear("self_attn.o_proj")
            self.qNorm = steering["\(pref).self_attn.q_norm.weight"]!.asType(.bfloat16)
            self.kNorm = steering["\(pref).self_attn.k_norm.weight"]!.asType(.bfloat16)
            self.idxQKW = steering["\(pref).self_attn.indexer.index_qk_proj.weight"]!.asType(.bfloat16)
            self.idxQNorm = steering["\(pref).self_attn.indexer.q_layernorm.weight"]!.asType(.bfloat16)
            self.idxKNorm = steering["\(pref).self_attn.indexer.k_layernorm.weight"]!.asType(.bfloat16)

            self.inProjQKV = nil; self.inProjZ = nil; self.outProj = nil
            self.inProjA = nil; self.inProjB = nil; self.convW = nil
            self.aExpNeg = nil; self.dtBias = nil; self.gdnNormW = nil
        }
    }

    public var allArrays: [MLXArray] {
        var out = attnHC.allArrays + mlpHC.allArrays + mlp.allArrays
        out += [pleNormKey, pleNormQuery, pleNormConv, pleConvW,
                inProjA, inProjB, convW, aExpNeg, dtBias, gdnNormW,
                qNorm, kNorm, idxQKW, idxQNorm, idxKNorm].compactMap { $0 }
        for lin in [pleKeyProj, pleValueProj, inProjQKV, inProjZ, outProj, qProj, kProj, vProj, oProj].compactMap({ $0 }) {
            out += lin.allArrays
        }
        return out
    }

    private static func depthwiseCausalConv1d(
        xBTC: MLXArray,
        wKC: MLXArray,
        state: MLXArray?,
        dilation: Int
    ) -> (out: MLXArray, newState: MLXArray) {
        let B = xBTC.dim(0)
        let T = xBTC.dim(1)
        let C = xBTC.dim(2)
        let K = wKC.dim(0)
        let stLen = (K - 1) * dilation
        let st = state ?? MLXArray.zeros([B, stLen, C], dtype: xBTC.dtype)
        let cat = concatenated([st, xBTC], axis: 1)
        let catLen = cat.dim(1)
        let newState = contiguous(cat[0..., (catLen - stLen) ..< catLen, 0...])
        let catF = cat.asType(.float32)
        var out = MLXArray.zeros([B, T, C], dtype: .float32)
        for ki in 0 ..< K {
            let off = ki * dilation
            out = out + catF[0..., off ..< (off + T), 0...] * wKC[ki].reshaped(1, 1, C)
        }
        return (silu(out).asType(xBTC.dtype), newState)
    }

    private func runPLE(
        hiddenStates: MLXArray,
        inputIds: [[Int]],
        cache: Qwen4Cache?,
        recordHist: Bool
    ) throws -> MLXArray {
        let B = hiddenStates.dim(0)
        let T = hiddenStates.dim(1)
        let ctxLen = cfg.ngramSize - 1
        let prevCtx = cache?.pleCtx[layerIdx]
            ?? Array(repeating: Array(repeating: cfg.eosTokenId, count: ctxLen), count: B)

        let (ngIds, newCtx) = computeQwen4NgramIds(
            inputIds: inputIds,
            prevCtx: prevCtx,
            layerMultipliers: pleMult,
            headVocabSizes: pleVSizes,
            headOffsets: pleOffsets,
            eosTokenId: cfg.eosTokenId,
            ngramSize: cfg.ngramSize,
            headsPerNgram: cfg.headsPerNgram
        )
        if let cache {
            cache.pleCtx[layerIdx] = newCtx
            if recordHist {
                var fullHist: [[Int]] = []
                for b in 0 ..< B { fullHist.append(prevCtx[b] + inputIds[b]) }
                cache.pleCtxHist[layerIdx] = fullHist
            }
        }

        var flatNgIds: [Int64] = []
        flatNgIds.reserveCapacity(B * T * (cfg.ngramSize - 1) * cfg.headsPerNgram)
        for b in 0 ..< B {
            for t in 0 ..< T {
                flatNgIds.append(contentsOf: ngIds[b][t])
            }
        }

        let embFloats = try pleReader!.lookupRowsFlat(flatNgIds)
        let emb = MLXArray(embFloats, [B, T, cfg.pleEmbedDim]).asType(hiddenStates.dtype)

        let kRaw = pleKeyProj!(emb)
        let val = pleValueProj!(emb)
        let keyN = Qwen4Kernels.qwen4RmsNorm(kRaw, weight: pleNormKey!, eps: cfg.rmsNormEps, groupSize: cfg.hiddenSize)
            .reshaped(B, T, cfg.hcCount, cfg.hiddenSize)
        let qN = Qwen4Kernels.qwen4RmsNorm(hiddenStates, weight: pleNormQuery!, eps: cfg.rmsNormEps, groupSize: cfg.hiddenSize)
            .reshaped(B, T, cfg.hcCount, cfg.hiddenSize)

        let invSqrtH = Float(1.0 / Double(cfg.hiddenSize).squareRoot())
        var gate = sum(keyN.asType(.float32) * qN.asType(.float32), axes: [-1], keepDims: true) * invSqrtH
        gate = sqrt(maximum(abs(gate), MLXArray(Float(1e-6)))) * sign(gate)
        let gv = (sigmoid(gate) * val.asType(.float32).expandedDimensions(axis: -2))
            .asType(hiddenStates.dtype)
            .reshaped(B, T, -1)
        let gvNorm = Qwen4Kernels.qwen4RmsNorm(gv, weight: pleNormConv!, eps: cfg.rmsNormEps, groupSize: cfg.hiddenSize)

        let st = cache?.pleConv[layerIdx]
        if recordHist, let cache, B == 1 {
            let stInit = st ?? MLXArray.zeros([B, pleStateLen, gvNorm.dim(2)], dtype: gvNorm.dtype)
            let catFull = concatenated([stInit, gvNorm], axis: 1)
            cache.pleConvHist[layerIdx] = (0 ..< T).map { t in
                contiguous(catFull[0..., (t + 1) ..< (t + 1 + pleStateLen), 0...])
            }
        }
        let (convOut, newSt) = Self.depthwiseCausalConv1d(
            xBTC: gvNorm, wKC: pleConvW!, state: st, dilation: pleDilation
        )
        if let cache {
            cache.pleConv[layerIdx] = newSt
        }
        return gv + convOut
    }

    private func runGDN(
        x: MLXArray,
        cache: Qwen4Cache?,
        recordHist: Bool
    ) -> MLXArray {
        let B = x.dim(0)
        let T = x.dim(1)
        let mixedQKV = inProjQKV!(x)
        let zRaw = inProjZ!(x)
        let bP = matmul(x, inProjB!.transposed(1, 0))
        let aP = matmul(x, inProjA!.transposed(1, 0))

        let HK = cfg.linearNumKeyHeads
        let HV = cfg.linearNumValueHeads
        let DK = cfg.linearKeyHeadDim
        let DV = cfg.linearValueHeadDim
        let gateSig = (cfg.outputGateType == "sigmoid")

        // Fast batched-T fused Metal path when not recording per-step speculative history
        if !recordHist,
           B == 1,
           Qwen4Kernels.useMetalKernels,
           let cache,
           cfg.linearConvKernelDim == 4,
           DK == DV,
           DK % 32 == 0,
           HV % HK == 0 {
            let cd = mixedQKV.dim(2)
            let cIn = cache.gdnConv[layerIdx] ?? MLXArray.zeros([1, 3, cd], dtype: mixedQKV.dtype)
            let sIn = cache.gdnRec[layerIdx] ?? MLXArray.zeros([1, HV, DV, DK], dtype: .float32)
            let (core, cOut, sOut) = Qwen4Kernels.gdnForwardMetal(
                mixedQKV: mixedQKV,
                zRaw: zRaw,
                aProj: aP,
                bProj: bP,
                convW: convW!,
                aExpNeg: aExpNeg!,
                dtBias: dtBias!,
                normW: gdnNormW!,
                convStateIn: cIn,
                recStateIn: sIn,
                hk: HK,
                hv: HV,
                dk: DK,
                dv: DV,
                eps: cfg.rmsNormEps,
                gateSigmoid: gateSig
            )
            cache.gdnConv[layerIdx] = cOut
            cache.gdnRec[layerIdx] = sOut
            return outProj!(core)
        }

        // Pure-MLX recurrence (handles speculative verification history & CPU/arbitrary-geometry fallback)
        let z = zRaw.reshaped(B, T, HV, DV)
        let cSt = cache?.gdnConv[layerIdx]
        if recordHist, let cache, B == 1 {
            let stLen = cfg.linearConvKernelDim - 1
            let stInit = cSt ?? MLXArray.zeros([B, stLen, mixedQKV.dim(2)], dtype: mixedQKV.dtype)
            let catC = concatenated([stInit, mixedQKV], axis: 1)
            cache.gdnConvHist[layerIdx] = (0 ..< T).map { t in
                contiguous(catC[0..., (t + 1) ..< (t + 1 + stLen), 0...])
            }
        }
        let (convY, newCSt) = Self.depthwiseCausalConv1d(xBTC: mixedQKV, wKC: convW!, state: cSt, dilation: 1)
        if let cache {
            cache.gdnConv[layerIdx] = newCSt
        }

        var q = convY[.ellipsis, 0 ..< keyDim].reshaped(B, T, HK, DK)
        var k = convY[.ellipsis, keyDim ..< (2 * keyDim)].reshaped(B, T, HK, DK)
        let v = convY[.ellipsis, (2 * keyDim) ..< (2 * keyDim + valDim)].reshaped(B, T, HV, DV)

        let rep = HV / HK
        if rep > 1 {
            q = repeated(q, count: rep, axis: 2)
            k = repeated(k, count: rep, axis: 2)
        }

        var qf = q.asType(.float32)
        var kf = k.asType(.float32)
        let vf = v.asType(.float32)
        let invSqrtDK = Float(1.0 / Double(DK).squareRoot())
        qf = qf * rsqrt(sum(qf * qf, axes: [-1], keepDims: true) + 1e-6) * invSqrtDK
        kf = kf * rsqrt(sum(kf * kf, axes: [-1], keepDims: true) + 1e-6)

        let beta = sigmoid(bP.asType(.float32))
        let sp = aP.asType(.float32) + dtBias!
        let softp = which(sp .> 20.0, sp, log(1.0 + exp(sp)))
        let g = aExpNeg! * softp

        var S = cache?.gdnRec[layerIdx] ?? MLXArray.zeros([B, HV, DV, DK], dtype: .float32)
        var outs: [MLXArray] = []
        outs.reserveCapacity(T)
        var sHist: [MLXArray] = []

        for t in 0 ..< T {
            let qt = qf[0..., t, 0..., 0...]
            let kt = kf[0..., t, 0..., 0...]
            let vt = vf[0..., t, 0..., 0...]
            let bt = beta[0..., t, 0...]
            let gt = exp(g[0..., t, 0...])

            S = S * gt.expandedDimensions(axes: [2, 3])
            let vPred = matmul(S, kt.expandedDimensions(axis: -1)).squeezed(axis: -1)
            let delta = (vt - vPred) * bt.expandedDimensions(axis: -1)
            S = S + delta.expandedDimensions(axis: -1) * kt.expandedDimensions(axis: -2)
            if recordHist && B == 1 {
                sHist.append(S)
            }
            let ot = matmul(S, qt.expandedDimensions(axis: -1)).squeezed(axis: -1)
            outs.append(ot)
        }

        if let cache {
            cache.gdnRec[layerIdx] = S
            if recordHist && B == 1 {
                cache.gdnRecHist[layerIdx] = sHist
            }
        }

        let stackedCore = (T == 1 ? outs[0].expandedDimensions(axis: 1) : stacked(outs, axis: 1)).asType(x.dtype)
        let normedCore = Qwen4Kernels.qwen4RmsNormGated(
            stackedCore.reshaped(-1, DV),
            gate: z.reshaped(-1, DV),
            weight: gdnNormW!,
            eps: cfg.rmsNormEps,
            gateSigmoid: gateSig
        ).reshaped(B, T, -1)
        return outProj!(normedCore)
    }

    private func runFullAttention(
        x: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        cosTable: MLXArray,
        sinTable: MLXArray,
        cache: Qwen4Cache?,
        startPos: Int,
        recordHist: Bool
    ) -> MLXArray {
        let B = x.dim(0)
        let T = x.dim(1)
        let qRaw = qProj!(x).reshaped(B, T, cfg.numAttentionHeads, cfg.headDim * 2)
        let kRaw = kProj!(x)
        let vRaw = vProj!(x)

        let qUnnorm = qRaw[.ellipsis, 0 ..< cfg.headDim]
        let gate = qRaw[.ellipsis, cfg.headDim ..< (cfg.headDim * 2)].reshaped(B, T, -1)

        var q = Qwen4Kernels.qwen4RmsNorm(qUnnorm, weight: qNorm!, eps: cfg.rmsNormEps).transposed(0, 2, 1, 3)
        var kNew = Qwen4Kernels.qwen4RmsNorm(
            kRaw.reshaped(B, T, cfg.numKeyValueHeads, cfg.headDim),
            weight: kNorm!,
            eps: cfg.rmsNormEps
        ).transposed(0, 2, 1, 3)
        let vNew = vRaw.reshaped(B, T, cfg.numKeyValueHeads, cfg.headDim).transposed(0, 2, 1, 3)

        q = Qwen4Kernels.applyPartialRope(q, cos: cos, sin: sin, headAxis: 1)
        kNew = Qwen4Kernels.applyPartialRope(kNew, cos: cos, sin: sin, headAxis: 1)

        let gs = cfg.indexerCompressRatio
        let endPos = startPos + T
        let iqk = qwen4SteeringLinear(x, weight: idxQKW!)
        let iqDim = cfg.indexerNHeads * cfg.indexerHeadDim
        var iq = Qwen4Kernels.qwen4RmsNorm(
            iqk[.ellipsis, 0 ..< iqDim].reshaped(B, T, cfg.indexerNHeads, cfg.indexerHeadDim),
            weight: idxQNorm!,
            eps: cfg.rmsNormEps
        )
        iq = Qwen4Kernels.applyPartialRope(iq, cos: cos, sin: sin, headAxis: 2)
        let ik = iqk[.ellipsis, iqDim ..< (iqDim + cfg.indexerHeadDim)].reshaped(B, T, cfg.indexerHeadDim)

        let gLo = startPos / gs
        let gHi = endPos / gs
        let ikKeyDim = ik.dim(-1)
        var ikExt = ik
        let kParts: [MLXArray]
        let vParts: [MLXArray]

        if let cache {
            let appended = cache.appendKV(layerIdx: layerIdx, start: startPos, k: kNew, v: vNew)
            kParts = appended.kParts
            vParts = appended.vParts
            var ring = cache.qsaKRaw[layerIdx]
            if ring == nil {
                ring = MLXArray.zeros([B, cache.rawRingSize, ikKeyDim], dtype: ik.dtype)
                cache.qsaKCmp[layerIdx] = MLXArray.zeros([B, cache.capacity / gs, ikKeyDim], dtype: ik.dtype)
            }
            if startPos % gs != 0 {
                let prevIndices = MLXArray((gLo * gs ..< startPos).map { Int32($0 % cache.rawRingSize) })
                ikExt = concatenated([ring!.take(prevIndices, axis: 1), ik], axis: 1)
            }
            if recordHist {
                cache.qsaRawHist[layerIdx] = (oldRing: ring!, incoming: ik)
            }
            cache.qsaKRaw[layerIdx] = qwen4WriteRing(ring: ring!, raw: ik, start: startPos)
        } else {
            kParts = [kNew]
            vParts = [vNew]
        }

        var groups: MLXArray?
        if gHi > gLo {
            let nG = gHi - gLo
            let grouped = ikExt[0..., 0 ..< (nG * gs), 0...].reshaped(B, nG, gs, ikKeyDim)
            let starts = MLXArray(stride(from: gLo * gs, to: gHi * gs, by: gs).map(Int32.init))
            let groupCos = cosTable.take(starts, axis: 0).expandedDimensions(axis: 0)
            let groupSin = sinTable.take(starts, axis: 0).expandedDimensions(axis: 0)
            var pooled = mean(grouped.asType(.float32), axes: [2]).asType(ik.dtype)
            pooled = Qwen4Kernels.qwen4RmsNorm(pooled, weight: idxKNorm!, eps: cfg.rmsNormEps)
            let newGroups = Qwen4Kernels.applyPartialRope(
                pooled.expandedDimensions(axis: 2), cos: groupCos, sin: groupSin, headAxis: 2
            ).squeezed(axis: 2)
            if let cache {
                cache.qsaKCmp[layerIdx]![0..., gLo ..< gHi, 0...] = newGroups
            } else {
                groups = newGroups
            }
        }
        if let cache {
            groups = cache.qsaKCmp[layerIdx]
        }

        let attnRaw = runQSAAttention(
            q: q, iq: iq, groups: groups, kParts: kParts, vParts: vParts,
            start: startPos, gs: gs, budget: cfg.indexerBudget, bits: cache?.bits ?? 0
        )
        let attnGated = attnRaw.transposed(0, 2, 1, 3).reshaped(B, T, -1) * sigmoid(gate)
        return oProj!(attnGated)
    }

    public func forward(
        hiddenStates: MLXArray,
        inputIds: [[Int]],
        cos: MLXArray,
        sin: MLXArray,
        cosTable: MLXArray,
        sinTable: MLXArray,
        cache: Qwen4Cache?,
        startPos: Int,
        recordHist: Bool = false
    ) throws -> MLXArray {
        var h = hiddenStates
        if hasPLE {
            h = h + (try runPLE(hiddenStates: h, inputIds: inputIds, cache: cache, recordHist: recordHist))
        }

        let (attnIn, attnHyperIn, attnInj) = attnHC.mixForCombine(h)
        let attnOut: MLXArray
        if layerType == "linear_attention" {
            attnOut = runGDN(x: attnIn, cache: cache, recordHist: recordHist)
        } else {
            attnOut = runFullAttention(
                x: attnIn, cos: cos, sin: sin, cosTable: cosTable, sinTable: sinTable,
                cache: cache, startPos: startPos, recordHist: recordHist
            )
        }
        h = Qwen4GatedResidual.combine(hyperIn: attnHyperIn, delta: attnOut, inj: attnInj)

        let (mlpIn, mlpHyperIn, mlpInj) = mlpHC.mixForCombine(h)
        let mlpOut = try mlp(mlpIn)
        return Qwen4GatedResidual.combine(hyperIn: mlpHyperIn, delta: mlpOut, inj: mlpInj)
    }
}
