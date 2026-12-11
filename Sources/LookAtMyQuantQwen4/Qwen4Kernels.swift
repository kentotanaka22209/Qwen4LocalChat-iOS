import Foundation
import Metal
import MLX
import MLXNN
import os

/// Custom Apple Silicon Metal kernels, Sylvester/Paley Randomized Hadamard Transforms,
/// CPU reference codecs, and fused GatedDeltaNet kernels for LookAtMyQuant `qwen4-packed-1-split`.
public enum Qwen4Kernels {
    /// True when a hardware or paravirtualized Metal GPU is available.
    public static let hasMetalGPU: Bool = (MTLCreateSystemDefaultDevice() != nil)

    /// Test hook allowing unit tests to verify exact parity between Metal kernels and pure-MLX/CPU reference paths.
    nonisolated(unsafe) public static var forceReferenceFallback: Bool = false

    public static var useMetalKernels: Bool {
        hasMetalGPU && !forceReferenceFallback
    }

    public struct HadamardFactors: @unchecked Sendable {
        public let A: MLXArray
        public let At: MLXArray
        public let B: MLXArray
        public let Bt: MLXArray
        public let invS: MLXArray
        public let aDim: Int
        public let bDim: Int
    }

    private struct TrellisKey: Hashable {
        let kind: Int
        let k: Int
        let n: Int
        let tBlk: Int
    }

    private struct LMKey: Hashable {
        let k: Int
        let n: Int
        let tBlk: Int
    }

    private struct GDNKey: Hashable {
        let kind: Int
        let cd: Int
        let hk: Int
        let hv: Int
        let dk: Int
        let dv: Int
        let gateSigmoid: Bool
        let epsBits: UInt32
    }

    private static let factorCache = OSAllocatedUnfairLock(initialState: [Int: HadamardFactors]())
    private static let trellisCache = OSAllocatedUnfairLock(initialState: [TrellisKey: MLXFast.MLXFastKernel]())
    private static let lmCache = OSAllocatedUnfairLock(initialState: [LMKey: MLXFast.MLXFastKernel]())
    private static let nvfp4Cache = OSAllocatedUnfairLock(initialState: [Int: MLXFast.MLXFastKernel]())
    private static let gdnCache = OSAllocatedUnfairLock(initialState: [GDNKey: MLXFast.MLXFastKernel]())
    private static let metaCache = OSAllocatedUnfairLock(initialState: [[UInt32]: MLXArray]())

    private struct NVFP4Tables: @unchecked Sendable {
        let e2m1: MLXArray
        let e4m3: MLXArray
        let h16: MLXArray
    }

    private static let nvfp4TablesCache = OSAllocatedUnfairLock(initialState: NVFP4Tables?.none)

    public static func metaU32(_ vals: [UInt32]) -> MLXArray {
        if let hit = metaCache.withLock({ $0[vals] }) { return hit }
        let arr = MLXArray(vals)
        eval(arr)
        metaCache.withLock { $0[vals] = arr }
        return arr
    }

    public static func nvfp4Tables() -> (e2m1: MLXArray, e4m3: MLXArray, h16: MLXArray) {
        if let hit = nvfp4TablesCache.withLock({ $0 }) {
            return (hit.e2m1, hit.e4m3, hit.h16)
        }
        let e2m1 = MLXArray(Qwen4FormatInfo.e2m1Table)
        let e4m3 = MLXArray(Qwen4FormatInfo.e4m3Table)
        let h16Flat = sylvester(4).flat.map { Float($0 * 0.25) }
        let h16 = MLXArray(h16Flat, [16, 16])
        eval(e2m1, e4m3, h16)
        let bundle = NVFP4Tables(e2m1: e2m1, e4m3: e4m3, h16: h16)
        nvfp4TablesCache.withLock { $0 = bundle }
        return (e2m1, e4m3, h16)
    }

    // MARK: - Sylvester / Paley Randomized Hadamard Transform

    private static func isPrime(_ q: Int) -> Bool {
        guard q > 1 else { return false }
        let limit = Int(Double(q).squareRoot())
        if limit >= 2 {
            for d in 2 ... limit where q % d == 0 { return false }
        }
        return true
    }

    private static func sylvester(_ a: Int) -> (rows: Int, flat: [Double]) {
        var size = 1
        var h = [1.0]
        let target = 1 << a
        while size < target {
            let next = size * 2
            var out = [Double](repeating: 0, count: next * next)
            for r in 0 ..< size {
                for c in 0 ..< size {
                    let v = h[r * size + c]
                    out[r * next + c] = v
                    out[r * next + (c + size)] = v
                    out[(r + size) * next + c] = v
                    out[(r + size) * next + (c + size)] = -v
                }
            }
            h = out
            size = next
        }
        return (size, h)
    }

    private static func paley(_ q: Int) -> (rows: Int, flat: [Double]) {
        var squares = Set<Int>()
        for x in 1 ..< q { squares.insert((x * x) % q) }
        var chi = [Double](repeating: 0, count: q)
        for a in 1 ..< q { chi[a] = squares.contains(a) ? 1.0 : -1.0 }

        let n = q + 1
        var s = [Double](repeating: 0, count: n * n)
        for c in 1 ..< n { s[c] = 1.0 }
        for r in 1 ..< n { s[r * n] = -1.0 }
        for r in 0 ..< q {
            for c in 0 ..< q {
                let idx = ((c - r) % q + q) % q
                s[(r + 1) * n + (c + 1)] = chi[idx]
            }
        }
        for i in 0 ..< n { s[i * n + i] += 1.0 }
        return (n, s)
    }

    private static func transpose(_ m: (rows: Int, flat: [Double])) -> [Float] {
        let d = m.rows
        var out = [Float](repeating: 0, count: d * d)
        for r in 0 ..< d {
            for c in 0 ..< d {
                out[c * d + r] = Float(m.flat[r * d + c])
            }
        }
        return out
    }

    public static func hadamardFactors(n: Int) -> HadamardFactors {
        if let hit = factorCache.withLock({ $0[n] }) { return hit }
        let maxA = Int(log2(Double(n)))
        for a in stride(from: maxA, through: 0, by: -1) {
            if n % (1 << a) != 0 { continue }
            let p = n / (1 << a)
            if p == 1 || p == 2 || (isPrime(p - 1) && (p - 1) % 4 == 3) {
                let matA: (rows: Int, flat: [Double])
                let matB: (rows: Int, flat: [Double])
                if p == 1 && a > 1 {
                    matA = sylvester(a / 2)
                    matB = sylvester(a - a / 2)
                } else {
                    matA = sylvester(a)
                    if p == 2 {
                        matB = (2, [1.0, 1.0, 1.0, -1.0])
                    } else if p == 1 {
                        matB = (1, [1.0])
                    } else {
                        matB = paley(p - 1)
                    }
                }
                let A = MLXArray(matA.flat.map(Float.init), [matA.rows, matA.rows])
                let At = MLXArray(transpose(matA), [matA.rows, matA.rows])
                let B = MLXArray(matB.flat.map(Float.init), [matB.rows, matB.rows])
                let Bt = MLXArray(transpose(matB), [matB.rows, matB.rows])
                let invS = MLXArray(Float(1.0 / Double(n).squareRoot()))
                eval(A, At, B, Bt, invS)
                let res = HadamardFactors(A: A, At: At, B: B, Bt: Bt, invS: invS, aDim: matA.rows, bDim: matB.rows)
                factorCache.withLock { $0[n] = res }
                return res
            }
        }
        fatalError("No Hadamard construction for n=\(n)")
    }

    /// Input Randomized Hadamard Transform `y = H (signs * x) / sqrt(n)`.
    public static func rhtApplyIn(_ x: MLXArray, signsF32: MLXArray) -> MLXArray {
        let n = x.dim(-1)
        let f = hadamardFactors(n: n)
        let xf = x.asType(.float32) * signsF32
        let y = matmul(matmul(f.A, xf.reshaped(-1, f.aDim, f.bDim)), f.Bt)
        return (y * f.invS).reshaped(x.shape)
    }

    /// Output Randomized Hadamard Transform `z = signsOut * (H^T y) / sqrt(m)`.
    public static func rhtApplyOut(_ y: MLXArray, signsOutF32: MLXArray) -> MLXArray {
        let m = y.dim(-1)
        let f = hadamardFactors(n: m)
        let yf = y.asType(.float32).reshaped(-1, f.aDim, f.bDim)
        let z = matmul(matmul(f.At, yf), f.B).reshaped(y.shape)
        return z * (signsOutF32 * f.invS)
    }

    /// Block-16 Sylvester Hadamard input rotation for `nvfp4r` matrices.
    public static func block16RhtIn(_ x: MLXArray, signs16F32: MLXArray) -> MLXArray {
        let (_, _, h16) = nvfp4Tables()
        let origShape = x.shape
        let n = origShape[origShape.count - 1]
        let xb: MLXArray
        if signs16F32.ndim == 2 {
            xb = x.asType(.float32).reshaped(origShape[0], n / 16, 16) * signs16F32.asType(.float32).expandedDimensions(axis: 1)
        } else {
            xb = x.asType(.float32).reshaped(-1, n / 16, 16) * signs16F32.asType(.float32).reshaped(1, 1, 16)
        }
        return matmul(xb, h16).reshaped(origShape)
    }

    /// Fast in-place CPU Walsh-Hadamard transform along last axis `dim` (power of two), scaled by `1 / sqrt(dim)`.
    public static func fwhtPow2InPlace(_ buf: UnsafeMutablePointer<Float>, rows: Int, dim: Int) {
        precondition(dim > 0 && (dim & (dim - 1)) == 0)
        let scale = Float(1.0 / Double(dim).squareRoot())
        for r in 0 ..< rows {
            let row = buf + r * dim
            var h = 1
            while h < dim {
                let step = h << 1
                var i = 0
                while i < dim {
                    for j in i ..< (i + h) {
                        let u = row[j]
                        let v = row[j + h]
                        row[j] = u + v
                        row[j + h] = u - v
                    }
                    i += step
                }
                h = step
            }
            for j in 0 ..< dim {
                row[j] *= scale
            }
        }
    }

    // MARK: - CPU / Pure-MLX Reference Dequantization (Used for PLE, Embeddings, Small-N Tests & Non-Metal Fallback)

    /// Decodes `rows x n` packed trellis words (`uint32` layout) into `out` (`rows * n` floats).
    public static func decodeTrellisRowsCPU(
        rawBytes: UnsafeRawPointer,
        scalesF16: UnsafePointer<UInt16>,
        lut: [Float],
        rows: Int,
        n: Int,
        fmt: String,
        out: UnsafeMutablePointer<Float>
    ) {
        let steps = Qwen4FormatInfo.periodicRtrKSeq[fmt]!
        let pLen = steps.count
        let pBits = steps.reduce(0, +)
        let periods = n / pLen
        let wpr = (periods * pBits) / 32

        var periodOffsets = [Int](repeating: 0, count: pLen)
        for i in 0 ..< pLen {
            var s = 0
            for j in (i + 1) ..< pLen { s += steps[j] }
            periodOffsets[i] = s
        }

        for r in 0 ..< rows {
            let rBase = rawBytes + r * wpr * 4
            let sc = Float(Float16(bitPattern: UInt16(littleEndian: scalesF16[r])))
            let dst = out + r * n
            for col in 0 ..< n {
                let pIdx = col / pLen
                let sIdx = col % pLen
                let bp = (periods - 1 - pIdx) * pBits + periodOffsets[sIdx]
                let wi = bp >> 5
                let off = bp & 31
                let w0 = UInt64(UInt32(littleEndian: rBase.loadUnaligned(fromByteOffset: wi * 4, as: UInt32.self)))
                let w1: UInt64 = (wi + 1 < wpr)
                    ? UInt64(UInt32(littleEndian: rBase.loadUnaligned(fromByteOffset: (wi + 1) * 4, as: UInt32.self)))
                    : 0
                let pair = w0 | (w1 << 32)
                let state = Int((pair >> UInt64(off)) & 4095)
                dst[col] = lut[state] * sc
            }
        }
    }

    /// Decodes `rows x n` packed Lloyd-Max (`lm4`, `lm5`, `lm6`, `lm8`) codes into `out` (`rows * n` floats).
    public static func decodeLMRowsCPU(
        rawBytes: UnsafeRawPointer,
        scalesF16: UnsafePointer<UInt16>,
        levels: [Float],
        rows: Int,
        n: Int,
        bits: Int,
        out: UnsafeMutablePointer<Float>
    ) {
        let rowBytes = (n * bits) / 8
        for r in 0 ..< rows {
            let src = rawBytes + r * rowBytes
            let sc = Float(Float16(bitPattern: UInt16(littleEndian: scalesF16[r])))
            let dst = out + r * n
            switch bits {
            case 8:
                for col in 0 ..< n {
                    let idx = Int(src.loadUnaligned(fromByteOffset: col, as: UInt8.self))
                    dst[col] = levels[idx] * sc
                }
            case 6:
                for g4 in stride(from: 0, to: n, by: 4) {
                    let bo = (g4 / 4) * 3
                    let b0 = UInt32(src.loadUnaligned(fromByteOffset: bo, as: UInt8.self))
                    let b1 = UInt32(src.loadUnaligned(fromByteOffset: bo + 1, as: UInt8.self))
                    let b2 = UInt32(src.loadUnaligned(fromByteOffset: bo + 2, as: UInt8.self))
                    let v = b0 | (b1 << 8) | (b2 << 16)
                    dst[g4] = levels[Int(v & 63)] * sc
                    dst[g4 + 1] = levels[Int((v >> 6) & 63)] * sc
                    dst[g4 + 2] = levels[Int((v >> 12) & 63)] * sc
                    dst[g4 + 3] = levels[Int((v >> 18) & 63)] * sc
                }
            case 4:
                for g2 in stride(from: 0, to: n, by: 2) {
                    let b = Int(src.loadUnaligned(fromByteOffset: g2 >> 1, as: UInt8.self))
                    dst[g2] = levels[b & 15] * sc
                    dst[g2 + 1] = levels[(b >> 4) & 15] * sc
                }
            case 5:
                let wpr = rowBytes / 4
                for col in 0 ..< n {
                    let bp = col * 5
                    let wi = bp >> 5
                    let off = bp & 31
                    let w0 = UInt64(UInt32(littleEndian: src.loadUnaligned(fromByteOffset: wi * 4, as: UInt32.self)))
                    let w1: UInt64 = (wi + 1 < wpr)
                        ? UInt64(UInt32(littleEndian: src.loadUnaligned(fromByteOffset: (wi + 1) * 4, as: UInt32.self)))
                        : 0
                    let code = Int(((w0 | (w1 << 32)) >> UInt64(off)) & 31)
                    dst[col] = levels[code] * sc
                }
            default:
                fatalError("Unsupported LM bits: \(bits)")
            }
        }
    }

    // MARK: - Half-Warp Row-Trellis Metal Kernels (`rtr1..rtr4`)

    private static func makeHalfwarpTrellisKernel(
        k: Int, n: Int, sg: Int = 16, rps: Int = 4
    ) -> MLXFast.MLXFastKernel {
        let key = TrellisKey(kind: 0, k: k, n: n, tBlk: 1)
        if let hit = trellisCache.withLock({ $0[key] }) { return hit }

        let ch = (n % 256 == 0) ? 16 : 8
        precondition(n % (16 * ch) == 0)
        let iters = n / (16 * ch)
        let wpr = (n * k) / 32
        let mod32 = (ch * k) % 32
        let needOff = mod32 != 0
        let span = (ch - 1) * k + 12 + (mod32 == 16 ? 16 : (needOff ? 31 : 0))
        let nw = (span + 31) / 32

        let header = "#define RPS \(rps)u\n#define SG \(sg)u\n"
        var L: [String] = []
        L.append("const device uint* codes_u32 = (const device uint*)(codes);")
        L.append("const uint tg = threadgroup_position_in_grid.x;")
        L.append("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
        L.append("const uint hw = lane >> 4, hl = lane & 15u;")
        L.append("const uint tid = simd * 32u + lane;")
        L.append("const uint iters = \(iters)u;")
        L.append("const uint wpr = \(wpr)u;")
        L.append("const uint m_rows = meta[0];")
        L.append("const uint n_slots = meta[1];")
        L.append("const uint x_div = meta[2];")
        L.append("const uint ntg = meta[3];")
        L.append("threadgroup half tg_lut[4096];")
        L.append("for (uint idx = tid; idx < 4096u; idx += \(sg * 32)u) tg_lut[idx] = (half)lut[idx];")
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
        L.append("const uint blocks_per_slot = (m_rows + RPS - 1u) / RPS;")
        L.append("const uint total_blocks = n_slots * blocks_per_slot;")
        L.append("const uint blocks_per_tg = SG * 2u;")
        L.append("const ulong expert_code_stride = (ulong)m_rows * wpr;")
        L.append("for (uint rb = tg; rb * blocks_per_tg < total_blocks; rb += ntg) {")
        L.append("    const uint gb = rb * blocks_per_tg + simd * 2u + hw;")
        L.append("    if (gb >= total_blocks) continue;")
        L.append("    const uint slot = gb / blocks_per_slot;")
        L.append("    const uint r0 = (gb - slot * blocks_per_slot) * RPS;")
        L.append("    const uint eid = expert_ids[slot];")
        L.append("    if (eid == 0xFFFFFFFFu) {")
        L.append("        if (hl == 0u) {")
        L.append("            for (uint r = 0; r < RPS; r++) {")
        L.append("                if (r0 + r < m_rows) y[(ulong)slot * m_rows + r0 + r] = 0.0f;")
        L.append("            }")
        L.append("        }")
        L.append("        continue;")
        L.append("    }")
        L.append("    const uint x_row = (x_div == 1u) ? slot : (slot / x_div);")
        L.append("    const device float* xs = x + (ulong)x_row * \(n)u;")
        L.append("    const device uint* ecodes = codes_u32 + (ulong)eid * expert_code_stride;")
        L.append("    const device half* escales = (const device half*)(scales) + (ulong)eid * m_rows;")
        L.append("    float acc[RPS];")
        L.append("    for (uint r = 0; r < RPS; r++) acc[r] = 0.0f;")
        L.append("    for (uint it = 0; it < iters; it++) {")
        L.append("        const uint c = hl + 16u * it;")
        L.append("        float xr[\(ch)];")
        for i in 0 ..< ch { L.append("        xr[\(i)] = xs[c * \(ch)u + \(i)u];") }
        L.append("        const uint B = (\(n)u - \(ch)u * (c + 1u)) * \(k)u, w0 = B >> 5;")
        if needOff { L.append("        const uint o = B & 31u;") }
        L.append("        #pragma unroll")
        L.append("        for (uint r = 0; r < RPS; r++) {")
        L.append("            const uint row = min(r0 + r, m_rows - 1u);")
        L.append("            const device uint* p = ecodes + (ulong)row * wpr + w0;")
        L.append("            uint w[\(nw + 1)];")
        for i in 0 ..< nw { L.append("            w[\(i)] = (w0 + \(i)u < wpr) ? p[\(i)] : 0u;") }
        L.append("            w[\(nw)] = 0u;")
        var constOff = !needOff
        if mod32 == 16 {
            L.append("            if (o != 0u) {")
            for i in 0 ..< nw { L.append("                w[\(i)] = (w[\(i)] >> 16u) | (w[\(i + 1)] << 16u);") }
            L.append("            }")
            constOff = true
        }
        L.append("            float a_val = 0.0f;")
        for i in 0 ..< ch {
            let bit = (ch - 1 - i) * k
            if !constOff {
                L.append("            { const uint bit = o + \(bit)u, wi = bit >> 5, off = bit & 31u;")
                L.append("              const uint s = ((w[wi] >> off) | (off == 0u ? 0u : (w[wi + 1] << (32u - off)))) & 4095u;")
                L.append("              a_val += (float)tg_lut[s] * xr[\(i)]; }")
            } else {
                let wi = bit >> 5, off = bit & 31
                if off + 12 <= 32 {
                    L.append("            { const uint s = extract_bits(w[\(wi)], \(off)u, 12u);")
                } else {
                    let lo = 32 - off
                    L.append("            { const uint s = insert_bits(extract_bits(w[\(wi)], \(off)u, \(lo)u), w[\(wi + 1)], \(lo)u, \(12 - lo)u);")
                }
                L.append("              a_val += (float)tg_lut[s] * xr[\(i)]; }")
            }
        }
        L.append("            acc[r] += a_val;")
        L.append("        }")
        L.append("    }")
        L.append("    #pragma unroll")
        L.append("    for (uint r = 0; r < RPS; r++) {")
        L.append("        float s = acc[r];")
        L.append("        s += simd_shuffle_xor(s, 8u);")
        L.append("        s += simd_shuffle_xor(s, 4u);")
        L.append("        s += simd_shuffle_xor(s, 2u);")
        L.append("        s += simd_shuffle_xor(s, 1u);")
        L.append("        if (hl == 0u && r0 + r < m_rows) y[(ulong)slot * m_rows + r0 + r] = s * (float)escales[r0 + r];")
        L.append("    }")
        L.append("}")

        let kern = MLXFast.metalKernel(
            name: "q4_hw_tr_k\(k)_n\(n)",
            inputNames: ["x", "codes", "scales", "lut", "expert_ids", "meta"],
            outputNames: ["y"],
            source: L.joined(separator: "\n"),
            header: header
        )
        trellisCache.withLock { $0[key] = kern }
        return kern
    }

    private static func makeHalfwarpTrellisDenseBtKernel(
        k: Int, n: Int, tBlk: Int, sg: Int = 16
    ) -> MLXFast.MLXFastKernel {
        let key = TrellisKey(kind: 1, k: k, n: n, tBlk: tBlk)
        if let hit = trellisCache.withLock({ $0[key] }) { return hit }

        let ch = (n % 256 == 0) ? 16 : 8
        precondition(n % (16 * ch) == 0)
        let iters = n / (16 * ch)
        let wpr = (n * k) / 32
        let mod32 = (ch * k) % 32
        let needOff = mod32 != 0
        let span = (ch - 1) * k + 12 + (mod32 == 16 ? 16 : (needOff ? 31 : 0))
        let nw = (span + 31) / 32

        let header = "#define SG \(sg)u\n#define TBLK \(tBlk)u\n"
        var L: [String] = []
        L.append("const device uint* codes_u32 = (const device uint*)(codes);")
        L.append("const device half* scales_f16 = (const device half*)(scales);")
        L.append("const uint tg = threadgroup_position_in_grid.x;")
        L.append("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
        L.append("const uint hw = lane >> 4, hl = lane & 15u;")
        L.append("const uint tid = simd * 32u + lane;")
        L.append("const uint iters = \(iters)u;")
        L.append("const uint wpr = \(wpr)u;")
        L.append("const uint m_rows = meta[0];")
        L.append("const uint ntg = meta[1];")
        L.append("threadgroup half tg_lut[4096];")
        L.append("for (uint idx = tid; idx < 4096u; idx += \(sg * 32)u) tg_lut[idx] = (half)lut[idx];")
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
        L.append("const uint rows_per_tg = SG * 2u;")
        L.append("for (uint rb = tg; rb * rows_per_tg < m_rows; rb += ntg) {")
        L.append("    const uint row = rb * rows_per_tg + simd * 2u + hw;")
        L.append("    if (row >= m_rows) continue;")
        L.append("    float acc[TBLK];")
        L.append("    #pragma unroll")
        L.append("    for (uint t = 0; t < TBLK; t++) acc[t] = 0.0f;")
        L.append("    const device uint* row_codes = codes_u32 + (ulong)row * wpr;")
        L.append("    for (uint it = 0; it < iters; it++) {")
        L.append("        const uint c = hl + 16u * it;")
        L.append("        const uint col0 = c * \(ch)u;")
        L.append("        const uint B = (\(n)u - \(ch)u * (c + 1u)) * \(k)u, w0 = B >> 5;")
        if needOff { L.append("        const uint o = B & 31u;") }
        L.append("        const device uint* p = row_codes + w0;")
        L.append("        uint w[\(nw + 1)];")
        for i in 0 ..< nw { L.append("        w[\(i)] = (w0 + \(i)u < wpr) ? p[\(i)] : 0u;") }
        L.append("        w[\(nw)] = 0u;")
        var constOff = !needOff
        if mod32 == 16 {
            L.append("        if (o != 0u) {")
            for i in 0 ..< nw { L.append("            w[\(i)] = (w[\(i)] >> 16u) | (w[\(i + 1)] << 16u);") }
            L.append("        }")
            constOff = true
        }
        for i in 0 ..< ch {
            let bit = (ch - 1 - i) * k
            if !constOff {
                L.append("        { const uint bit = o + \(bit)u, wi = bit >> 5, off = bit & 31u;")
                L.append("          const uint s = ((w[wi] >> off) | (off == 0u ? 0u : (w[wi + 1] << (32u - off)))) & 4095u;")
            } else {
                let wi = bit >> 5, off = bit & 31
                if off + 12 <= 32 {
                    L.append("        { const uint s = extract_bits(w[\(wi)], \(off)u, 12u);")
                } else {
                    let lo = 32 - off
                    L.append("        { const uint s = insert_bits(extract_bits(w[\(wi)], \(off)u, \(lo)u), w[\(wi + 1)], \(lo)u, \(12 - lo)u);")
                }
            }
            L.append("          const float v0 = (float)tg_lut[s];")
            L.append("          #pragma unroll")
            L.append("          for (uint t = 0; t < TBLK; t++) acc[t] += v0 * x[(ulong)t * \(n)u + col0 + \(i)u]; }")
        }
        L.append("    }")
        L.append("    const float sc = (float)scales_f16[row];")
        L.append("    #pragma unroll")
        L.append("    for (uint t = 0; t < TBLK; t++) {")
        L.append("        float s = acc[t];")
        L.append("        s += simd_shuffle_xor(s, 8u);")
        L.append("        s += simd_shuffle_xor(s, 4u);")
        L.append("        s += simd_shuffle_xor(s, 2u);")
        L.append("        s += simd_shuffle_xor(s, 1u);")
        L.append("        if (hl == 0u) y[(ulong)t * m_rows + row] = s * sc;")
        L.append("    }")
        L.append("}")

        let kern = MLXFast.metalKernel(
            name: "q4_hw_tr_bt\(tBlk)_k\(k)_n\(n)",
            inputNames: ["x", "codes", "scales", "lut", "meta"],
            outputNames: ["y"],
            source: L.joined(separator: "\n"),
            header: header
        )
        trellisCache.withLock { $0[key] = kern }
        return kern
    }

    public static func trellisMatvec(
        xRot: MLXArray, codes: MLXArray, scalesF16: MLXArray, lutF16: MLXArray, expertIds: MLXArray,
        m: Int, n: Int, fmt: String, xDiv: Int = 1, tgCount: Int = 64
    ) -> MLXArray {
        if useMetalKernels, let k = Qwen4FormatInfo.uniformRtrBits(fmt), n % 128 == 0 {
            let nSlots = expertIds.dim(0)
            let blocksPerSlot = (m + 3) / 4
            let totalBlocks = nSlots * blocksPerSlot
            let ntg = max(1, min(tgCount, (totalBlocks + 31) / 32))
            let kern = makeHalfwarpTrellisKernel(k: k, n: n)
            let meta = metaU32([UInt32(m), UInt32(nSlots), UInt32(xDiv), UInt32(ntg)])
            let out = kern(
                [xRot.asType(.float32).reshaped(-1), codes.reshaped(-1), scalesF16.asType(.float16).reshaped(-1), lutF16.asType(.float16).reshaped(-1), expertIds, meta],
                grid: (ntg * 16 * 32, 1, 1),
                threadGroup: (16 * 32, 1, 1),
                outputShapes: [[nSlots * m]],
                outputDTypes: [.float32]
            )[0]
            return out.reshaped(nSlots, m)
        }
        return trellisReferenceGatherMatmul(
            xRot: xRot, codes: codes, scalesF16: scalesF16, lut: lutF16, expertIds: expertIds,
            m: m, n: n, fmt: fmt, xDiv: xDiv
        )
    }

    public static func trellisDenseMatmul(
        xRot: MLXArray, codes: MLXArray, scalesF16: MLXArray, lutF16: MLXArray,
        m: Int, n: Int, fmt: String, tgCount: Int = 64
    ) -> MLXArray {
        let x2 = xRot.asType(.float32).reshaped(-1, n)
        let T = x2.dim(0)
        let zeroEid = metaU32([0])
        if useMetalKernels, let k = Qwen4FormatInfo.uniformRtrBits(fmt), n % 128 == 0 {
            if T == 1 {
                return trellisMatvec(
                    xRot: x2, codes: codes, scalesF16: scalesF16, lutF16: lutF16, expertIds: zeroEid,
                    m: m, n: n, fmt: fmt, xDiv: 1, tgCount: tgCount
                )
            }
            var parts: [MLXArray] = []
            let cFlat = codes.reshaped(-1)
            let sFlat = scalesF16.asType(.float16).reshaped(-1)
            let lFlat = lutF16.asType(.float16).reshaped(-1)
            let ntg = max(1, min(tgCount, (m + 31) / 32))
            let meta = metaU32([UInt32(m), UInt32(ntg)])
            var t0 = 0
            while t0 < T {
                let tb = min(8, T - t0)
                if tb == 1 {
                    parts.append(trellisMatvec(
                        xRot: x2[t0 ..< (t0 + 1)], codes: codes, scalesF16: scalesF16, lutF16: lutF16, expertIds: zeroEid,
                        m: m, n: n, fmt: fmt, xDiv: 1, tgCount: tgCount
                    ))
                } else {
                    let kern = makeHalfwarpTrellisDenseBtKernel(k: k, n: n, tBlk: tb)
                    let out = kern(
                        [x2[t0 ..< (t0 + tb)].reshaped(-1), cFlat, sFlat, lFlat, meta],
                        grid: (ntg * 16 * 32, 1, 1),
                        threadGroup: (16 * 32, 1, 1),
                        outputShapes: [[tb * m]],
                        outputDTypes: [.float32]
                    )[0]
                    parts.append(out.reshaped(tb, m))
                }
                t0 += 8
            }
            return parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
        }
        return trellisReferenceDenseMatmul(xRot: x2, codes: codes, scalesF16: scalesF16, lut: lutF16, m: m, n: n, fmt: fmt)
    }

    // MARK: - Half-Warp Lloyd-Max (`lm4`, `lm5`, `lm6`, `lm8`) Metal Kernels

    private static func emitLMDecodeAccum(k: Int, ch: Int, multiToken: Bool) -> [String] {
        var L: [String] = []
        switch k {
        case 8:
            if !multiToken {
                for i in stride(from: 0, to: ch, by: 4) {
                    L.append("            a_val += tg_lut[p[\(i)]] * xr[\(i)] + tg_lut[p[\(i + 1)]] * xr[\(i + 1)] + tg_lut[p[\(i + 2)]] * xr[\(i + 2)] + tg_lut[p[\(i + 3)]] * xr[\(i + 3)];")
                }
            } else {
                for i in stride(from: 0, to: ch, by: 4) {
                    L.append("        { const float w0 = tg_lut[p[\(i)]], w1 = tg_lut[p[\(i + 1)]], w2 = tg_lut[p[\(i + 2)]], w3 = tg_lut[p[\(i + 3)]];")
                    L.append("          #pragma unroll")
                    L.append("          for (uint t = 0; t < TBLK; t++) { const device float* xt = x + (ulong)t * N_COLS + col0 + \(i)u; acc[t] += w0 * xt[0] + w1 * xt[1] + w2 * xt[2] + w3 * xt[3]; } }")
                }
            }
        case 6:
            if !multiToken {
                for g4 in stride(from: 0, to: ch, by: 4) {
                    let bo = (g4 / 4) * 3
                    L.append("            { const uint v = (uint)p[\(bo)] | ((uint)p[\(bo + 1)] << 8) | ((uint)p[\(bo + 2)] << 16);")
                    L.append("              a_val += tg_lut[v & 63u] * xr[\(g4)] + tg_lut[(v >> 6) & 63u] * xr[\(g4 + 1)] + tg_lut[(v >> 12) & 63u] * xr[\(g4 + 2)] + tg_lut[(v >> 18) & 63u] * xr[\(g4 + 3)]; }")
                }
            } else {
                for g4 in stride(from: 0, to: ch, by: 4) {
                    let bo = (g4 / 4) * 3
                    L.append("        { const uint v = (uint)p[\(bo)] | ((uint)p[\(bo + 1)] << 8) | ((uint)p[\(bo + 2)] << 16);")
                    L.append("          const float w0 = tg_lut[v & 63u], w1 = tg_lut[(v >> 6) & 63u], w2 = tg_lut[(v >> 12) & 63u], w3 = tg_lut[(v >> 18) & 63u];")
                    L.append("          #pragma unroll")
                    L.append("          for (uint t = 0; t < TBLK; t++) { const device float* xt = x + (ulong)t * N_COLS + col0 + \(g4)u; acc[t] += w0 * xt[0] + w1 * xt[1] + w2 * xt[2] + w3 * xt[3]; } }")
                }
            }
        case 4:
            if !multiToken {
                for g2 in stride(from: 0, to: ch, by: 2) {
                    let bo = g2 / 2
                    L.append("            { const uint b = (uint)p[\(bo)];")
                    L.append("              a_val += tg_lut[b & 15u] * xr[\(g2)] + tg_lut[(b >> 4) & 15u] * xr[\(g2 + 1)]; }")
                }
            } else {
                for g2 in stride(from: 0, to: ch, by: 2) {
                    let bo = g2 / 2
                    L.append("        { const uint b = (uint)p[\(bo)]; const float w0 = tg_lut[b & 15u], w1 = tg_lut[(b >> 4) & 15u];")
                    L.append("          #pragma unroll")
                    L.append("          for (uint t = 0; t < TBLK; t++) { const device float* xt = x + (ulong)t * N_COLS + col0 + \(g2)u; acc[t] += w0 * xt[0] + w1 * xt[1]; } }")
                }
            }
        case 5:
            if !multiToken {
                for i in 0 ..< ch {
                    L.append("            { const uint bit = (col0 + \(i)u) * 5u, wi = bit >> 5, off = bit & 31u;")
                    L.append("              uint cd = row_u32[wi] >> off;")
                    L.append("              if (off > 27u && (wi + 1u) < wpr) cd |= (row_u32[wi + 1u] << (32u - off));")
                    L.append("              a_val += tg_lut[cd & 31u] * xr[\(i)]; }")
                }
            } else {
                for i in 0 ..< ch {
                    L.append("        { const uint bit = (col0 + \(i)u) * 5u, wi = bit >> 5, off = bit & 31u;")
                    L.append("          uint cd = row_u32[wi] >> off;")
                    L.append("          if (off > 27u && (wi + 1u) < wpr) cd |= (row_u32[wi + 1u] << (32u - off));")
                    L.append("          const float w0 = tg_lut[cd & 31u];")
                    L.append("          #pragma unroll")
                    L.append("          for (uint t = 0; t < TBLK; t++) acc[t] += w0 * x[(ulong)t * N_COLS + col0 + \(i)u]; }")
                }
            }
        default:
            fatalError("Unsupported LM bits \(k)")
        }
        return L
    }

    private static func makeHalfwarpLMKernel(k: Int, n: Int, sg: Int = 16, rps: Int = 4) -> MLXFast.MLXFastKernel {
        let key = LMKey(k: k, n: n, tBlk: 1)
        if let hit = lmCache.withLock({ $0[key] }) { return hit }
        precondition([4, 5, 6, 8].contains(k) && n % 128 == 0)
        let ch = n % 256 == 0 ? 16 : 8
        let iters = n / (16 * ch)
        let bpr = (n * k) / 8
        let wpr = bpr / 4
        let nLevels = 1 << k

        let header = "#define RPS \(rps)u\n#define SG \(sg)u\n#define N_COLS \(n)u\n"
        var L: [String] = []
        L.append("const device uchar* codes_u8 = (const device uchar*)(codes);")
        L.append("const device uint* codes_u32 = (const device uint*)(codes);")
        L.append("const device half* scales_f16 = (const device half*)(scales);")
        L.append("const uint tg = threadgroup_position_in_grid.x;")
        L.append("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
        L.append("const uint hw = lane >> 4, hl = lane & 15u;")
        L.append("const uint tid = simd * 32u + lane;")
        L.append("const uint iters = \(iters)u;")
        L.append("const uint bpr = \(bpr)u;")
        L.append("const uint wpr = \(wpr)u;")
        L.append("const uint m_rows = meta[0];")
        L.append("const uint n_slots = meta[1];")
        L.append("const uint ntg = meta[2];")
        L.append("threadgroup float tg_lut[\(nLevels)];")
        L.append("for (uint idx = tid; idx < \(nLevels)u; idx += \(sg * 32)u) tg_lut[idx] = levels[idx];")
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
        L.append("const uint blocks_per_slot = (m_rows + RPS - 1u) / RPS;")
        L.append("const uint total_blocks = n_slots * blocks_per_slot;")
        L.append("const uint blocks_per_tg = SG * 2u;")
        L.append("for (uint rb = tg; rb * blocks_per_tg < total_blocks; rb += ntg) {")
        L.append("    const uint gb = rb * blocks_per_tg + simd * 2u + hw;")
        L.append("    if (gb >= total_blocks) continue;")
        L.append("    const uint slot = gb / blocks_per_slot;")
        L.append("    const uint r0 = (gb - slot * blocks_per_slot) * RPS;")
        L.append("    const device float* xs = x + (ulong)slot * N_COLS;")
        L.append("    float acc[RPS];")
        L.append("    for (uint r = 0; r < RPS; r++) acc[r] = 0.0f;")
        L.append("    for (uint it = 0; it < iters; it++) {")
        L.append("        const uint c = hl + 16u * it;")
        L.append("        const uint col0 = c * \(ch)u;")
        L.append("        float xr[\(ch)];")
        for i in 0 ..< ch { L.append("        xr[\(i)] = xs[col0 + \(i)u];") }
        if k != 5 {
            L.append("        const uint byte_off = (col0 * \(k)u) >> 3;")
        }
        L.append("        #pragma unroll")
        L.append("        for (uint r = 0; r < RPS; r++) {")
        L.append("            const uint row = min(r0 + r, m_rows - 1u);")
        if k == 5 {
            L.append("            const device uint* row_u32 = codes_u32 + (ulong)row * wpr;")
        } else {
            L.append("            const device uchar* p = codes_u8 + (ulong)row * bpr + byte_off;")
        }
        L.append("            float a_val = 0.0f;")
        L.append(contentsOf: emitLMDecodeAccum(k: k, ch: ch, multiToken: false))
        L.append("            acc[r] += a_val;")
        L.append("        }")
        L.append("    }")
        L.append("    #pragma unroll")
        L.append("    for (uint r = 0; r < RPS; r++) {")
        L.append("        float s = acc[r];")
        L.append("        s += simd_shuffle_xor(s, 8u);")
        L.append("        s += simd_shuffle_xor(s, 4u);")
        L.append("        s += simd_shuffle_xor(s, 2u);")
        L.append("        s += simd_shuffle_xor(s, 1u);")
        L.append("        if (hl == 0u && r0 + r < m_rows) y[(ulong)slot * m_rows + r0 + r] = s * (float)scales_f16[r0 + r];")
        L.append("    }")
        L.append("}")

        let kern = MLXFast.metalKernel(
            name: "q4_hw_lm_k\(k)_n\(n)",
            inputNames: ["x", "codes", "scales", "levels", "meta"],
            outputNames: ["y"],
            source: L.joined(separator: "\n"),
            header: header
        )
        lmCache.withLock { $0[key] = kern }
        return kern
    }

    private static func makeHalfwarpLMDenseBtKernel(k: Int, n: Int, tBlk: Int, sg: Int = 16) -> MLXFast.MLXFastKernel {
        let key = LMKey(k: k, n: n, tBlk: tBlk)
        if let hit = lmCache.withLock({ $0[key] }) { return hit }
        precondition([4, 5, 6, 8].contains(k) && n % 128 == 0)
        let ch = n % 256 == 0 ? 16 : 8
        let iters = n / (16 * ch)
        let bpr = (n * k) / 8
        let wpr = bpr / 4
        let nLevels = 1 << k

        let header = "#define SG \(sg)u\n#define TBLK \(tBlk)u\n#define N_COLS \(n)u\n"
        var L: [String] = []
        L.append("const device uchar* codes_u8 = (const device uchar*)(codes);")
        L.append("const device uint* codes_u32 = (const device uint*)(codes);")
        L.append("const device half* scales_f16 = (const device half*)(scales);")
        L.append("const uint tg = threadgroup_position_in_grid.x;")
        L.append("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
        L.append("const uint hw = lane >> 4, hl = lane & 15u;")
        L.append("const uint tid = simd * 32u + lane;")
        L.append("const uint iters = \(iters)u;")
        L.append("const uint bpr = \(bpr)u;")
        L.append("const uint wpr = \(wpr)u;")
        L.append("const uint m_rows = meta[0];")
        L.append("const uint ntg = meta[1];")
        L.append("threadgroup float tg_lut[\(nLevels)];")
        L.append("for (uint idx = tid; idx < \(nLevels)u; idx += \(sg * 32)u) tg_lut[idx] = levels[idx];")
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
        L.append("const uint rows_per_tg = SG * 2u;")
        L.append("for (uint rb = tg; rb * rows_per_tg < m_rows; rb += ntg) {")
        L.append("    const uint row = rb * rows_per_tg + simd * 2u + hw;")
        L.append("    if (row >= m_rows) continue;")
        L.append("    float acc[TBLK];")
        L.append("    #pragma unroll")
        L.append("    for (uint t = 0; t < TBLK; t++) acc[t] = 0.0f;")
        if k == 5 {
            L.append("    const device uint* row_u32 = codes_u32 + (ulong)row * wpr;")
        } else {
            L.append("    const device uchar* row_codes = codes_u8 + (ulong)row * bpr;")
        }
        L.append("    for (uint it = 0; it < iters; it++) {")
        L.append("        const uint c = hl + 16u * it;")
        L.append("        const uint col0 = c * \(ch)u;")
        if k != 5 {
            L.append("        const device uchar* p = row_codes + ((col0 * \(k)u) >> 3);")
        }
        L.append(contentsOf: emitLMDecodeAccum(k: k, ch: ch, multiToken: true))
        L.append("    }")
        L.append("    const float sc = (float)scales_f16[row];")
        L.append("    #pragma unroll")
        L.append("    for (uint t = 0; t < TBLK; t++) {")
        L.append("        float s = acc[t];")
        L.append("        s += simd_shuffle_xor(s, 8u);")
        L.append("        s += simd_shuffle_xor(s, 4u);")
        L.append("        s += simd_shuffle_xor(s, 2u);")
        L.append("        s += simd_shuffle_xor(s, 1u);")
        L.append("        if (hl == 0u) y[(ulong)t * m_rows + row] = s * sc;")
        L.append("    }")
        L.append("}")

        let kern = MLXFast.metalKernel(
            name: "q4_hw_lm_bt\(tBlk)_k\(k)_n\(n)",
            inputNames: ["x", "codes", "scales", "levels", "meta"],
            outputNames: ["y"],
            source: L.joined(separator: "\n"),
            header: header
        )
        lmCache.withLock { $0[key] = kern }
        return kern
    }

    public static func lmMatvec(
        xRot: MLXArray, codes: MLXArray, scalesF16: MLXArray, levelsF32: MLXArray,
        m: Int, n: Int, k: Int, tgCount: Int = 64
    ) -> MLXArray {
        let x2 = xRot.asType(.float32).reshaped(-1, n)
        if useMetalKernels && n % 128 == 0 {
            let nSlots = x2.dim(0)
            let blocksPerSlot = (m + 3) / 4
            let totalBlocks = nSlots * blocksPerSlot
            let ntg = max(1, min(tgCount, (totalBlocks + 31) / 32))
            let kern = makeHalfwarpLMKernel(k: k, n: n)
            let meta = metaU32([UInt32(m), UInt32(nSlots), UInt32(ntg)])
            let out = kern(
                [x2.reshaped(-1), codes.reshaped(-1), scalesF16.asType(.float16).reshaped(-1), levelsF32.asType(.float32).reshaped(-1), meta],
                grid: (ntg * 16 * 32, 1, 1),
                threadGroup: (16 * 32, 1, 1),
                outputShapes: [[nSlots * m]],
                outputDTypes: [.float32]
            )[0]
            return out.reshaped(nSlots, m)
        }
        return lmReferenceDenseMatmul(xRot: x2, codes: codes, scalesF16: scalesF16, levelsF32: levelsF32, m: m, n: n, k: k)
    }

    public static func lmDenseMatmul(
        xRot: MLXArray, codes: MLXArray, scalesF16: MLXArray, levelsF32: MLXArray,
        m: Int, n: Int, k: Int, tgCount: Int = 64
    ) -> MLXArray {
        let x2 = xRot.asType(.float32).reshaped(-1, n)
        let T = x2.dim(0)
        if useMetalKernels && n % 128 == 0 {
            if T == 1 {
                return lmMatvec(xRot: x2, codes: codes, scalesF16: scalesF16, levelsF32: levelsF32, m: m, n: n, k: k, tgCount: tgCount)
            }
            var parts: [MLXArray] = []
            let cFlat = codes.reshaped(-1)
            let sFlat = scalesF16.asType(.float16).reshaped(-1)
            let lFlat = levelsF32.asType(.float32).reshaped(-1)
            let ntg = max(1, min(tgCount, (m + 31) / 32))
            let meta = metaU32([UInt32(m), UInt32(ntg)])
            var t0 = 0
            while t0 < T {
                let tb = min(8, T - t0)
                if tb == 1 {
                    parts.append(lmMatvec(
                        xRot: x2[t0 ..< (t0 + 1)], codes: codes, scalesF16: scalesF16, levelsF32: levelsF32,
                        m: m, n: n, k: k, tgCount: tgCount
                    ))
                } else {
                    let kern = makeHalfwarpLMDenseBtKernel(k: k, n: n, tBlk: tb)
                    let out = kern(
                        [x2[t0 ..< (t0 + tb)].reshaped(-1), cFlat, sFlat, lFlat, meta],
                        grid: (ntg * 16 * 32, 1, 1),
                        threadGroup: (16 * 32, 1, 1),
                        outputShapes: [[tb * m]],
                        outputDTypes: [.float32]
                    )[0]
                    parts.append(out.reshaped(tb, m))
                }
                t0 += 8
            }
            return parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
        }
        return lmReferenceDenseMatmul(xRot: x2, codes: codes, scalesF16: scalesF16, levelsF32: levelsF32, m: m, n: n, k: k)
    }

    // MARK: - Half-Warp Native NVFP4R Kernel

    private static func makeHalfwarpNvfp4Kernel(n: Int, sg: Int = 16, rps: Int = 4) -> MLXFast.MLXFastKernel {
        if let hit = nvfp4Cache.withLock({ $0[n] }) { return hit }
        precondition(n % 128 == 0)
        let iters = n / 128
        let wpr = n / 8
        let spr = n / 16

        let header = "#define RPS \(rps)u\n#define SG \(sg)u\n"
        var L: [String] = []
        L.append("const device uint* codes_u32 = (const device uint*)(codes);")
        L.append("const device uchar* scales_u8 = (const device uchar*)(scales);")
        L.append("const uint tg = threadgroup_position_in_grid.x;")
        L.append("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
        L.append("const uint hw = lane >> 4, hl = lane & 15u;")
        L.append("const uint tid = simd * 32u + lane;")
        L.append("const uint m_rows = meta[0];")
        L.append("const uint n_slots = meta[1];")
        L.append("const uint x_div = meta[2];")
        L.append("const uint ntg = meta[3];")
        L.append("if (n_slots == 0u) return;")
        L.append("threadgroup float tg_e2m1[16];")
        L.append("threadgroup float tg_e4m3[256];")
        L.append("if (tid < 16u) tg_e2m1[tid] = e2m1_lut[tid];")
        L.append("for (uint idx = tid; idx < 256u; idx += \(sg * 32)u) tg_e4m3[idx] = e4m3_lut[idx];")
        L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
        L.append("const uint blocks_per_slot = (m_rows + RPS - 1u) / RPS;")
        L.append("const uint total_blocks = n_slots * blocks_per_slot;")
        L.append("const uint blocks_per_tg = SG * 2u;")
        L.append("const ulong expert_code_stride = (ulong)m_rows * \(wpr)u;")
        L.append("const ulong expert_scale_stride = (ulong)m_rows * \(spr)u;")
        L.append("for (uint rb = tg; rb * blocks_per_tg < total_blocks; rb += ntg) {")
        L.append("    const uint gb = rb * blocks_per_tg + simd * 2u + hw;")
        L.append("    if (gb >= total_blocks) continue;")
        L.append("    const uint slot = gb / blocks_per_slot;")
        L.append("    const uint r0 = (gb - slot * blocks_per_slot) * RPS;")
        L.append("    const uint eid = expert_ids[slot];")
        L.append("    const uint x_row = (x_div == 1u) ? slot : (slot / x_div);")
        L.append("    const device float* xs = x + (ulong)x_row * \(n)u;")
        L.append("    const device uint* ecodes = codes_u32 + (ulong)eid * expert_code_stride;")
        L.append("    const device uchar* escales = scales_u8 + (ulong)eid * expert_scale_stride;")
        L.append("    const float eouter = outer[eid];")
        L.append("    float acc[RPS];")
        L.append("    for (uint r = 0; r < RPS; r++) acc[r] = 0.0f;")
        L.append("    for (uint it = 0; it < \(iters)u; it++) {")
        L.append("        const uint c = hl + 16u * it;")
        L.append("        const uint sc_idx = c >> 1;")
        L.append("        float xr[8];")
        for j in 0 ..< 8 { L.append("        xr[\(j)] = xs[c * 8u + \(j)u];") }
        L.append("        #pragma unroll")
        L.append("        for (uint r = 0; r < RPS; r++) {")
        L.append("            const uint row = min(r0 + r, m_rows - 1u);")
        L.append("            const uint pk = ecodes[(ulong)row * \(wpr)u + c];")
        L.append("            const float bsc = tg_e4m3[escales[(ulong)row * \(spr)u + sc_idx]];")
        let terms = (0 ..< 8).map { "tg_e2m1[(pk >> \(4 * $0)u) & 15u] * xr[\($0)]" }.joined(separator: " + ")
        L.append("            acc[r] += (\(terms)) * bsc;")
        L.append("        }")
        L.append("    }")
        L.append("    #pragma unroll")
        L.append("    for (uint r = 0; r < RPS; r++) {")
        L.append("        float s = acc[r];")
        L.append("        s += simd_shuffle_xor(s, 8u);")
        L.append("        s += simd_shuffle_xor(s, 4u);")
        L.append("        s += simd_shuffle_xor(s, 2u);")
        L.append("        s += simd_shuffle_xor(s, 1u);")
        L.append("        if (hl == 0u && r0 + r < m_rows) y[(ulong)slot * m_rows + r0 + r] = s * eouter;")
        L.append("    }")
        L.append("}")

        let kern = MLXFast.metalKernel(
            name: "q4_hw_nvfp4_n\(n)",
            inputNames: ["x", "codes", "scales", "outer", "e2m1_lut", "e4m3_lut", "expert_ids", "meta"],
            outputNames: ["y"],
            source: L.joined(separator: "\n"),
            header: header
        )
        nvfp4Cache.withLock { $0[n] = kern }
        return kern
    }

    public static func nvfp4rDenseMatmul(
        x: MLXArray,
        codesU8: MLXArray,
        blockScalesU8: MLXArray,
        outerF32: MLXArray,
        sBlkF32: MLXArray,
        m: Int,
        n: Int,
        tgCount: Int = 64
    ) -> MLXArray {
        let (e2m1, e4m3, _) = nvfp4Tables()
        let xr = block16RhtIn(x.reshaped(-1, n), signs16F32: sBlkF32)
        let T = xr.dim(0)
        if useMetalKernels && n % 128 == 0 && T <= 8 {
            let zeroEids = MLXArray([UInt32](repeating: 0, count: T))
            let totalBlocks = T * ((m + 3) / 4)
            let ntg = max(1, min(tgCount, (totalBlocks + 31) / 32))
            let kern = makeHalfwarpNvfp4Kernel(n: n)
            let meta = metaU32([UInt32(m), UInt32(T), 1, UInt32(ntg)])
            let out = kern(
                [
                    xr.asType(.float32).reshaped(-1),
                    codesU8.reshaped(-1),
                    blockScalesU8.reshaped(-1),
                    outerF32.asType(.float32).reshaped(-1),
                    e2m1,
                    e4m3,
                    zeroEids,
                    meta,
                ],
                grid: (ntg * 16 * 32, 1, 1),
                threadGroup: (16 * 32, 1, 1),
                outputShapes: [[T * m]],
                outputDTypes: [.float32]
            )[0]
            return out.reshaped(T, m)
        }
        let c = codesU8.asType(.uint32)
        let lo = e2m1.take(c & MLXArray(UInt32(0xF)), axis: 0)
        let hi = e2m1.take(c >> MLXArray(UInt32(4)), axis: 0)
        let vals = stacked([lo, hi], axis: -1).reshaped(m, n / 16, 16)
        let bs = e4m3.take(blockScalesU8.asType(.uint32), axis: 0)
        let w = (vals * bs.expandedDimensions(axis: -1)).reshaped(m, n) * outerF32.asType(.float32).reshaped(1, 1)
        return matmul(xr, w.transposed(1, 0))
    }

    // MARK: - Reference Fallbacks (Pure MLX + CPU Dequant, Works Without Metal or for Small Synthetic Dimensions)

    private static func arrayRawBytes(_ arr: MLXArray) -> [UInt8] {
        eval(arr)
        switch arr.dtype {
        case .uint8:
            return arr.asArray(UInt8.self)
        case .int8:
            return arr.asArray(Int8.self).map { UInt8(bitPattern: $0) }
        case .int32:
            let words = arr.asArray(Int32.self)
            var bytes = [UInt8](repeating: 0, count: words.count * 4)
            words.withUnsafeBytes { raw in
                _ = bytes.withUnsafeMutableBytes { dst in raw.copyBytes(to: dst) }
            }
            return bytes
        case .uint32:
            let words = arr.asArray(UInt32.self)
            var bytes = [UInt8](repeating: 0, count: words.count * 4)
            words.withUnsafeBytes { raw in
                _ = bytes.withUnsafeMutableBytes { dst in raw.copyBytes(to: dst) }
            }
            return bytes
        default:
            let u8 = arr.asType(.uint8)
            eval(u8)
            return u8.asArray(UInt8.self)
        }
    }

    private static func scalesRawU16(_ scalesF16: MLXArray) -> [UInt16] {
        let f32 = scalesF16.asType(.float32)
        eval(f32)
        return f32.asArray(Float.self).map { Float16($0).bitPattern }
    }

    private static func trellisReferenceDenseMatmul(
        xRot: MLXArray, codes: MLXArray, scalesF16: MLXArray, lut: MLXArray,
        m: Int, n: Int, fmt: String
    ) -> MLXArray {
        let raw = arrayRawBytes(codes)
        let scU16 = scalesRawU16(scalesF16)
        let lutF32Arr = lut.asType(.float32)
        eval(lutF32Arr)
        let lutHost = lutF32Arr.asArray(Float.self)
        var wHost = [Float](repeating: 0, count: m * n)
        raw.withUnsafeBytes { rawBuf in
            scU16.withUnsafeBufferPointer { scPtr in
                wHost.withUnsafeMutableBufferPointer { outPtr in
                    decodeTrellisRowsCPU(
                        rawBytes: rawBuf.baseAddress!,
                        scalesF16: scPtr.baseAddress!,
                        lut: lutHost,
                        rows: m,
                        n: n,
                        fmt: fmt,
                        out: outPtr.baseAddress!
                    )
                }
            }
        }
        let W = MLXArray(wHost, [m, n])
        return matmul(xRot.asType(.float32).reshaped(-1, n), W.transposed(1, 0))
    }

    private static func trellisReferenceGatherMatmul(
        xRot: MLXArray, codes: MLXArray, scalesF16: MLXArray, lut: MLXArray, expertIds: MLXArray,
        m: Int, n: Int, fmt: String, xDiv: Int
    ) -> MLXArray {
        eval(expertIds)
        let eids = expertIds.asArray(UInt32.self)
        let x2 = xRot.asType(.float32).reshaped(-1, n)
        var rowsOut: [MLXArray] = []
        for (slot, eid) in eids.enumerated() {
            if eid == UInt32.max {
                rowsOut.append(MLXArray.zeros([1, m], dtype: .float32))
                continue
            }
            let xRowIdx = xDiv == 1 ? slot : (slot / xDiv)
            let cSlice = codes.ndim == 3 ? codes[Int(eid)] : codes
            let sSlice = scalesF16.ndim == 2 ? scalesF16[Int(eid)] : scalesF16
            let y = trellisReferenceDenseMatmul(
                xRot: x2[xRowIdx ..< (xRowIdx + 1)], codes: cSlice, scalesF16: sSlice, lut: lut,
                m: m, n: n, fmt: fmt
            )
            rowsOut.append(y)
        }
        return rowsOut.count == 1 ? rowsOut[0] : concatenated(rowsOut, axis: 0)
    }

    private static func lmReferenceDenseMatmul(
        xRot: MLXArray, codes: MLXArray, scalesF16: MLXArray, levelsF32: MLXArray,
        m: Int, n: Int, k: Int
    ) -> MLXArray {
        let raw = arrayRawBytes(codes)
        let scU16 = scalesRawU16(scalesF16)
        let lvArr = levelsF32.asType(.float32)
        eval(lvArr)
        let lvHost = lvArr.asArray(Float.self)
        var wHost = [Float](repeating: 0, count: m * n)
        raw.withUnsafeBytes { rawBuf in
            scU16.withUnsafeBufferPointer { scPtr in
                wHost.withUnsafeMutableBufferPointer { outPtr in
                    decodeLMRowsCPU(
                        rawBytes: rawBuf.baseAddress!,
                        scalesF16: scPtr.baseAddress!,
                        levels: lvHost,
                        rows: m,
                        n: n,
                        bits: k,
                        out: outPtr.baseAddress!
                    )
                }
            }
        }
        let W = MLXArray(wHost, [m, n])
        return matmul(xRot.asType(.float32).reshaped(-1, n), W.transposed(1, 0))
    }

    // MARK: - Fused Batched-T Metal GatedDeltaNet Recurrence (Zero-DRAM-Bounce Register State)

    private static let bf16RoundHeader = """
    inline float q4_round_bf16(float val) {
        uint bits = as_type<uint>(val);
        uint lsb = (bits >> 16u) & 1u;
        return as_type<float>((bits + 0x7FFFu + lsb) & 0xFFFF0000u);
    }
    """

    private static func makeGDNPreKernel(cd: Int, hk: Int, dk: Int) -> MLXFast.MLXFastKernel {
        let key = GDNKey(kind: 0, cd: cd, hk: hk, hv: 0, dk: dk, dv: 0, gateSigmoid: false, epsBits: 0)
        if let hit = gdnCache.withLock({ $0[key] }) { return hit }
        let nSimd = max(1, dk / 32)
        let src = """
        const uint c = thread_position_in_grid.x;
        const uint head = c / \(dk)u;
        const uint T = t_meta[0];
        float s0 = cs[c], s1 = cs[\(cd)u + c], s2 = cs[\(2 * cd)u + c];
        const float w0 = w[c], w1 = w[\(cd)u + c], w2 = w[\(2 * cd)u + c], w3 = w[\(3 * cd)u + c];
        threadgroup float red[\(nSimd)];
        for (uint t = 0; t < T; t++) {
            float s3 = qkv[(ulong)t * \(cd)u + c];
            float v = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
            v = q4_round_bf16(v / (1.0f + metal::precise::exp(-v)));
            s0 = s1; s1 = s2; s2 = s3;
            float ss = simd_sum(v * v);
            if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ss = 0.0f;
            for (uint i = 0; i < \(nSimd)u; i++) ss += red[i];
            if (head < \(2 * hk)u) {
                v *= metal::precise::rsqrt(ss + 1e-6f) * (head < \(hk)u ? metal::precise::rsqrt((float)\(dk)u) : 1.0f);
            }
            out[(ulong)t * \(cd)u + c] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        cs_out[c] = s0;
        cs_out[\(cd)u + c] = s1;
        cs_out[\(2 * cd)u + c] = s2;
        """
        let kern = MLXFast.metalKernel(
            name: "q4_gdn_pre_cd\(cd)_hk\(hk)_dk\(dk)",
            inputNames: ["qkv", "cs", "w", "t_meta"],
            outputNames: ["out", "cs_out"],
            source: src,
            header: bf16RoundHeader
        )
        gdnCache.withLock { $0[key] = kern }
        return kern
    }

    private static func makeGDNStepKernel(cd: Int, hk: Int, hv: Int, dk: Int, dv: Int) -> MLXFast.MLXFastKernel {
        let key = GDNKey(kind: 1, cd: cd, hk: hk, hv: hv, dk: dk, dv: dv, gateSigmoid: false, epsBits: 0)
        if let hit = gdnCache.withLock({ $0[key] }) { return hit }
        let nPerT = dk / 32
        let rep = hv / hk
        let src = """
        const uint hv_i = thread_position_in_grid.z;
        const uint hk_i = hv_i / \(rep)u;
        const uint dk_idx = thread_position_in_threadgroup.x;
        const uint dv_idx = thread_position_in_grid.y;
        const uint T = t_meta[0];
        const device float* i_state = state_in + (ulong)(hv_i * \(dv)u + dv_idx) * \(dk)u;
        device float* o_state = state_out + (ulong)(hv_i * \(dv)u + dv_idx) * \(dk)u;
        const float a_neg = A_exp_neg[hv_i];
        const float dt_b = dt_bias[hv_i];
        float st[\(nPerT)];
        for (int i = 0; i < \(nPerT); ++i) {
            st[i] = i_state[\(nPerT)u * dk_idx + (uint)i];
        }
        for (uint t = 0; t < T; ++t) {
            const device float* xt = x + (ulong)t * \(cd)u;
            const device float* q_ = xt + hk_i * \(dk)u;
            const device float* k_ = xt + \(hk * dk)u + hk_i * \(dk)u;
            const float sp = a_p[t * \(hv)u + hv_i] + dt_b;
            const float softp = sp > 20.0f ? sp : metal::precise::log(1.0f + metal::precise::exp(sp));
            const float g = metal::precise::exp(a_neg * softp);
            const float beta = 1.0f / (1.0f + metal::precise::exp(-b_p[t * \(hv)u + hv_i]));
            float kv_mem = 0.0f;
            for (int i = 0; i < \(nPerT); ++i) {
                const uint s_idx = \(nPerT)u * dk_idx + (uint)i;
                st[i] *= g;
                kv_mem += st[i] * k_[s_idx];
            }
            kv_mem = simd_sum(kv_mem);
            const float delta = (xt[\(2 * hk * dk)u + hv_i * \(dv)u + dv_idx] - kv_mem) * beta;
            float o = 0.0f;
            for (int i = 0; i < \(nPerT); ++i) {
                const uint s_idx = \(nPerT)u * dk_idx + (uint)i;
                st[i] += k_[s_idx] * delta;
                o += st[i] * q_[s_idx];
            }
            o = simd_sum(o);
            if (thread_index_in_simdgroup == 0) {
                y[(ulong)t * \(hv * dv)u + hv_i * \(dv)u + dv_idx] = o;
            }
        }
        for (int i = 0; i < \(nPerT); ++i) {
            o_state[\(nPerT)u * dk_idx + (uint)i] = st[i];
        }
        """
        let kern = MLXFast.metalKernel(
            name: "q4_gdn_step_hk\(hk)_hv\(hv)_dk\(dk)_dv\(dv)",
            inputNames: ["x", "a_p", "b_p", "A_exp_neg", "dt_bias", "state_in", "t_meta"],
            outputNames: ["y", "state_out"],
            source: src,
            header: ""
        )
        gdnCache.withLock { $0[key] = kern }
        return kern
    }

    private static func makeGDNPostKernel(hv: Int, dv: Int, eps: Float, gateSigmoid: Bool) -> MLXFast.MLXFastKernel {
        let key = GDNKey(kind: 2, cd: 0, hk: 0, hv: hv, dk: 0, dv: dv, gateSigmoid: gateSigmoid, epsBits: eps.bitPattern)
        if let hit = gdnCache.withLock({ $0[key] }) { return hit }
        let nSimd = max(1, dv / 32)
        let gateExpr = gateSigmoid
            ? "(1.0f / (1.0f + metal::precise::exp(-zz)))"
            : "(zz / (1.0f + metal::precise::exp(-zz)))"
        let src = """
        const uint i = thread_position_in_grid.x;
        const uint t = thread_position_in_grid.y;
        const ulong idx = (ulong)t * \(hv * dv)u + i;
        const float v = q4_round_bf16(y[idx]);
        threadgroup float red[\(nSimd)];
        float ss = simd_sum(v * v);
        if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss = 0.0f;
        for (uint j = 0; j < \(nSimd)u; j++) ss += red[j];
        const float zz = z[idx];
        const float g = \(gateExpr);
        const float norm = q4_round_bf16(v * metal::precise::rsqrt(ss / (float)\(dv)u + \(eps)f));
        out[idx] = q4_round_bf16(norm * w[i % \(dv)u]) * g;
        """
        let kern = MLXFast.metalKernel(
            name: "q4_gdn_post_hv\(hv)_dv\(dv)_s\(gateSigmoid ? 1 : 0)",
            inputNames: ["y", "z", "w"],
            outputNames: ["out"],
            source: src,
            header: bf16RoundHeader
        )
        gdnCache.withLock { $0[key] = kern }
        return kern
    }

    /// Runs batched-T GatedDeltaNet conv1d + register recurrence + gated RMSNorm in 3 Metal launches for any `T >= 1`.
    public static func gdnForwardMetal(
        mixedQKV: MLXArray,
        zRaw: MLXArray,
        aProj: MLXArray,
        bProj: MLXArray,
        convW: MLXArray,
        aExpNeg: MLXArray,
        dtBias: MLXArray,
        normW: MLXArray,
        convStateIn: MLXArray,
        recStateIn: MLXArray,
        hk: Int,
        hv: Int,
        dk: Int,
        dv: Int,
        eps: Float,
        gateSigmoid: Bool
    ) -> (core: MLXArray, convStateOut: MLXArray, recStateOut: MLXArray) {
        let T = mixedQKV.dim(1)
        let cd = mixedQKV.dim(2)
        let tMeta = metaU32([UInt32(T)])

        let preK = makeGDNPreKernel(cd: cd, hk: hk, dk: dk)
        let preOut = preK(
            [
                contiguous(mixedQKV.asType(.float32)).reshaped(-1),
                contiguous(convStateIn.asType(.float32)).reshaped(-1),
                contiguous(convW.asType(.float32)).reshaped(-1),
                tMeta,
            ],
            grid: (cd, 1, 1),
            threadGroup: (dk, 1, 1),
            outputShapes: [[T, cd], [1, 3, cd]],
            outputDTypes: [.float32, .float32]
        )
        let xGDN = preOut[0]
        let convOut = preOut[1].asType(mixedQKV.dtype)

        let stepK = makeGDNStepKernel(cd: cd, hk: hk, hv: hv, dk: dk, dv: dv)
        let stepOut = stepK(
            [
                xGDN.reshaped(-1),
                contiguous(aProj.asType(.float32)).reshaped(-1),
                contiguous(bProj.asType(.float32)).reshaped(-1),
                aExpNeg,
                dtBias,
                contiguous(recStateIn.asType(.float32)).reshaped(-1),
                tMeta,
            ],
            grid: (32, dv, hv),
            threadGroup: (32, 1, 1),
            outputShapes: [[T, hv * dv], [1, hv, dv, dk]],
            outputDTypes: [.float32, .float32]
        )
        let yGDN = stepOut[0]
        let recOut = stepOut[1]

        let postK = makeGDNPostKernel(hv: hv, dv: dv, eps: eps, gateSigmoid: gateSigmoid)
        let postOut = postK(
            [
                yGDN.reshaped(-1),
                contiguous(zRaw.asType(.float32)).reshaped(-1),
                contiguous(normW.asType(.float32)).reshaped(-1),
            ],
            grid: (hv * dv, T, 1),
            threadGroup: (dv, 1, 1),
            outputShapes: [[1, T, hv * dv]],
            outputDTypes: [.float32]
        )[0]
        return (postOut.asType(mixedQKV.dtype), convOut, recOut)
    }

    // MARK: - Core Qwen4 Normalization & Rotary Operators

    /// Qwen4 zero-centered RMSNorm: `out * (1.0 + weight)`, optionally grouped along the last axis.
    public static func qwen4RmsNorm(
        _ x: MLXArray,
        weight: MLXArray,
        eps: Float = 1e-6,
        groupSize: Int? = nil
    ) -> MLXArray {
        let dt = x.dtype
        let xf = x.asType(.float32)
        let normed: MLXArray
        if let gs = groupSize {
            let orig = xf.shape
            let last = orig[orig.count - 1]
            let xg = xf.reshaped(Array(orig.dropLast()) + [last / gs, gs])
            let ms = mean(xg * xg, axes: [-1], keepDims: true)
            normed = (xg * rsqrt(ms + eps)).reshaped(orig)
        } else {
            let ms = mean(xf * xf, axes: [-1], keepDims: true)
            normed = xf * rsqrt(ms + eps)
        }
        return (normed * (1.0 + weight.asType(.float32))).asType(dt)
    }

    /// Qwen4 gated RMSNorm (used by GatedDeltaNet): `(normed * weight) * act(gate)`. Note `* weight`, NOT `(1 + weight)`.
    public static func qwen4RmsNormGated(
        _ x: MLXArray,
        gate: MLXArray,
        weight: MLXArray,
        eps: Float = 1e-6,
        gateSigmoid: Bool = true
    ) -> MLXArray {
        let dt = x.dtype
        let xf = x.asType(.float32)
        let ms = mean(xf * xf, axes: [-1], keepDims: true)
        let normed = (xf * rsqrt(ms + eps)).asType(dt) * weight
        let gf = gate.asType(.float32)
        let g = gateSigmoid ? sigmoid(gf) : silu(gf)
        return (normed.asType(.float32) * g).asType(dt)
    }

    /// Applies partial RoPE on the leading `cos.dim(-1)` channels using half-split rotation.
    public static func applyPartialRope(
        _ x: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        headAxis: Int
    ) -> MLXArray {
        let c = cos.expandedDimensions(axis: headAxis)
        let s = sin.expandedDimensions(axis: headAxis)
        let rd = c.dim(-1)
        let h = rd / 2
        let fullDim = x.dim(-1)
        let xr = x[.ellipsis, 0 ..< rd]
        let xn = x[.ellipsis, rd ..< fullDim]
        let xrLo = xr[.ellipsis, 0 ..< h]
        let xrHi = xr[.ellipsis, h ..< rd]
        let xrRot = concatenated([-xrHi, xrLo], axis: -1)
        let rotated = (xr * c) + (xrRot * s)
        return rd < fullDim ? concatenated([rotated, xn], axis: -1) : rotated
    }
}
