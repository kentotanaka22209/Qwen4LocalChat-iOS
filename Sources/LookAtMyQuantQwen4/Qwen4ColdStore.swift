import Darwin
import Foundation
import MLX
import os

// MARK: - Low-Level POSIX Pread Helper

enum Qwen4POSIX {
    static func preadExact(fd: Int32, into dst: UnsafeMutableRawPointer, count: Int, offset: Int64) throws {
        guard count > 0 else { return }
        var done = 0
        while done < count {
            let chunk = min(count - done, 1 << 27)
            let r = Darwin.pread(fd, dst + done, chunk, off_t(offset + Int64(done)))
            if r < 0 {
                if errno == EINTR { continue }
                throw Qwen4RuntimeError.ioError("pread failed (errno=\(errno)) at offset \(offset + Int64(done))")
            }
            if r == 0 {
                throw Qwen4RuntimeError.ioError("short pread: got \(done) of \(count) bytes at offset \(offset)")
            }
            done += r
        }
    }
}

// MARK: - Exact 64-Bit Signed N-Gram Hashing

/// Exact Swift implementation of `Qwen4MoeTextNGramEmbedding` (`compute_qwen4_ngram_ids_np`).
/// Uses 64-bit two's-complement wrapping multiplication (`&*`) and positive Euclidean remainder to match PyTorch `int64`.
public func computeQwen4NgramIds(
    inputIds: [[Int]],
    prevCtx: [[Int]],
    layerMultipliers: [Int64],
    headVocabSizes: [Int64],
    headOffsets: [Int64],
    eosTokenId: Int,
    ngramSize: Int = 3,
    headsPerNgram: Int = 8
) -> (ngramIds: [[[Int64]]], newCtx: [[Int]]) {
    let ctxLen = ngramSize - 1
    let B = inputIds.count
    let T = inputIds.first?.count ?? 0
    let totalHeads = (ngramSize - 1) * headsPerNgram
    guard B > 0 && T > 0 else {
        return (Array(repeating: [], count: B), prevCtx)
    }

    var allOut = Array(
        repeating: Array(repeating: Array(repeating: Int64(0), count: totalHeads), count: T),
        count: B
    )
    var newCtx = Array(repeating: Array(repeating: eosTokenId, count: ctxLen), count: B)

    for b in 0 ..< B {
        let pRow = b < prevCtx.count && prevCtx[b].count == ctxLen
            ? prevCtx[b]
            : Array(repeating: eosTokenId, count: ctxLen)
        let hist = pRow + inputIds[b]
        let S = hist.count
        newCtx[b] = Array(hist.suffix(ctxLen))

        // Track index of strict-previous EOS token for each position in `hist`
        var prevEos = Array(repeating: -1, count: S)
        var lastSeenEos = -1
        for i in 0 ..< S {
            prevEos[i] = lastSeenEos
            if hist[i] == eosTokenId {
                lastSeenEos = i
            }
        }

        // Build shifted views [0 ..< ngramSize]
        var shifted = Array(repeating: Array(repeating: Int64(eosTokenId), count: S), count: ngramSize)
        for i in 0 ..< S {
            shifted[0][i] = Int64(hist[i])
        }
        for sh in 1 ..< ngramSize {
            for i in 0 ..< S {
                let segStart = prevEos[i] + 1
                let posInSeg = i - segStart
                if posInSeg >= sh && (i - sh) >= 0 {
                    shifted[sh][i] = Int64(hist[i - sh])
                } else {
                    shifted[sh][i] = Int64(eosTokenId)
                }
            }
        }

        for t in 0 ..< T {
            let pos = S - T + t
            for ng in 2 ... ngramSize {
                let sIdx = (ng - 2) * headsPerNgram
                var mixed = shifted[0][pos] &* layerMultipliers[0]
                for pI in 1 ..< ng {
                    mixed ^= (shifted[pI][pos] &* layerMultipliers[pI])
                }
                for h in 0 ..< headsPerNgram {
                    let hIdx = sIdx + h
                    let vsize = headVocabSizes[hIdx]
                    let rem = mixed % vsize
                    let posRem = rem < 0 ? (rem + vsize) : rem
                    allOut[b][t][hIdx] = posRem + headOffsets[hIdx]
                }
            }
        }
    }

    return (allOut, newCtx)
}

// MARK: - Streaming Zero-RAM Layer-2 PLE N-Gram Table Reader

public final class Qwen4PLETableReader: @unchecked Sendable {
    public struct Stats: Sendable {
        public var pinnedBytes: Int = 0
        public var pinnedBucketsCount: Int = 0
        public var ramHits: Int = 0
        public var diskReads: Int = 0
        public var diskBytes: Int = 0
    }

    public let directory: URL
    public let meta: Qwen4PLENgramMeta
    public let numRows: Int
    public let dim: Int

    private let lutsHost: [String: [Float]]
    private let isShardedBF16: Bool

    // Sharded BF16 fields
    private var shardFds: [Int32] = []
    private var rowsPerShard: Int = 0
    private var shardRowBytes: Int = 0

    // Compact indexed table fields
    private var idxFd: Int32 = -1
    private var idxMapPtr: UnsafeMutableRawPointer?
    private var idxMapSize: Int = 0
    private var binFd: Int32 = -1
    private var blockRows: Int = 4096
    private var nBuckets: Int = 0
    private var buckets: [Qwen4PLENgramBucketMeta] = []
    private var bucketSIn: [Int: [Float]] = [:]
    private var bucketMean: [Int: [Float]] = [:]
    private var pinnedRaw: [Int: Data] = [:]

    private let statsLock = OSAllocatedUnfairLock(initialState: Stats())

    public var stats: Stats {
        statsLock.withLock { $0 }
    }

    public init(directory: URL, lutsHost: [String: [Float]], pleRamMB: Double = 0.0) throws {
        self.directory = directory
        self.lutsHost = lutsHost
        let metaURL = directory.appending(path: "ple_ngram_meta.json")
        guard FileManager.default.fileExists(atPath: metaURL.path) else {
            throw Qwen4RuntimeError.missingFile("ple_ngram_meta.json")
        }
        self.meta = try JSONDecoder().decode(Qwen4PLENgramMeta.self, from: Data(contentsOf: metaURL))
        self.numRows = meta.num_rows
        self.dim = meta.dim
        self.isShardedBF16 = (meta.format == "bf16_sharded")

        if isShardedBF16 {
            try openShards()
        } else {
            try openCompact(pleRamBudgetBytes: max(0, Int((pleRamMB * 1_000_000.0).rounded())))
        }
    }

    deinit {
        close()
    }

    public func close() {
        for fd in shardFds where fd >= 0 { Darwin.close(fd) }
        shardFds.removeAll()
        if let ptr = idxMapPtr, idxMapSize > 0 {
            Darwin.munmap(ptr, idxMapSize)
            idxMapPtr = nil
            idxMapSize = 0
        }
        if idxFd >= 0 {
            Darwin.close(idxFd)
            idxFd = -1
        }
        if binFd >= 0 {
            Darwin.close(binFd)
            binFd = -1
        }
        pinnedRaw.removeAll()
    }

    private func openShards() throws {
        guard meta.dtype == "bfloat16",
              let rps = meta.rows_per_shard, rps > 0,
              let shards = meta.shards, !shards.isEmpty else {
            throw Qwen4RuntimeError.invalidConfiguration("Invalid bf16_sharded PLE metadata")
        }
        self.rowsPerShard = rps
        self.shardRowBytes = dim * 2
        for name in shards {
            let p = directory.appending(path: name).path
            let fd = Darwin.open(p, O_RDONLY)
            guard fd >= 0 else {
                throw Qwen4RuntimeError.missingFile(name)
            }
            _ = fcntl(fd, F_NOCACHE, 1)
            shardFds.append(fd)
        }
    }

    private func openCompact(pleRamBudgetBytes: Int) throws {
        guard let br = meta.block_rows, let nb = meta.n_buckets, let bks = meta.buckets else {
            throw Qwen4RuntimeError.invalidConfiguration("Compact PLE table missing block_rows/n_buckets/buckets")
        }
        self.blockRows = br
        self.nBuckets = nb
        self.buckets = bks

        let metaStURL = directory.appending(path: "ple_ngram_meta.safetensors")
        guard FileManager.default.fileExists(atPath: metaStURL.path) else {
            throw Qwen4RuntimeError.missingFile("ple_ngram_meta.safetensors")
        }
        let rawMetaArrays = try MLX.loadArrays(url: metaStURL)
        for (k, v) in rawMetaArrays {
            let parts = k.split(separator: ".")
            guard let first = parts.first, first.hasPrefix("b"),
                  let kb = Int(first.dropFirst()) else { continue }
            let vf = v.asType(.float32)
            eval(vf)
            if k.hasSuffix(".s_in") {
                bucketSIn[kb] = vf.asArray(Float.self)
            } else if k.hasSuffix(".mean") {
                bucketMean[kb] = vf.asArray(Float.self)
            }
        }

        let idxURL = directory.appending(path: "ple_ngram_index.bin")
        idxFd = Darwin.open(idxURL.path, O_RDONLY)
        guard idxFd >= 0 else {
            throw Qwen4RuntimeError.missingFile("ple_ngram_index.bin")
        }
        var st = Darwin.stat()
        guard Darwin.fstat(idxFd, &st) == 0, st.st_size > 0 else {
            throw Qwen4RuntimeError.ioError("Cannot stat ple_ngram_index.bin")
        }
        idxMapSize = Int(st.st_size)
        let mapped = Darwin.mmap(nil, idxMapSize, PROT_READ, MAP_PRIVATE, idxFd, 0)
        guard mapped != MAP_FAILED, let mapped else {
            throw Qwen4RuntimeError.ioError("mmap failed on ple_ngram_index.bin (errno=\(errno))")
        }
        idxMapPtr = mapped

        let binURL = directory.appending(path: "ple_ngram.bin")
        binFd = Darwin.open(binURL.path, O_RDONLY)
        guard binFd >= 0 else {
            throw Qwen4RuntimeError.missingFile("ple_ngram.bin")
        }
        _ = fcntl(binFd, F_NOCACHE, 1)

        if pleRamBudgetBytes > 0 {
            var used = 0
            var count = 0
            for (kb, em) in bks.enumerated() {
                if em.fmt == "mean" || em.fmt == "zero" {
                    count += 1
                    continue
                }
                let rb = em.row_bytes ?? 0
                let rows = em.rows ?? 0
                let nbytes = em.nbytes ?? (rows * rb)
                if nbytes <= 0 {
                    count += 1
                    continue
                }
                if used + nbytes > pleRamBudgetBytes { break }
                var buf = Data(count: nbytes)
                let off = Int64(em.byte_offset ?? 0)
                try buf.withUnsafeMutableBytes { ptr in
                    try Qwen4POSIX.preadExact(fd: binFd, into: ptr.baseAddress!, count: nbytes, offset: off)
                }
                pinnedRaw[kb] = buf
                used += nbytes
                count += 1
            }
            statsLock.withLock {
                $0.pinnedBytes = used
                $0.pinnedBucketsCount = count
            }
        }
    }

    /// Looks up flattened 64-bit n-gram row IDs and returns `Float` embeddings `[rowIds.count * dim]`.
    public func lookupRowsFlat(_ rowIds: [Int64]) throws -> [Float] {
        if rowIds.isEmpty { return [] }

        // Deduplicate row IDs within batch
        var uniq: [Int64] = []
        var idToUniqIdx: [Int64: Int] = [:]
        var inv = [Int](repeating: 0, count: rowIds.count)
        uniq.reserveCapacity(min(rowIds.count, 64))
        for (i, rid) in rowIds.enumerated() {
            if let existing = idToUniqIdx[rid] {
                inv[i] = existing
            } else {
                let u = uniq.count
                uniq.append(rid)
                idToUniqIdx[rid] = u
                inv[i] = u
            }
        }

        var uniqOut = [Float](repeating: 0, count: uniq.count * dim)

        if isShardedBF16 {
            try lookupShardedBF16(uniq: uniq, out: &uniqOut)
        } else {
            try lookupCompact(uniq: uniq, out: &uniqOut)
        }

        var fullOut = [Float](repeating: 0, count: rowIds.count * dim)
        for (i, u) in inv.enumerated() {
            let srcBase = u * dim
            let dstBase = i * dim
            for d in 0 ..< dim {
                fullOut[dstBase + d] = uniqOut[srcBase + d]
            }
        }
        return fullOut
    }

    private func lookupShardedBF16(uniq: [Int64], out: inout [Float]) throws {
        let rb = shardRowBytes
        var rawAll = [UInt8](repeating: 0, count: uniq.count * rb)
        let ioErrorBox = OSAllocatedUnfairLock(initialState: Error?.none)

        rawAll.withUnsafeMutableBytes { (rawPtr: UnsafeMutableRawBufferPointer) in
            let baseAddr = UInt(bitPattern: rawPtr.baseAddress!)
            DispatchQueue.concurrentPerform(iterations: uniq.count) { ui in
                let row = Int(uniq[ui])
                let shard = row / rowsPerShard
                let local = row % rowsPerShard
                let dst = UnsafeMutableRawPointer(bitPattern: baseAddr + UInt(ui * rb))!
                do {
                    try Qwen4POSIX.preadExact(
                        fd: shardFds[shard],
                        into: dst,
                        count: rb,
                        offset: Int64(local * rb)
                    )
                } catch {
                    ioErrorBox.withLock { if $0 == nil { $0 = error } }
                }
            }
        }
        if let err = ioErrorBox.withLock({ $0 }) { throw err }

        statsLock.withLock {
            $0.diskReads += uniq.count
            $0.diskBytes += uniq.count * rb
        }

        rawAll.withUnsafeBytes { raw in
            for i in 0 ..< (uniq.count * dim) {
                let u16 = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self))
                out[i] = Float(bitPattern: UInt32(u16) << 16)
            }
        }
    }

    private func lookupCompact(uniq: [Int64], out: inout [Float]) throws {
        guard let mapPtr = idxMapPtr else {
            throw Qwen4RuntimeError.ioError("PLE index is not memory-mapped")
        }
        let bucketIdsPtr = mapPtr.assumingMemoryBound(to: UInt8.self)
        let blockPrefixBase = mapPtr + numRows

        // Group unique row IDs by bucket
        var byBucket: [Int: [(ui: Int, loc: Int)]] = [:]
        for (ui, rid64) in uniq.enumerated() {
            let rid = Int(rid64)
            let bi = rid >> 12
            let kb = Int(bucketIdsPtr[rid])
            let start = bi << 12
            var prev = 0
            if rid > start {
                for p in start ..< rid where Int(bucketIdsPtr[p]) == kb {
                    prev += 1
                }
            }
            let prefixOffset = (bi * nBuckets + kb) * 4
            let prefix = Int(UInt32(littleEndian: blockPrefixBase.loadUnaligned(fromByteOffset: prefixOffset, as: UInt32.self)))
            let loc = prefix + prev
            byBucket[kb, default: []].append((ui: ui, loc: loc))
        }

        struct ColdReq {
            let kb: Int
            let idxInBucket: Int
            let rowBytes: Int
            let fileOffset: Int64
            let bufOffset: Int
        }

        var bucketRawBuffers: [Int: [UInt8]] = [:]
        var coldReqs: [ColdReq] = []
        var totalColdBytes = 0
        var localRamHits = 0

        for (kb, pairs) in byBucket {
            let em = buckets[kb]
            let fmt = em.fmt
            if fmt == "mean" {
                if let meanVec = bucketMean[kb] {
                    for (ui, _) in pairs {
                        let base = ui * dim
                        for d in 0 ..< dim { out[base + d] = meanVec[d] }
                    }
                }
                continue
            }
            if fmt == "zero" {
                for (ui, _) in pairs {
                    let base = ui * dim
                    for d in 0 ..< dim { out[base + d] = 0.0 }
                }
                continue
            }
            let rb = em.row_bytes ?? 0
            if let pinned = pinnedRaw[kb] {
                var buf = [UInt8](repeating: 0, count: pairs.count * rb)
                pinned.withUnsafeBytes { (pRaw: UnsafeRawBufferPointer) in
                    for (idx, pair) in pairs.enumerated() {
                        let sOff = pair.loc * rb
                        let dOff = idx * rb
                        for b in 0 ..< rb {
                            buf[dOff + b] = pRaw[sOff + b]
                        }
                    }
                }
                bucketRawBuffers[kb] = buf
                localRamHits += pairs.count
            } else {
                let baseOff = Int64(em.byte_offset ?? 0)
                bucketRawBuffers[kb] = [UInt8](repeating: 0, count: pairs.count * rb)
                for (idx, pair) in pairs.enumerated() {
                    coldReqs.append(ColdReq(
                        kb: kb,
                        idxInBucket: idx,
                        rowBytes: rb,
                        fileOffset: baseOff + Int64(pair.loc * rb),
                        bufOffset: totalColdBytes
                    ))
                    totalColdBytes += rb
                }
            }
        }

        if !coldReqs.isEmpty {
            var coldSlab = [UInt8](repeating: 0, count: totalColdBytes)
            let ioErrorBox = OSAllocatedUnfairLock(initialState: Error?.none)
            let fd = binFd
            coldSlab.withUnsafeMutableBytes { (slabPtr: UnsafeMutableRawBufferPointer) in
                let baseAddr = UInt(bitPattern: slabPtr.baseAddress!)
                if coldReqs.count > 1 {
                    DispatchQueue.concurrentPerform(iterations: coldReqs.count) { ri in
                        let req = coldReqs[ri]
                        let dst = UnsafeMutableRawPointer(bitPattern: baseAddr + UInt(req.bufOffset))!
                        do {
                            try Qwen4POSIX.preadExact(fd: fd, into: dst, count: req.rowBytes, offset: req.fileOffset)
                        } catch {
                            ioErrorBox.withLock { if $0 == nil { $0 = error } }
                        }
                    }
                } else {
                    let req = coldReqs[0]
                    let dst = UnsafeMutableRawPointer(bitPattern: baseAddr + UInt(req.bufOffset))!
                    do {
                        try Qwen4POSIX.preadExact(fd: fd, into: dst, count: req.rowBytes, offset: req.fileOffset)
                    } catch {
                        ioErrorBox.withLock { $0 = error }
                    }
                }
            }
            if let err = ioErrorBox.withLock({ $0 }) { throw err }

            for req in coldReqs {
                let dOff = req.idxInBucket * req.rowBytes
                for b in 0 ..< req.rowBytes {
                    bucketRawBuffers[req.kb]![dOff + b] = coldSlab[req.bufOffset + b]
                }
            }
        }

        let finalRamHits = localRamHits
        let finalDiskReads = coldReqs.count
        let finalDiskBytes = totalColdBytes
        statsLock.withLock {
            $0.ramHits += finalRamHits
            $0.diskReads += finalDiskReads
            $0.diskBytes += finalDiskBytes
        }

        // Decode each bucket and apply inverse FWHT * s_in
        for (kb, rawBuf) in bucketRawBuffers {
            guard let pairs = byBucket[kb] else { continue }
            let em = buckets[kb]
            let fmt = em.fmt
            let rb = em.row_bytes ?? 0
            let count = pairs.count

            if fmt == "fp16" {
                rawBuf.withUnsafeBytes { raw in
                    for (idx, pair) in pairs.enumerated() {
                        let sBase = idx * dim * 2
                        let dBase = pair.ui * dim
                        for d in 0 ..< dim {
                            let u16 = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: sBase + d * 2, as: UInt16.self))
                            out[dBase + d] = Float(bitPattern: UInt32(u16) << 16)
                        }
                    }
                }
            } else {
                let codeBytes = rb - 2
                var cFlat = [UInt8](repeating: 0, count: count * codeBytes)
                var scU16 = [UInt16](repeating: 0, count: count)
                rawBuf.withUnsafeBytes { raw in
                    for idx in 0 ..< count {
                        let rOff = idx * rb
                        for b in 0 ..< codeBytes {
                            cFlat[idx * codeBytes + b] = raw.loadUnaligned(fromByteOffset: rOff + b, as: UInt8.self)
                        }
                        scU16[idx] = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: rOff + codeBytes, as: UInt16.self))
                    }
                }
                var qFlat = [Float](repeating: 0, count: count * dim)
                cFlat.withUnsafeBytes { cRaw in
                    scU16.withUnsafeBufferPointer { scPtr in
                        qFlat.withUnsafeMutableBufferPointer { qPtr in
                            if Qwen4FormatInfo.isRtr(fmt) {
                                Qwen4Kernels.decodeTrellisRowsCPU(
                                    rawBytes: cRaw.baseAddress!,
                                    scalesF16: scPtr.baseAddress!,
                                    lut: lutsHost[fmt]!,
                                    rows: count,
                                    n: dim,
                                    fmt: fmt,
                                    out: qPtr.baseAddress!
                                )
                            } else if let k = Qwen4FormatInfo.lmBits(fmt) {
                                Qwen4Kernels.decodeLMRowsCPU(
                                    rawBytes: cRaw.baseAddress!,
                                    scalesF16: scPtr.baseAddress!,
                                    levels: lutsHost[fmt]!,
                                    rows: count,
                                    n: dim,
                                    bits: k,
                                    out: qPtr.baseAddress!
                                )
                            }
                        }
                    }
                }
                qFlat.withUnsafeMutableBufferPointer { qPtr in
                    Qwen4Kernels.fwhtPow2InPlace(qPtr.baseAddress!, rows: count, dim: dim)
                }
                let sIn = bucketSIn[kb]
                for (idx, pair) in pairs.enumerated() {
                    let sBase = idx * dim
                    let dBase = pair.ui * dim
                    if let sIn {
                        for d in 0 ..< dim { out[dBase + d] = qFlat[sBase + d] * sIn[d] }
                    } else {
                        for d in 0 ..< dim { out[dBase + d] = qFlat[sBase + d] }
                    }
                }
            }
        }
    }
}

// MARK: - Cold Routed Expert Flash Store (`layer_XX_cold.bin` + 256 MB LRU Cache)

public final class Qwen4ColdExpertStore: @unchecked Sendable {
    public struct ExpertSideWeights: @unchecked Sendable {
        public let fmt: String
        public let codes: MLXArray
        public let scales: MLXArray?
        public let sIn: MLXArray?
        public let sOut: MLXArray?
        public let blockScales: MLXArray?
        public let outer: MLXArray?
        public let sBlk: MLXArray?
    }

    public struct ExpertEntry: @unchecked Sendable {
        public let gu: ExpertSideWeights
        public let dn: ExpertSideWeights
        public let byteSize: Int
    }

    public struct Stats: Sendable {
        public var hits: Int = 0
        public var misses: Int = 0
        public var bytesRead: Int = 0
        public var readSeconds: Double = 0.0
        public var currentCacheBytes: Int = 0
        public var maxCacheBytes: Int = 0

        public var hitRate: Double {
            let total = hits + misses
            return total > 0 ? Double(hits) / Double(total) : 0.0
        }
    }

    private struct CacheKey: Hashable {
        let layerIdx: Int
        let expertId: Int
    }

    private final class CacheNode {
        let entry: ExpertEntry
        var tick: UInt64
        init(entry: ExpertEntry, tick: UInt64) {
            self.entry = entry
            self.tick = tick
        }
    }

    public let directory: URL
    private let lock = NSLock()
    private var maxCacheBytes: Int
    private var curBytes: Int = 0
    private var tick: UInt64 = 0
    private var cache: [CacheKey: CacheNode] = [:]
    private var fds: [Int: Int32] = [:]
    private var indices: [Int: [Int: Qwen4ColdEntryMeta]] = [:]
    private var intermediateSizes: [Int: Int] = [:]
    private var hiddenSizes: [Int: Int] = [:]
    private var disabledOutRot: [Int: (gu: Set<String>, dn: Set<String>)] = [:]

    private var hits: Int = 0
    private var misses: Int = 0
    private var bytesRead: Int = 0
    private var readSeconds: Double = 0.0

    public init(
        directory: URL,
        layerMetas: [Qwen4LayerMeta],
        maxCacheBytes: Int = 256 * 1024 * 1024
    ) throws {
        self.directory = directory
        self.maxCacheBytes = max(0, maxCacheBytes)

        do {
            for (li, lm) in layerMetas.enumerated() {
                let exp = lm.experts
                intermediateSizes[li] = exp.intermediate_size
                hiddenSizes[li] = exp.hidden_size

                var disGU: Set<String> = ["nvfp4r"]
                for (fmt, info) in exp.gu_formats where info.out_rot == false { disGU.insert(fmt) }
                var disDN: Set<String> = ["nvfp4r"]
                for (fmt, info) in exp.dn_formats where info.out_rot == false { disDN.insert(fmt) }
                disabledOutRot[li] = (disGU, disDN)

                if let cfile = exp.cold_file {
                    let path = directory.appending(path: cfile).path
                    let fd = Darwin.open(path, O_RDONLY)
                    guard fd >= 0 else {
                        throw Qwen4RuntimeError.missingFile(cfile)
                    }
                    _ = fcntl(fd, F_NOCACHE, 1)
                    _ = fcntl(fd, F_RDAHEAD, 0)
                    fds[li] = fd

                    var layerIdxMap: [Int: Qwen4ColdEntryMeta] = [:]
                    if let ci = exp.cold_index {
                        for (k, v) in ci {
                            if let eid = Int(k) {
                                layerIdxMap[eid] = v
                            }
                        }
                    }
                    indices[li] = layerIdxMap
                }
            }
        } catch {
            close()
            throw error
        }
    }

    deinit {
        close()
    }

    public func close() {
        lock.lock()
        defer { lock.unlock() }
        for fd in fds.values where fd >= 0 {
            Darwin.close(fd)
        }
        fds.removeAll()
        cache.removeAll()
        curBytes = 0
    }

    public func purgeCache() {
        lock.lock()
        defer { lock.unlock() }
        cache.removeAll()
        curBytes = 0
        Memory.clearCache()
    }

    public func setMaxCacheBytes(_ bytes: Int) {
        lock.lock()
        defer { lock.unlock() }
        maxCacheBytes = max(0, bytes)
        evictIfNeeded()
    }

    public func resetStats() {
        lock.lock()
        defer { lock.unlock() }
        hits = 0
        misses = 0
        bytesRead = 0
        readSeconds = 0.0
    }

    public var stats: Stats {
        lock.lock()
        defer { lock.unlock() }
        return Stats(
            hits: hits,
            misses: misses,
            bytesRead: bytesRead,
            readSeconds: readSeconds,
            currentCacheBytes: curBytes,
            maxCacheBytes: maxCacheBytes
        )
    }

    private func evictIfNeeded() {
        while curBytes > maxCacheBytes, !cache.isEmpty {
            var oldestKey: CacheKey?
            var oldestTick: UInt64 = .max
            for (k, node) in cache where node.tick < oldestTick {
                oldestTick = node.tick
                oldestKey = k
            }
            guard let k = oldestKey, let evicted = cache.removeValue(forKey: k) else { break }
            curBytes = max(0, curBytes - evicted.entry.byteSize)
        }
    }

    public func getExpert(layerIdx: Int, expertId: Int) throws -> ExpertEntry {
        let key = CacheKey(layerIdx: layerIdx, expertId: expertId)

        lock.lock()
        if let hit = cache[key] {
            tick += 1
            hit.tick = tick
            hits += 1
            let entry = hit.entry
            lock.unlock()
            return entry
        }
        guard let fd = fds[layerIdx],
              let entryMeta = indices[layerIdx]?[expertId] else {
            lock.unlock()
            throw Qwen4RuntimeError.ioError("Missing cold expert index for layer \(layerIdx) expert \(expertId)")
        }
        let inter = intermediateSizes[layerIdx] ?? 512
        let hidden = hiddenSizes[layerIdx] ?? 2048
        let dis = disabledOutRot[layerIdx] ?? (["nvfp4r"], ["nvfp4r"])
        lock.unlock()

        // Perform aligned flash pread outside lock so multiple reads or UI queries don't contend
        let t0 = CFAbsoluteTimeGetCurrent()
        var raw = [UInt8](repeating: 0, count: entryMeta.nbytes)
        try raw.withUnsafeMutableBytes { ptr in
            try Qwen4POSIX.preadExact(
                fd: fd,
                into: ptr.baseAddress!,
                count: entryMeta.nbytes,
                offset: Int64(entryMeta.offset)
            )
        }
        let elapsed = CFAbsoluteTimeGetCurrent() - t0

        // Parse binary parts into MLXArrays and materialize immediately so `raw` can be freed
        var guArrays: [String: MLXArray] = [:]
        var dnArrays: [String: MLXArray] = [:]
        var guBits: [String: [UInt8]] = [:]
        var dnBits: [String: [UInt8]] = [:]

        var pos = 0
        raw.withUnsafeBytes { rawBuf in
            let base = rawBuf.baseAddress!
            for part in entryMeta.parts {
                let nb = part.nbytes
                let slicePtr = UnsafeRawBufferPointer(start: base + pos, count: nb)
                if part.name == "s_in_bits" || part.name == "s_out_bits" {
                    let bytes = Array(slicePtr.bindMemory(to: UInt8.self))
                    if part.side == "gu" { guBits[part.name] = bytes } else { dnBits[part.name] = bytes }
                } else {
                    let arr: MLXArray
                    switch part.dtype {
                    case "uint8":
                        arr = MLXArray(slicePtr, part.shape, type: UInt8.self)
                    case "int8":
                        arr = MLXArray(slicePtr, part.shape, type: Int8.self)
                    case "int32":
                        arr = MLXArray(slicePtr, part.shape, type: Int32.self)
                    case "uint32":
                        arr = MLXArray(slicePtr, part.shape, type: UInt32.self)
                    case "float16":
                        arr = MLXArray(slicePtr, part.shape, type: Float16.self)
                    case "float32":
                        arr = MLXArray(slicePtr, part.shape, type: Float.self)
                    default:
                        arr = MLXArray(slicePtr, [nb], type: UInt8.self)
                    }
                    if part.side == "gu" { guArrays[part.name] = arr } else { dnArrays[part.name] = arr }
                }
                pos += nb
            }
        }

        func buildSide(
            side: String,
            fmt: String,
            arrays: [String: MLXArray],
            bits: [String: [UInt8]],
            outWidth: Int,
            disabled: Set<String>
        ) -> (ExpertSideWeights, [MLXArray]) {
            var toEval: [MLXArray] = []
            let codes = arrays["codes"]!
            toEval.append(codes)
            let scales = arrays["scales"]
            if let scales { toEval.append(scales) }
            let blockScales = arrays["block_scales"]
            if let blockScales { toEval.append(blockScales) }
            let outer = arrays["outer"]
            if let outer { toEval.append(outer) }
            let sBlk = arrays["s_blk"]?.asType(.float32)
            if let sBlk { toEval.append(sBlk) }

            var sIn: MLXArray?
            if let inBits = bits["s_in_bits"] {
                let signs = Qwen4FormatInfo.unpackSigns(inBits, rowCount: 1, width: inter)
                let arr = MLXArray(signs)
                sIn = arr
                toEval.append(arr)
            }

            var sOut: MLXArray?
            if !disabled.contains(fmt), let outBits = bits["s_out_bits"] {
                let signs = Qwen4FormatInfo.unpackSigns(outBits, rowCount: 1, width: outWidth)
                let arr = MLXArray(signs)
                sOut = arr
                toEval.append(arr)
            }

            return (
                ExpertSideWeights(
                    fmt: fmt,
                    codes: codes,
                    scales: scales,
                    sIn: sIn,
                    sOut: sOut,
                    blockScales: blockScales,
                    outer: outer,
                    sBlk: sBlk
                ),
                toEval
            )
        }

        let (guSide, guEval) = buildSide(
            side: "gu", fmt: entryMeta.gu_fmt, arrays: guArrays, bits: guBits,
            outWidth: 2 * inter, disabled: dis.gu
        )
        let (dnSide, dnEval) = buildSide(
            side: "dn", fmt: entryMeta.dn_fmt, arrays: dnArrays, bits: dnBits,
            outWidth: hidden, disabled: dis.dn
        )
        eval(guEval + dnEval)

        let built = ExpertEntry(gu: guSide, dn: dnSide, byteSize: pos)

        lock.lock()
        defer { lock.unlock() }
        misses += 1
        bytesRead += entryMeta.nbytes
        readSeconds += elapsed

        if built.byteSize <= maxCacheBytes && maxCacheBytes > 0 {
            tick += 1
            cache[key] = CacheNode(entry: built, tick: tick)
            curBytes += built.byteSize
            evictIfNeeded()
        }
        return built
    }
}
