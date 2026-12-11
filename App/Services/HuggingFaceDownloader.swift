import Foundation

// MARK: - Streaming HTTP Range Resumable File Downloader for Multi-GB Hugging Face Models

private final class StreamingFileDownloadDelegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let destinationPartURL: URL
    private let existingOffset: Int64
    private let onBytes: @Sendable (Int64, Int64) -> Void
    private var fileHandle: FileHandle?
    private var bytesWritten: Int64 = 0
    private var expectedTotal: Int64 = 0
    private var continuation: CheckedContinuation<Void, Error>?
    private var finished = false

    init(
        destinationPartURL: URL,
        existingOffset: Int64,
        expectedSize: Int64,
        onBytes: @escaping @Sendable (Int64, Int64) -> Void,
        continuation: CheckedContinuation<Void, Error>
    ) {
        self.destinationPartURL = destinationPartURL
        self.existingOffset = existingOffset
        self.bytesWritten = existingOffset
        self.expectedTotal = expectedSize
        self.onBytes = onBytes
        self.continuation = continuation
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let http = response as? HTTPURLResponse else {
            finish(with: .failure(URLError(.badServerResponse)))
            completionHandler(.cancel)
            return
        }

        if http.statusCode == 416 {
            // Range Not Satisfiable -> already fully downloaded
            finish(with: .success(()))
            completionHandler(.cancel)
            return
        }

        guard (200 ... 299).contains(http.statusCode) else {
            let err = NSError(
                domain: "HuggingFaceDownloader",
                code: http.statusCode,
                userInfo: [NSLocalizedDescriptionKey: "HTTP \(http.statusCode) from Hugging Face"]
            )
            finish(with: .failure(err))
            completionHandler(.cancel)
            return
        }

        let fm = FileManager.default
        do {
            if http.statusCode == 206 && existingOffset > 0 {
                // Partial content: append to existing `.part` file
                if expectedTotal <= 0 && response.expectedContentLength > 0 {
                    expectedTotal = existingOffset + response.expectedContentLength
                }
                let fh = try FileHandle(forWritingTo: destinationPartURL)
                try fh.seekToEnd()
                self.fileHandle = fh
            } else {
                // Full response (200): recreate `.part` file from byte 0
                bytesWritten = 0
                if expectedTotal <= 0 && response.expectedContentLength > 0 {
                    expectedTotal = response.expectedContentLength
                }
                if fm.fileExists(atPath: destinationPartURL.path) {
                    try fm.removeItem(at: destinationPartURL)
                }
                fm.createFile(atPath: destinationPartURL.path, contents: nil)
                self.fileHandle = try FileHandle(forWritingTo: destinationPartURL)
            }
            completionHandler(.allow)
        } catch {
            finish(with: .failure(error))
            completionHandler(.cancel)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard !finished, let fh = fileHandle else { return }
        do {
            try fh.write(contentsOf: data)
            bytesWritten += Int64(data.count)
            onBytes(bytesWritten, expectedTotal)
        } catch {
            dataTask.cancel()
            finish(with: .failure(error))
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        try? fileHandle?.close()
        fileHandle = nil
        if let error {
            finish(with: .failure(error))
        } else {
            finish(with: .success(()))
        }
    }

    private func finish(with result: Result<Void, Error>) {
        guard !finished else { return }
        finished = true
        try? fileHandle?.close()
        fileHandle = nil
        switch result {
        case .success:
            continuation?.resume()
        case .failure(let err):
            continuation?.resume(throwing: err)
        }
        continuation = nil
    }
}

// MARK: - Observable Hugging Face Model & External Folder Manager

@MainActor
public final class HuggingFaceDownloader: ObservableObject {
    public struct RemoteFileSpec: Identifiable, Sendable {
        public var id: String { filename }
        public let filename: String
        public let sizeBytes: Int64
    }

    public enum DownloadState: Equatable {
        case idle
        case fetchingManifest
        case downloading
        case paused
        case completed
        case failed(String)
    }

    @Published public private(set) var state: DownloadState = .idle
    @Published public private(set) var currentFileName: String = ""
    @Published public private(set) var currentFileIndex: Int = 0
    @Published public private(set) var totalFileCount: Int = 0
    @Published public private(set) var downloadedBytes: Int64 = 0
    @Published public private(set) var totalBytes: Int64 = 20_552_226_172
    @Published public private(set) var speedMBps: Double = 0.0
    @Published public private(set) var isModelReady: Bool = false
    @Published public private(set) var isDrafterReady: Bool = false
    @Published public private(set) var isDownloadingDrafter: Bool = false
    @Published public private(set) var missingFilesCount: Int = 0
    @Published public private(set) var activeModelDirectory: URL
    @Published public private(set) var usingExternalFolder: Bool = false
    @Published public var hfToken: String {
        didSet { UserDefaults.standard.set(hfToken, forKey: "qwen4_hf_token") }
    }

    private var activeTask: Task<Void, Never>?
    private var currentURLTask: URLSessionDataTask?
    private var securityScopedURL: URL?

    private static let bookmarkDefaultsKey = "qwen4_external_folder_bookmark"
    private static let sourceModeDefaultsKey = "qwen4_model_source_external"

    public let managedModelDirectory: URL
    public let managedDrafterDirectory: URL

    public init() {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let modelsRoot = docs.appending(path: "Models", directoryHint: .isDirectory)
        let modelDir = modelsRoot.appending(path: "Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB", directoryHint: .isDirectory)
        let drafterDir = modelsRoot.appending(path: "Qwen4-35B-A3B-LookAtMyQuant-drafter", directoryHint: .isDirectory)

        try? FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: drafterDir, withIntermediateDirectories: true)
        Self.excludeFromBackup(modelsRoot)

        self.managedModelDirectory = modelDir
        self.managedDrafterDirectory = drafterDir
        self.activeModelDirectory = modelDir
        self.hfToken = UserDefaults.standard.string(forKey: "qwen4_hf_token") ?? ""

        restoreExternalBookmarkIfSaved()
        refreshInventoryStatus()
    }

    private static func excludeFromBackup(_ url: URL) {
        var mutable = url
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? mutable.setResourceValues(values)
    }

    // MARK: - Disk Space & Completeness Checks

    public var availableDiskBytes: Int64 {
        let vals = try? managedModelDirectory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return vals?.volumeAvailableCapacityForImportantUsage ?? 0
    }

    public var localManagedBytesOnDisk: Int64 {
        Self.directoryBytes(at: managedModelDirectory)
    }

    public static func directoryBytes(at dir: URL) -> Int64 {
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.fileSizeKey]) else {
            return 0
        }
        var sum: Int64 = 0
        for item in items {
            if let sz = try? item.resourceValues(forKeys: [.fileSizeKey]).fileSize {
                sum += Int64(sz)
            }
        }
        return sum
    }

    public func refreshInventoryStatus() {
        // Also auto-detect if the user dropped files directly into Documents via Finder File Sharing!
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        if !usingExternalFolder && !ModelRequiredFiles.missingCoreFiles(in: managedModelDirectory).isEmpty {
            if ModelRequiredFiles.missingCoreFiles(in: docs).isEmpty {
                activeModelDirectory = docs
            } else {
                activeModelDirectory = managedModelDirectory
            }
        }

        let missing = ModelRequiredFiles.missingCoreFiles(in: activeModelDirectory)
        missingFilesCount = missing.count
        isModelReady = missing.isEmpty
        if isModelReady && state == .idle {
            state = .completed
        }
        isDrafterReady = ModelRequiredFiles.hasCompleteDrafter(in: managedDrafterDirectory)
        downloadedBytes = Self.directoryBytes(at: activeModelDirectory)
    }

    // MARK: - External Folder ("Files" App / USB-C SSD) Support

    public func selectExternalModelFolder(_ folderURL: URL) throws {
        releaseSecurityScope()
        let started = folderURL.startAccessingSecurityScopedResource()
        if started {
            securityScopedURL = folderURL
        }
        if let bookmark = try? folderURL.bookmarkData(options: [], includingResourceValuesForKeys: nil, relativeTo: nil) {
            UserDefaults.standard.set(bookmark, forKey: Self.bookmarkDefaultsKey)
            UserDefaults.standard.set(true, forKey: Self.sourceModeDefaultsKey)
        }
        usingExternalFolder = true
        activeModelDirectory = folderURL
        refreshInventoryStatus()
    }

    public func switchToManagedDownloadFolder() {
        releaseSecurityScope()
        UserDefaults.standard.set(false, forKey: Self.sourceModeDefaultsKey)
        usingExternalFolder = false
        activeModelDirectory = managedModelDirectory
        refreshInventoryStatus()
    }

    private func restoreExternalBookmarkIfSaved() {
        guard UserDefaults.standard.bool(forKey: Self.sourceModeDefaultsKey),
              let data = UserDefaults.standard.data(forKey: Self.bookmarkDefaultsKey) else {
            return
        }
        var isStale = false
        if let url = try? URL(resolvingBookmarkData: data, options: [], relativeTo: nil, bookmarkDataIsStale: &isStale) {
            if url.startAccessingSecurityScopedResource() {
                securityScopedURL = url
            }
            usingExternalFolder = true
            activeModelDirectory = url
        }
    }

    private func releaseSecurityScope() {
        if let url = securityScopedURL {
            url.stopAccessingSecurityScopedResource()
            securityScopedURL = nil
        }
    }

    // MARK: - Resumable Multi-File Download from Hugging Face

    public func startOrResumeDownload() {
        guard state != .downloading && state != .fetchingManifest else { return }
        if usingExternalFolder {
            switchToManagedDownloadFolder()
        }

        state = .fetchingManifest
        activeTask = Task { [weak self] in
            guard let self else { return }
            do {
                let specs = try await self.fetchRemoteFileSpecs(
                    repoId: ModelRequiredFiles.defaultRepoId,
                    fallbackFiles: ModelRequiredFiles.coreFiles
                )
                let remoteTotal = specs.reduce(Int64(0)) { $0 + max(0, $1.sizeBytes) }
                if remoteTotal > 0 {
                    self.totalBytes = remoteTotal
                }
                self.totalFileCount = specs.count
                self.state = .downloading

                var completedBytesBeforeCurrent: Int64 = 0
                let fm = FileManager.default

                for (idx, spec) in specs.enumerated() {
                    try Task.checkCancellation()
                    self.currentFileIndex = idx + 1
                    self.currentFileName = spec.filename

                    let finalURL = self.managedModelDirectory.appending(path: spec.filename)
                    if fm.fileExists(atPath: finalURL.path),
                       let sz = (try? finalURL.resourceValues(forKeys: [.fileSizeKey]))?.fileSize {
                        if spec.sizeBytes <= 0 || Int64(sz) == spec.sizeBytes {
                            completedBytesBeforeCurrent += Int64(sz)
                            self.downloadedBytes = completedBytesBeforeCurrent
                            continue
                        }
                    }

                    try await self.downloadSingleFileResumable(
                        repoId: ModelRequiredFiles.defaultRepoId,
                        spec: spec,
                        destinationDirectory: self.managedModelDirectory,
                        baseDownloadedBytes: completedBytesBeforeCurrent
                    )
                    if let sz = (try? finalURL.resourceValues(forKeys: [.fileSizeKey]))?.fileSize {
                        completedBytesBeforeCurrent += Int64(sz)
                    } else {
                        completedBytesBeforeCurrent += max(0, spec.sizeBytes)
                    }
                    self.downloadedBytes = completedBytesBeforeCurrent
                }

                Self.excludeFromBackup(self.managedModelDirectory)
                self.speedMBps = 0
                self.refreshInventoryStatus()
                if self.isModelReady {
                    self.state = .completed
                } else {
                    self.state = .failed("一部ファイルが不足しています（残り \(self.missingFilesCount) 個）")
                }
            } catch is CancellationError {
                self.speedMBps = 0
                self.state = .paused
            } catch let urlErr as URLError where urlErr.code == .cancelled {
                self.speedMBps = 0
                self.state = .paused
            } catch {
                self.speedMBps = 0
                self.state = .failed(error.localizedDescription)
            }
        }
    }

    public func pauseDownload() {
        currentURLTask?.cancel()
        currentURLTask = nil
        activeTask?.cancel()
        activeTask = nil
        speedMBps = 0
        state = .paused
    }

    public func deleteManagedDownloads() {
        pauseDownload()
        try? FileManager.default.removeItem(at: managedModelDirectory)
        try? FileManager.default.createDirectory(at: managedModelDirectory, withIntermediateDirectories: true)
        Self.excludeFromBackup(managedModelDirectory)
        state = .idle
        refreshInventoryStatus()
    }

    public func downloadOptionalDrafter() async throws {
        guard !isDownloadingDrafter else { return }
        isDownloadingDrafter = true
        defer { isDownloadingDrafter = false }

        let specs = try await fetchRemoteFileSpecs(
            repoId: ModelRequiredFiles.drafterRepoId,
            fallbackFiles: ModelRequiredFiles.drafterFiles
        )
        for spec in specs {
            try await downloadSingleFileResumable(
                repoId: ModelRequiredFiles.drafterRepoId,
                spec: spec,
                destinationDirectory: managedDrafterDirectory,
                baseDownloadedBytes: nil
            )
        }
        Self.excludeFromBackup(managedDrafterDirectory)
        refreshInventoryStatus()
    }

    // MARK: - Internal Networking

    private func fetchRemoteFileSpecs(repoId: String, fallbackFiles: [String]) async throws -> [RemoteFileSpec] {
        let apiURL = URL(string: "https://huggingface.co/api/models/\(repoId)?blobs=true")!
        var req = URLRequest(url: apiURL)
        req.timeoutInterval = 30
        if !hfToken.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            req.setValue("Bearer \(hfToken.trimmingCharacters(in: .whitespacesAndNewlines))", forHTTPHeaderField: "Authorization")
        }

        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            if let http = resp as? HTTPURLResponse, (200 ... 299).contains(http.statusCode),
               let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
               let siblings = obj["siblings"] as? [[String: Any]] {
                let skipNames: Set<String> = [".gitattributes", "README.md"]
                var specs: [RemoteFileSpec] = []
                for sib in siblings {
                    guard let rfn = sib["rfilename"] as? String, !skipNames.contains(rfn) else { continue }
                    let sz = (sib["size"] as? NSNumber)?.int64Value
                        ?? ((sib["lfs"] as? [String: Any])?["size"] as? NSNumber)?.int64Value
                        ?? 0
                    specs.append(RemoteFileSpec(filename: rfn, sizeBytes: sz))
                }
                // Download small metadata/config files first, large binary slabs last
                specs.sort { a, b in
                    if a.sizeBytes != b.sizeBytes { return a.sizeBytes < b.sizeBytes }
                    return a.filename < b.filename
                }
                if !specs.isEmpty { return specs }
            }
        } catch {
            // Fall back to built-in file list if HF metadata endpoint is unreachable
        }
        return fallbackFiles.map { RemoteFileSpec(filename: $0, sizeBytes: 0) }
    }

    private func downloadSingleFileResumable(
        repoId: String,
        spec: RemoteFileSpec,
        destinationDirectory: URL,
        baseDownloadedBytes: Int64?
    ) async throws {
        let fm = FileManager.default
        let finalURL = destinationDirectory.appending(path: spec.filename)
        let partURL = destinationDirectory.appending(path: spec.filename + ".part")
        try? fm.createDirectory(at: finalURL.deletingLastPathComponent(), withIntermediateDirectories: true)

        if !fm.fileExists(atPath: partURL.path) {
            fm.createFile(atPath: partURL.path, contents: nil)
        }
        let existingBytes = Int64((try? partURL.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
        if spec.sizeBytes > 0 && existingBytes == spec.sizeBytes {
            if fm.fileExists(atPath: finalURL.path) { try? fm.removeItem(at: finalURL) }
            try fm.moveItem(at: partURL, to: finalURL)
            return
        }

        let encodedPath = spec.filename.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? spec.filename
        let fileURL = URL(string: "https://huggingface.co/\(repoId)/resolve/main/\(encodedPath)?download=true")!
        var req = URLRequest(url: fileURL)
        req.timeoutInterval = 120
        if existingBytes > 0 {
            req.setValue("bytes=\(existingBytes)-", forHTTPHeaderField: "Range")
        }
        let trimmedToken = hfToken.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedToken.isEmpty {
            req.setValue("Bearer \(trimmedToken)", forHTTPHeaderField: "Authorization")
        }

        let speedSampleStart = CFAbsoluteTimeGetCurrent()
        let startOffset = existingBytes

        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
                let delegate = StreamingFileDownloadDelegate(
                    destinationPartURL: partURL,
                    existingOffset: existingBytes,
                    expectedSize: spec.sizeBytes,
                    onBytes: { [weak self] fileCurBytes, _ in
                        guard let self else { return }
                        let dt = max(0.1, CFAbsoluteTimeGetCurrent() - speedSampleStart)
                        let deltaMB = Double(max(0, fileCurBytes - startOffset)) / 1_000_000.0
                        let instSpeed = deltaMB / dt
                        Task { @MainActor [weak self] in
                            guard let self else { return }
                            if let base = baseDownloadedBytes {
                                self.downloadedBytes = base + fileCurBytes
                            }
                            self.speedMBps = instSpeed
                        }
                    },
                    continuation: cont
                )
                let cfg = URLSessionConfiguration.default
                cfg.waitsForConnectivity = true
                let session = URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
                let task = session.dataTask(with: req)
                Task { @MainActor [weak self] in
                    self?.currentURLTask = task
                }
                task.resume()
                session.finishTasksAndInvalidate()
            }
        } onCancel: {
            Task { @MainActor [weak self] in
                self?.currentURLTask?.cancel()
            }
        }

        if fm.fileExists(atPath: finalURL.path) {
            try? fm.removeItem(at: finalURL)
        }
        try fm.moveItem(at: partURL, to: finalURL)
    }
}
