import SwiftUI
import UniformTypeIdentifiers

struct ModelManagerSheet: View {
    @EnvironmentObject private var downloader: HuggingFaceDownloader
    @EnvironmentObject private var aiService: LocalAIService
    @Environment(\.dismiss) private var dismiss

    @State private var showFolderPicker = false
    @State private var showDeleteConfirm = false
    @State private var folderError: String?
    @State private var drafterError: String?

    var body: some View {
        NavigationStack {
            Form {
                Section("モデル準備ステータス") {
                    HStack {
                        Image(systemName: downloader.isModelReady ? "checkmark.seal.fill" : "exclamationmark.triangle.fill")
                            .foregroundStyle(downloader.isModelReady ? .green : .orange)
                            .font(.title3)
                        VStack(alignment: .leading, spacing: 3) {
                            Text(downloader.isModelReady ? "すべてのモデルファイルが揃っています" : "モデルファイルが未完了です (不足: \(downloader.missingFilesCount) 個)")
                                .font(.subheadline.weight(.semibold))
                            Text(downloader.activeModelDirectory.path)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .lineLimit(2)
                        }
                    }

                    HStack {
                        Text("端末の空きストレージ")
                        Spacer()
                        Text(formatBytes(downloader.availableDiskBytes))
                            .font(.subheadline.monospacedDigit())
                            .foregroundStyle(downloader.availableDiskBytes < 19_000_000_000 && !downloader.isModelReady ? .red : .secondary)
                    }

                    if downloader.isModelReady && !aiService.isLoaded {
                        Button {
                            aiService.loadModel(
                                from: downloader.activeModelDirectory,
                                drafterDirectory: downloader.isDrafterReady ? downloader.managedDrafterDirectory : nil
                            )
                            dismiss()
                        } label: {
                            Label("このモデルをロードしてチャット開始", systemImage: "bolt.fill")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                    }
                }

                Section {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Hugging Face: \(ModelRequiredFiles.defaultRepoId)")
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)

                        let progress = downloader.totalBytes > 0
                            ? min(1.0, Double(downloader.downloadedBytes) / Double(downloader.totalBytes))
                            : 0.0
                        ProgressView(value: progress)

                        HStack {
                            Text("\(formatBytes(downloader.downloadedBytes)) / \(formatBytes(downloader.totalBytes))")
                            Spacer()
                            if downloader.state == .downloading {
                                Text(String(format: "%.1f MB/s", downloader.speedMBps))
                            } else {
                                Text(String(format: "%.0f%%", progress * 100))
                            }
                        }
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)

                        if !downloader.currentFileName.isEmpty && downloader.state == .downloading {
                            Text("取得中 (\(downloader.currentFileIndex)/\(downloader.totalFileCount)): \(downloader.currentFileName)")
                                .font(.caption2.monospaced())
                                .foregroundStyle(.secondary)
                        }

                        if case .failed(let msg) = downloader.state {
                            Text("エラー: \(msg)")
                                .font(.caption)
                                .foregroundStyle(.red)
                        }
                    }

                    HStack {
                        if downloader.state == .downloading || downloader.state == .fetchingManifest {
                            Button(role: .cancel) {
                                downloader.pauseDownload()
                            } label: {
                                Label("一時停止 (レジューム可)", systemImage: "pause.circle.fill")
                            }
                        } else {
                            Button {
                                downloader.startOrResumeDownload()
                            } label: {
                                Label(
                                    downloader.downloadedBytes > 0 && !downloader.isModelReady
                                        ? "ダウンロードを再開 (Resume)"
                                        : "Hugging Face から直接ダウンロード",
                                    systemImage: "icloud.and.arrow.down.fill"
                                )
                            }
                        }
                    }

                    SecureField("Hugging Face Token (任意・高速化用)", text: $downloader.hfToken)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                } header: {
                    Text("方法1: アプリ内レジューム対応ダウンローダー (約 18.6 GB)")
                } footer: {
                    Text("通信が途切れても HTTP Range リクエストにより途中バイトから再開されます。iCloud バックアップ対象からは自動除外されます。")
                }

                Section {
                    Button {
                        showFolderPicker = true
                    } label: {
                        Label("「ファイル」アプリ / 外付け USB-C SSD からフォルダを選択...", systemImage: "folder.badge.gearshape")
                    }

                    if downloader.usingExternalFolder {
                        Button("アプリ内ダウンロードフォルダに戻す") {
                            downloader.switchToManagedDownloadFolder()
                        }
                        .font(.footnote)
                    }

                    if let folderError {
                        Text(folderError)
                            .font(.caption)
                            .foregroundStyle(.red)
                    }
                } header: {
                    Text("方法2: ローカルフォルダ指定 / Finder USB 転送")
                } footer: {
                    Text("Mac / Windows PC で事前にダウンロードしたモデルフォルダを「ファイル」アプリ（または USB-C 外付け SSD）から直接指定できます。Finder / iTunes のファイル共有で本アプリのフォルダ直下に配置した場合も自動認識されます。")
                }

                Section {
                    HStack {
                        VStack(alignment: .leading, spacing: 3) {
                            Text("4-Bit Speculative Drafter (+51.9 MB)")
                                .font(.subheadline)
                            Text(downloader.isDrafterReady ? "ダウンロード済み" : "未ダウンロード (Greedy 推論を高速化)")
                                .font(.caption)
                                .foregroundStyle(downloader.isDrafterReady ? .green : .secondary)
                        }
                        Spacer()
                        if downloader.isDownloadingDrafter {
                            ProgressView()
                        } else if !downloader.isDrafterReady {
                            Button("取得") {
                                Task {
                                    do {
                                        try await downloader.downloadOptionalDrafter()
                                    } catch {
                                        drafterError = error.localizedDescription
                                    }
                                }
                            }
                            .buttonStyle(.bordered)
                        }
                    }
                    if let drafterError {
                        Text(drafterError).font(.caption).foregroundStyle(.red)
                    }
                } header: {
                    Text("オプション: 投機的デコーディング用ドラフター")
                }

                if downloader.localManagedBytesOnDisk > 0 {
                    Section {
                        Button(role: .destructive) {
                            showDeleteConfirm = true
                        } label: {
                            Label("アプリ内のダウンロード済みモデルを削除 (\(formatBytes(downloader.localManagedBytesOnDisk)))", systemImage: "trash")
                        }
                    }
                }
            }
            .navigationTitle("モデル管理")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("閉じる") {
                        downloader.refreshInventoryStatus()
                        dismiss()
                    }
                }
            }
            .fileImporter(
                isPresented: $showFolderPicker,
                allowedContentTypes: [.folder],
                allowsMultipleSelection: false
            ) { result in
                switch result {
                case .success(let urls):
                    if let first = urls.first {
                        do {
                            try downloader.selectExternalModelFolder(first)
                            folderError = nil
                        } catch {
                            folderError = error.localizedDescription
                        }
                    }
                case .failure(let err):
                    folderError = err.localizedDescription
                }
            }
            .alert("ダウンロード済みデータを削除しますか？", isPresented: $showDeleteConfirm) {
                Button("削除する", role: .destructive) {
                    aiService.unloadModel()
                    downloader.deleteManagedDownloads()
                }
                Button("キャンセル", role: .cancel) {}
            } message: {
                Text("アプリ内に保存されているモデル重みファイルがすべて削除されます。")
            }
        }
    }

    private func formatBytes(_ bytes: Int64) -> String {
        let formatter = ByteCountFormatter()
        formatter.allowedUnits = [.useGB, .useMB]
        formatter.countStyle = .file
        return formatter.string(fromByteCount: bytes)
    }
}
