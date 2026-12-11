import LookAtMyQuantQwen4
import SwiftUI

struct RootSplitView: View {
    @EnvironmentObject private var downloader: HuggingFaceDownloader
    @EnvironmentObject private var aiService: LocalAIService

    @State private var columnVisibility: NavigationSplitViewVisibility = .automatic
    @State private var showModelSheet = false
    @State private var showSettingsSheet = false

    var body: some View {
        NavigationSplitView(columnVisibility: $columnVisibility) {
            sidebarContent
                .navigationTitle("Qwen4 Local")
        } detail: {
            ChatDetailView(
                onOpenModelManager: { showModelSheet = true },
                onOpenSettings: { showSettingsSheet = true }
            )
        }
        .sheet(isPresented: $showModelSheet) {
            ModelManagerSheet()
                .environmentObject(downloader)
                .environmentObject(aiService)
        }
        .sheet(isPresented: $showSettingsSheet) {
            SettingsSheet()
                .environmentObject(downloader)
                .environmentObject(aiService)
        }
        .onAppear {
            downloader.refreshInventoryStatus()
            if !downloader.isModelReady {
                showModelSheet = true
            }
        }
    }

    private var sidebarContent: some View {
        List(selection: $aiService.selectedSessionId) {
            Section("ローカルエンジン状態") {
                engineStatusCard
            }

            Section {
                ForEach(aiService.sessions) { session in
                    VStack(alignment: .leading, spacing: 4) {
                        Text(session.title)
                            .font(.subheadline.weight(.medium))
                            .lineLimit(1)
                        Text(session.updatedAt, style: .relative)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    .tag(session.id)
                    .swipeActions(edge: .trailing) {
                        Button(role: .destructive) {
                            aiService.deleteSession(session.id)
                        } label: {
                            Label("削除", systemImage: "trash")
                        }
                    }
                }
            } header: {
                HStack {
                    Text("チャット履歴")
                    Spacer()
                    Button {
                        aiService.createNewSession()
                    } label: {
                        Image(systemName: "square.and.pencil")
                    }
                }
            }
        }
        .toolbar {
            ToolbarItemGroup(placement: .bottomBar) {
                Button {
                    showModelSheet = true
                } label: {
                    Label("モデル管理", systemImage: "arrow.down.circle")
                }
                Spacer()
                Button {
                    showSettingsSheet = true
                } label: {
                    Label("推論設定", systemImage: "slider.horizontal.3")
                }
            }
        }
    }

    private var engineStatusCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Circle()
                    .fill(statusIndicatorColor)
                    .frame(width: 9, height: 9)
                Text(statusTitle)
                    .font(.footnote.weight(.semibold))
                Spacer()
                Text(String(format: "RAM %.2f GB", aiService.liveMemoryGB))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }

            if case .loading(let pct, let msg) = aiService.status {
                ProgressView(value: pct)
                Text(msg)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            } else if !aiService.isLoaded {
                if downloader.isModelReady {
                    Button {
                        aiService.loadModel(
                            from: downloader.activeModelDirectory,
                            drafterDirectory: downloader.isDrafterReady ? downloader.managedDrafterDirectory : nil
                        )
                    } label: {
                        Label("モデルをメモリにロード (3.5 GB)", systemImage: "bolt.fill")
                            .font(.xsOrFootnote)
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                } else {
                    Button {
                        showModelSheet = true
                    } label: {
                        Label("モデルをダウンロード / 指定", systemImage: "icloud.and.arrow.down")
                            .font(.xsOrFootnote)
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                }
            } else {
                HStack(spacing: 8) {
                    Text("Router: \(aiService.settings.routerMode.rawValue.uppercased())")
                        .font(.caption2.weight(.semibold))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.accentColor.opacity(0.16), in: Capsule())

                    Text("KV: \(aiService.settings.kvMode.rawValue.uppercased())")
                        .font(.caption2)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.secondary.opacity(0.15), in: Capsule())

                    Spacer()

                    Button("解放", role: .destructive) {
                        aiService.unloadModel()
                    }
                    .font(.caption2)
                    .disabled(aiService.isBusy)
                }
            }
        }
        .padding(.vertical, 4)
    }

    private var statusIndicatorColor: Color {
        switch aiService.status {
        case .ready: return .green
        case .loading, .prefilling, .generating: return .orange
        case .error: return .red
        case .unloaded: return downloader.isModelReady ? .yellow : .gray
        }
    }

    private var statusTitle: String {
        switch aiService.status {
        case .unloaded:
            return downloader.isModelReady ? "スタンバイ (未ロード)" : "モデル未取得"
        case .loading(let pct, _):
            return String(format: "ロード中 (%.0f%%)", pct * 100)
        case .ready:
            return "Qwen4-35B-A3B 準備完了"
        case .prefilling(let done, let total):
            return "プロンプト解析中 (\(done)/\(total))"
        case .generating:
            return String(format: "生成中 (%.1f tok/s)", aiService.liveDecodeTPS)
        case .error:
            return "エラー発生"
        }
    }
}

private extension Font {
    static var xsOrFootnote: Font { .footnote.weight(.medium) }
}
