import LookAtMyQuantQwen4
import SwiftUI
import UIKit

struct ChatDetailView: View {
    @EnvironmentObject private var downloader: HuggingFaceDownloader
    @EnvironmentObject private var aiService: LocalAIService

    let onOpenModelManager: () -> Void
    let onOpenSettings: () -> Void

    @State private var inputText: String = ""
    @FocusState private var isInputFocused: Bool

    var body: some View {
        VStack(spacing: 0) {
            telemetryHeaderBar
            Divider()
            messagesScrollArea
            Divider()
            composerBar
        }
        .navigationTitle(aiService.currentSession?.title ?? "Qwen4-35B-A3B")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItemGroup(placement: .topBarTrailing) {
                Menu {
                    Picker("Router Mode", selection: $aiService.settings.routerMode) {
                        ForEach(Qwen4RouterMode.allCases) { mode in
                            Text(mode.displayName).tag(mode)
                        }
                    }
                    Picker("思考モード (Thinking)", selection: $aiService.settings.reasoningEffort) {
                        ForEach(Qwen4ReasoningEffort.allCases) { eff in
                            Text(eff.displayName).tag(eff)
                        }
                    }
                    Divider()
                    Button {
                        aiService.createNewSession()
                    } label: {
                        Label("新規チャット", systemImage: "plus.bubble")
                    }
                    Button(role: .destructive) {
                        aiService.clearCurrentSession()
                    } label: {
                        Label("会話をクリア", systemImage: "trash")
                    }
                } label: {
                    Image(systemName: "cpu")
                }
                .onChange(of: aiService.settings.routerMode) { _, _ in
                    aiService.applyLiveRuntimeSettings()
                }

                Button(action: onOpenModelManager) {
                    Image(systemName: downloader.isModelReady ? "externaldrive.fill.badge.checkmark" : "icloud.and.arrow.down")
                }

                Button(action: onOpenSettings) {
                    Image(systemName: "gearshape")
                }
            }
        }
    }

    // MARK: - Live Telemetry Strip

    private var telemetryHeaderBar: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 12) {
                Label(
                    aiService.settings.routerMode == .stock ? "Stock Router (85.2%)" : "Fast Router (省Flash I/O)",
                    systemImage: aiService.settings.routerMode == .stock ? "sparkles" : "hare.fill"
                )
                .foregroundStyle(aiService.settings.routerMode == .stock ? .cyan : .green)

                Label(
                    "思考: \(aiService.settings.reasoningEffort.rawValue.uppercased())",
                    systemImage: "brain.head.profile"
                )
                .foregroundStyle(aiService.settings.reasoningEffort.isThinkingEnabled ? .purple : .secondary)

                Label(
                    String(format: "RAM %.2f / %.1f GB", aiService.liveMemoryGB, Qwen4MemoryInfo.totalPhysicalMemoryGB),
                    systemImage: "memorychip"
                )

                if aiService.liveDecodeTPS > 0 {
                    Label(
                        String(format: "%.1f tok/s", aiService.liveDecodeTPS),
                        systemImage: "speedometer"
                    )
                }

                if aiService.coldCacheHitRate > 0 {
                    Label(
                        String(format: "LRU Hit %.0f%%", aiService.coldCacheHitRate * 100),
                        systemImage: "internaldrive"
                    )
                }
            }
            .font(.caption2.monospacedDigit())
            .padding(.horizontal, 14)
            .padding(.vertical, 7)
        }
        .background(.ultraThinMaterial)
    }

    // MARK: - Messages List

    private var messagesScrollArea: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(spacing: 16) {
                    if !aiService.isLoaded {
                        modelOnboardingBanner
                    } else if (aiService.currentSession?.messages ?? []).isEmpty {
                        emptyConversationSuggestions
                    }

                    ForEach(aiService.currentSession?.messages ?? []) { message in
                        MessageBubbleView(message: message)
                            .id(message.id)
                    }
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 16)
            }
            .scrollDismissesKeyboard(.interactively)
            .onChange(of: aiService.currentSession?.messages.last?.content) { _, _ in
                if let lastId = aiService.currentSession?.messages.last?.id {
                    proxy.scrollTo(lastId, anchor: .bottom)
                }
            }
            .onChange(of: aiService.currentSession?.messages.last?.thinking) { _, _ in
                if let lastId = aiService.currentSession?.messages.last?.id {
                    proxy.scrollTo(lastId, anchor: .bottom)
                }
            }
        }
    }

    private var modelOnboardingBanner: some View {
        VStack(spacing: 14) {
            Image(systemName: "sparkles.rectangle.stack.fill")
                .font(.system(size: 40))
                .foregroundStyle(.tint)

            Text("Qwen4-35B-A3B (3.5 GB RAM + 10.6 GB Flash Split)")
                .font(.headline)
                .multilineTextAlignment(.center)

            Text("35B パラメータ（活性 3B MoE）モデルを完全オフラインで iPhone / iPad 上で実行します。ホット重み約 2.9 GB を RAM に常駐させ、コールドエキスパートと 100M n-gram テーブルを NVMe フラッシュから高速ストリーミングします。")
                .font(.footnote)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)

            if case .loading(let pct, let msg) = aiService.status {
                VStack(spacing: 6) {
                    ProgressView(value: pct)
                    Text(msg)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .padding(.top, 4)
            } else if case .error(let errMsg) = aiService.status {
                Text(errMsg)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .multilineTextAlignment(.center)
                HStack(spacing: 12) {
                    Button("モデル管理を開く", action: onOpenModelManager)
                        .buttonStyle(.bordered)
                    if downloader.isModelReady {
                        Button("再ロード") {
                            aiService.loadModel(
                                from: downloader.activeModelDirectory,
                                drafterDirectory: downloader.isDrafterReady ? downloader.managedDrafterDirectory : nil
                            )
                        }
                        .buttonStyle(.borderedProminent)
                    }
                }
            } else if downloader.isModelReady {
                Button {
                    aiService.loadModel(
                        from: downloader.activeModelDirectory,
                        drafterDirectory: downloader.isDrafterReady ? downloader.managedDrafterDirectory : nil
                    )
                } label: {
                    Label("ローカル AI を起動する", systemImage: "power")
                        .font(.subheadline.weight(.semibold))
                        .padding(.horizontal, 12)
                        .padding(.vertical, 4)
                }
                .buttonStyle(.borderedProminent)
            } else {
                Button(action: onOpenModelManager) {
                    Label("モデルをダウンロード / フォルダ選択", systemImage: "arrow.down.doc.fill")
                        .font(.subheadline.weight(.semibold))
                        .padding(.horizontal, 12)
                        .padding(.vertical, 4)
                }
                .buttonStyle(.borderedProminent)
            }
        }
        .padding(20)
        .frame(maxWidth: 560)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        .padding(.top, 20)
    }

    private var emptyConversationSuggestions: some View {
        VStack(spacing: 12) {
            Text("ローカル推論準備完了 — サンプル質問")
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(.secondary)

            let samples = [
                "17 × 23 を途中式つきで計算して。",
                "量子コンピュータの仕組みを中学生にもわかるように説明して。",
                "SwiftUI で美しいカード UI を作るサンプルコードを書いて。",
                "3x + 4y = 31 と 5x - 2y = 17 の連立方程式を解いて。",
            ]

            ForEach(samples, id: \.self) { sample in
                Button {
                    aiService.sendMessage(sample)
                } label: {
                    HStack {
                        Text(sample)
                            .font(.footnote)
                            .multilineTextAlignment(.leading)
                        Spacer()
                        Image(systemName: "arrow.up.circle.fill")
                            .foregroundStyle(.tint)
                    }
                    .padding(12)
                    .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
                }
                .buttonStyle(.plain)
            }
        }
        .frame(maxWidth: 540)
        .padding(.top, 18)
    }

    // MARK: - Message Composer

    private var composerBar: some View {
        VStack(spacing: 6) {
            if case .prefilling(let done, let total) = aiService.status {
                HStack(spacing: 8) {
                    ProgressView()
                        .controlSize(.small)
                    Text("プロンプト処理中 (\(done) / \(total) tokens)...")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                }
                .padding(.horizontal, 16)
                .padding(.top, 6)
            }

            HStack(alignment: .bottom, spacing: 10) {
                TextField("メッセージを入力 (完全オフライン推論)...", text: $inputText, axis: .vertical)
                    .lineLimit(1 ... 6)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 9)
                    .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
                    .focused($isInputFocused)
                    .disabled(!aiService.isLoaded)

                if aiService.status == .generating || isPrefilling {
                    Button {
                        aiService.stopGeneration()
                    } label: {
                        Image(systemName: "stop.circle.fill")
                            .font(.system(size: 32))
                            .foregroundStyle(.red)
                    }
                } else {
                    Button {
                        submitCurrentInput()
                    } label: {
                        Image(systemName: "arrow.up.circle.fill")
                            .font(.system(size: 32))
                            .foregroundStyle(canSend ? Color.accentColor : Color.gray.opacity(0.4))
                    }
                    .disabled(!canSend)
                    .keyboardShortcut(.return, modifiers: [.command])
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
        }
        .background(.bar)
    }

    private var isPrefilling: Bool {
        if case .prefilling = aiService.status { return true }
        return false
    }

    private var canSend: Bool {
        aiService.isLoaded && !aiService.isBusy && !inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private func submitCurrentInput() {
        let msg = inputText
        inputText = ""
        aiService.sendMessage(msg)
    }
}

// MARK: - Individual Chat Message Bubble with Collapsible `<think>` Card

private struct MessageBubbleView: View {
    let message: ChatMessage
    @State private var isThinkingExpanded: Bool = false

    var body: some View {
        HStack(alignment: .top) {
            if message.role == .user {
                Spacer(minLength: 44)
                userBubble
            } else {
                assistantBubble
                Spacer(minLength: 24)
            }
        }
    }

    private var userBubble: some View {
        Text(message.content)
            .font(.body)
            .foregroundStyle(.white)
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .background(Color.accentColor, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
            .textSelection(.enabled)
    }

    private var assistantBubble: some View {
        VStack(alignment: .leading, spacing: 8) {
            if !message.thinking.isEmpty || (message.isStreaming && message.content.isEmpty) {
                if !message.thinking.isEmpty {
                    DisclosureGroup(isExpanded: $isThinkingExpanded) {
                        Text(message.thinking)
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.top, 6)
                            .textSelection(.enabled)
                    } label: {
                        HStack(spacing: 6) {
                            if message.isStreaming && message.content.isEmpty {
                                ProgressView()
                                    .controlSize(.mini)
                            } else {
                                Image(systemName: "brain")
                            }
                            Text(message.isStreaming && message.content.isEmpty ? "思考中..." : "思考プロセスを表示")
                                .font(.caption.weight(.semibold))
                        }
                        .foregroundStyle(.purple)
                    }
                    .padding(10)
                    .background(Color.purple.opacity(0.08), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                }
            }

            if !message.content.isEmpty {
                Text(attributedOrPlain(message.content))
                    .font(.body)
                    .textSelection(.enabled)
            } else if message.isStreaming && message.thinking.isEmpty {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text("応答を生成中...")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }

            HStack(spacing: 10) {
                if let tps = message.tokensPerSecond, tps > 0 {
                    Text(String(format: "%.1f tok/s", tps))
                }
                if let gen = message.generatedTokens, gen > 0 {
                    Text("\(gen) tok")
                }
                if let flash = message.flashMBPerToken, flash > 0 {
                    Text(String(format: "Flash %.0f MB/tok", flash))
                }
                if let rm = message.routerModeUsed {
                    Text(rm.uppercased())
                }

                Spacer()

                if !message.content.isEmpty {
                    Button {
                        UIPasteboard.general.string = message.content
                    } label: {
                        Image(systemName: "doc.on.doc")
                    }
                }
            }
            .font(.caption2.monospacedDigit())
            .foregroundStyle(.secondary)
        }
        .padding(14)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    private func attributedOrPlain(_ raw: String) -> AttributedString {
        if let attr = try? AttributedString(
            markdown: raw,
            options: AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        ) {
            return attr
        }
        return AttributedString(raw)
    }
}
