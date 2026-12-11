import LookAtMyQuantQwen4
import SwiftUI

struct SettingsSheet: View {
    @EnvironmentObject private var downloader: HuggingFaceDownloader
    @EnvironmentObject private var aiService: LocalAIService
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Picker("Router モード", selection: $aiService.settings.routerMode) {
                        ForEach(Qwen4RouterMode.allCases) { mode in
                            Text(mode.displayName).tag(mode)
                        }
                    }
                    .onChange(of: aiService.settings.routerMode) { _, _ in
                        aiService.applyLiveRuntimeSettings()
                    }

                    Picker("思考モード (Reasoning)", selection: $aiService.settings.reasoningEffort) {
                        ForEach(Qwen4ReasoningEffort.allCases) { eff in
                            Text(eff.displayName).tag(eff)
                        }
                    }
                } header: {
                    Text("Qwen4 ルーティング & 思考設定")
                } footer: {
                    Text("Stock は最高精度 (85.17%)、Fast はコールドフラッシュ読み込み量を 141 MB/tok → 59.3 MB/tok (2.4倍削減) に抑えて高速化します。推論中いつでも即時切り替え可能です。")
                }

                Section {
                    Picker("KV キャッシュ精度", selection: $aiService.settings.kvMode) {
                        ForEach(Qwen4KVMode.allCases) { kv in
                            Text(kv.displayName).tag(kv)
                        }
                    }

                    Picker("Cold Expert LRU キャッシュ", selection: $aiService.settings.coldCacheMB) {
                        Text("128 MB (8GB 端末・省RAM)").tag(128)
                        Text("256 MB (標準推奨)").tag(256)
                        Text("512 MB (12GB/16GB iPad Pro 向け)").tag(512)
                    }

                    Picker("PLE N-Gram ホットバケット RAM 固定", selection: $aiService.settings.pleRamMB) {
                        Text("0 MB (ゼロ RAM ストリーミング)").tag(0.0)
                        Text("64 MB (頻出 n-gram 高速化)").tag(64.0)
                        Text("128 MB (12GB+ 端末向け)").tag(128.0)
                    }

                    Toggle("4-Bit 投機的ドラフター (Temperature=0 時)", isOn: $aiService.settings.useSpeculativeDrafter)
                        .disabled(!downloader.isDrafterReady)
                } header: {
                    Text("メモリ & Apple Silicon Metal 最適化")
                } footer: {
                    Text("8 GB メモリの iPhone / iPad では Q8_0 または Q4_0 KV キャッシュ + 256 MB LRU でピーク約 3.5 GB に収まります。")
                }

                Section("サンプリング設定") {
                    VStack(alignment: .leading) {
                        HStack {
                            Text("Temperature")
                            Spacer()
                            Text(aiService.settings.temperature <= 0.01 ? "0.00 (Greedy)" : String(format: "%.2f", aiService.settings.temperature))
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                        }
                        Slider(value: $aiService.settings.temperature, in: 0.0 ... 1.5, step: 0.05)
                    }

                    VStack(alignment: .leading) {
                        HStack {
                            Text("Top-P")
                            Spacer()
                            Text(String(format: "%.2f", aiService.settings.topP))
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                        }
                        Slider(value: $aiService.settings.topP, in: 0.1 ... 1.0, step: 0.05)
                    }

                    Stepper("Top-K: \(aiService.settings.topK)", value: $aiService.settings.topK, in: 0 ... 100, step: 5)
                    Stepper("最大生成トークン数: \(aiService.settings.maxTokens)", value: $aiService.settings.maxTokens, in: 128 ... 4096, step: 128)
                }

                Section("カスタムシステムプロンプト (任意)") {
                    TextField("例: 日本語で簡潔かつ丁寧に回答してください。", text: $aiService.settings.systemPrompt, axis: .vertical)
                        .lineLimit(3 ... 6)
                }

                Section("ハードウェアテレメトリ") {
                    LabeledContent("端末物理 RAM", value: String(format: "%.1f GB", Qwen4MemoryInfo.totalPhysicalMemoryGB))
                    LabeledContent("現在のフットプリント", value: String(format: "%.2f GB", aiService.liveMemoryGB))
                    LabeledContent("ピークフットプリント", value: String(format: "%.2f GB", aiService.peakMemoryGB))
                    LabeledContent("サーマル状態", value: aiService.thermalState)
                }
            }
            .navigationTitle("推論設定")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("完了") {
                        aiService.applyLiveRuntimeSettings()
                        dismiss()
                    }
                }
            }
        }
    }
}
