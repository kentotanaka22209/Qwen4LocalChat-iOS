import SwiftUI

@main
struct Qwen4LocalChatApp: App {
    @StateObject private var downloader = HuggingFaceDownloader()
    @StateObject private var aiService = LocalAIService()

    var body: some Scene {
        WindowGroup {
            RootSplitView()
                .environmentObject(downloader)
                .environmentObject(aiService)
        }
    }
}
