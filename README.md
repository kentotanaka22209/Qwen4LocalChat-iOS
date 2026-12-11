# Qwen4-35B-A3B Local Chat for iOS & iPadOS (`LookAtMyQuantQwen4`)

[**`shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB`**](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB)（`qwen4-packed-1-split`: **ピーク RAM 3.5 GB + フラッシュオフロード**）を **iPhone / iPad（iOS 18+ / iPadOS 18+）** 上で完全オフライン動作させるネイティブ Swift + Metal (`mlx-swift`) 推論エンジン **`LookAtMyQuantQwen4`** と、ユニバーサル SwiftUI チャットアプリ **`Qwen4LocalChat`** です。

---

## 主な特徴

1. **`LookAtMyQuantQwen4` Swift / Metal ランタイム (`Sources/LookAtMyQuantQwen4`)**
   - `qwen4-packed-1-split` 完全対応（全 40 層ハイブリッド GatedDeltaNet 30 層 + Full Attention & QSA Sparse Indexer 10 層 + HyperConnections + 256 エキスパート MoE）。
   - カスタム Half-Warp Metal カーネル：Trellis (`rtr1`〜`rtr4`)、Lloyd-Max (`lm4`, `lm5`, `lm6`, `lm8`)、`nvfp4r`、Sylvester/Paley Randomized Hadamard 変換、および 3-launch 融合 GatedDeltaNet レジスタ再帰カーネル。
   - **省 RAM フラッシュストリーミング**:
     - ホット重み（約 2.90 GB）のみ RAM に常駐。
     - コールドエキスパート（`layer_00_cold.bin`〜`layer_39_cold.bin`）は `F_NOCACHE` 付き `pread` + 256 MB LRU キャッシュで OS ファイルキャッシュ肥大化を防止。
     - Layer-2 100M n-gram テーブル（`ple_ngram_index.bin` `mmap` + `ple_ngram.bin` 並列 `pread`）と `embed_packed.safetensors` `mmap` により Dirty RAM 消費を最小化。
   - **即時切り替え可能な Dual Router (`stock` / `fast`)**:
     - `stock`（デフォルト・総合精度 **85.17%**）と `fast`（コールドフラッシュ読込量 **59.3 MB/tok**、I/O 2.4 倍削減）を再ロードなしで即時切替。
   - **オプション 4-Bit 投機的ドラフター (`Qwen4-35B-A3B-LookAtMyQuant-drafter`, +51.9 MB)** 対応。

2. **iOS / iPadOS ユニバーサルチャットアプリ (`Qwen4LocalChat`)**
   - iPad 2 カラム `NavigationSplitView` / iPhone スタック UI 自動適応。
   - `<think>...</think>` 思考プロセスのリアルタイム折りたたみ表示（Reasoning Effort: `Off` / `Low` / `High` / `X-High`）。
   - **2 系統のモデル読み込み**:
     1. **アプリ内レジューム対応ダウンローダー**: Hugging Face から HTTP `Range` 再開対応で直接ダウンロード（iCloud バックアップ自動除外）。
     2. **「ファイル」アプリ / 外付け USB-C SSD / Finder USB 転送**: 事前ダウンロードしたフォルダを直接マウント可能（外付け USB-C SSD からの直接ストリーミングにも対応）。
   - リアルタイムテレメトリ表示（`tok/s`、物理メモリフットプリント `GB`、Flash `MB/tok`、LRU ヒット率、サーマル状態）および iOS メモリ警告時の自動キャッシュ解放。

---

## 対応デバイス要件

- **OS**: iOS 18.0 以上 / iPadOS 18.0 以上（Apple Silicon / A17 Pro / A18 / A19 / M1〜M5 以降）
- **物理メモリ (RAM)**: **8 GB 以上**（ピーク約 3.5 GB、`com.apple.developer.kernel.increased-memory-limit` エンタイトルメント組込済み）
- **空きストレージ**: モデル本体約 **18.6 GB**（または USB-C 外付け SSD に配置して「ファイル」アプリからフォルダ指定）

---

## `.ipa` ファイルのダウンロードとインストール方法

GitHub Actions によって自動ビルドされた **`Qwen4LocalChat-unsigned.ipa`** は以下から取得できます：

- 本リポジトリの **[Releases](../../releases)** ページ（`Qwen4LocalChat-unsigned.ipa`）
- または **[Actions](../../actions)** タブの各ビルド実行ページ下部 **Artifacts**（`Qwen4LocalChat-iOS-iPadOS-IPA`）

### サイドロード手順
1. **SideStore / AltStore / Sideloadly / Feather** 等で `Qwen4LocalChat-unsigned.ipa` を署名・インストールしてください（`increased-memory-limit` エンタイトルメントがバイナリに埋め込まれているため、サイドロード時にそのまま維持してください）。
2. アプリを起動すると「モデル管理」シートが開きます。
   - **Wi-Fi で端末に直接落とす場合**: 「Hugging Face から直接ダウンロード」をタップ（途中停止・再開可能）。
   - **PC/Mac から高速転送する場合**: Hugging Face から `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB` をダウンロードし、Finder の「ファイル共有」で `Qwen4 Local` にドラッグ＆ドロップするか、外付け USB-C SSD / 「この iPhone/iPad 内」に置いて「『ファイル』アプリからフォルダを選択」で指定してください。
3. 「ローカル AI を起動する」をタップすると 40 層がロードされ、完全オフラインでチャットできます。

---

## ローカルでのビルド & テスト (macOS)

```bash
# Swift Package 単体テスト実行 (macOS Metal / CPU)
xcodebuild test -scheme LookAtMyQuantQwen4-Package -destination 'platform=macOS'

# macOS CLI ランナーで推論実行
swift run -c release lamq-qwen4-swift /path/to/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB \
  -p "What is 17 times 23? Show the steps." --router-mode stock

# Xcode プロジェクト生成 & iOS ビルド
brew install xcodegen
xcodegen generate
open Qwen4LocalChat.xcodeproj
```
