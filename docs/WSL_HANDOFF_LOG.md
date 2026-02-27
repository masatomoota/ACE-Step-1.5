# WSL 環境引継ぎログ — Audio Dissection Pipeline

> 作成日: 2026-02-27
> 移行元: Windows (`c:\Users\masatomo\_git_repository\ACE-Step-1.5`)
> 移行先: WSL Ubuntu (`/home/masatomo/songwriting_ai/ACE-Step-1.5`)

---

## 1. 実装概要

ACE-Step 1.5 に **Audio Dissection Pipeline** を追加実装した。
音声ファイルを入力として、LLM が解析可能な構造化 JSON に変換する 5 段階パイプライン。

### 新規ファイル

| ファイル | 説明 |
|---------|------|
| `acestep/analyzer.py` | **メインモジュール** — 5段階パイプライン全体 |
| `acestep/audio_analyzer.py` | 初期版の解析モジュール（analyzer.py が後継） |
| `acestep/music_analysis_pipeline.py` | 初期版の統合モジュール（analyzer.py が後継） |
| `docs/audio_analyzer_manual.md` | LLM 向け操作マニュアル |
| `tests/test_analyzer.py` | 単体テストスクリプト |
| `tests/batch_test.py` | バッチテストスクリプト（全ファイル一括テスト） |

### 変更ファイル

| ファイル | 変更内容 |
|---------|---------|
| `acestep/api_server.py` | `POST /v1/analyze_audio` エンドポイント追加（同期/非同期モード） |
| `requirements.txt` | librosa, demucs, openunmix, openai-whisper, pyworld, cffi 追加 |
| `acestep_music_understanding_spec.md` | Audio Dissection Pipeline セクション追加 |

---

## 2. デバッグ結果（Windows 環境）

### テスト対象
`source_audio/masatomo-pops/` 内の 14 MP3 ファイル

### 結果: 10/14 成功（以下の修正を経て）

| # | ファイル | 結果 | キー | テンポ | F0 | セクション | コード | クラック |
|---|---------|------|------|--------|------|-----------|--------|---------|
| 1 | 01 Fantastic Future.mp3 | OK | F# major | 161.5 | 375.4 | 28 | 141 | 9 |
| 2 | 01 ラッポン.mp3 | OK | G# minor | 80.7 | 367.1 | 23 | 136 | 55 |
| 3 | 01_Sparkling.mp3 | OK | E major | 92.3 | 369.7 | 27 | 143 | 61 |
| 4 | 02 恋のレシーバー.mp3 | OK | F# major | 92.3 | 365.0 | 14 | 113 | 18 |
| 5 | 04 かわいい宇宙人.mp3 | OK | F major | 64.6 | 347.8 | 23 | 131 | 47 |
| 6 | 05 エトランゼ?.mp3 | OK | D major | 92.3 | 373.9 | 9 | 137 | 15 |
| 7 | 07 おしえて A to Z.mp3 | OK | F# major | 107.7 | 406.1 | 14 | 134 | 12 |
| 8 | 08 Endless Story.mp3 | OK | G minor | 92.3 | 349.3 | 24 | 120 | 22 |
| 9 | 08 フタリノ/Lover's Day.mp3 | OK | G# major | 129.2 | 382.0 | 28 | 129 | 57 |
| 10 | 10 fancy baby doll.mp3 | OK | E major | 92.3 | 364.1 | 11 | 136 | 9 |
| 11-14 | (残り4ファイル) | **未テスト** | — | — | — | — | — | — |

### 11ファイル目でクラッシュした原因

pyworld の HARVEST が Python 3.14 の C 拡張と非互換で native crash (CxxThrowException) が発生。
このクラッシュが **CUDA ドライバを破損** し、`import torch` 自体がハングする状態になった。
Windows 再起動が必要。

---

## 3. 修正履歴（デバッグで発見・修正した問題）

### 3.1 pyworld native crash → DIO + pYIN フォールバック

**問題**: pyworld.harvest() が特定の音声入力で C 拡張クラッシュ → プロセス全体が死ぬ
**修正**:
- `HARVEST` → `DIO + StoneMask` に変更（より安定）
- 入力音声を正規化（NaN/Inf 除去、ピーク正規化）
- `try/except` で pyworld 全体をラップ
- 失敗時は `librosa.pyin + spectral_flatness` に自動フォールバック

### 3.2 scipy.ndimage ハング → numpy 置換

**問題**: `from scipy.ndimage import uniform_filter1d` が Python 3.14 + scipy 1.17.1 でデッドロック
**修正**: numpy の `np.convolve` ベースの `_uniform_filter1d()` に完全置換。scipy 依存を排除。

### 3.3 librosa.load MP3 ハング → soundfile 優先

**問題**: `librosa.load()` が MP3 ファイルの audioread デコードで無限待機
**修正**: `_prepare_audio()` で `soundfile.read()` を優先使用。失敗時のみ librosa にフォールバック。
出力は常に WAV に変換し、後続処理の librosa.load は WAV のみを扱う。

### 3.4 日本語ファイル名 cp932 エラー

**問題**: Windows コンソールの cp932 エンコーディングで日本語ファイル名が print できない
**修正**: `_safe_filename()` で非 ASCII 文字をアンダースコアに置換。テストスクリプトで UTF-8 buffer 書き込み。

---

## 4. WSL 環境セットアップ手順

### 4.1 依存ライブラリのインストール

```bash
cd /home/masatomo/songwriting_ai/ACE-Step-1.5

# venvが既にある場合はアクティベート
source .venv/bin/activate

# 新規依存のインストール
pip install librosa>=0.11.0
pip install demucs>=4.0.0 openunmix
pip install openai-whisper>=20240930
pip install pyworld>=0.3.4
pip install cffi>=2.0.0
pip install soundfile

# torch (CUDA 12.x)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### 4.2 動作確認テスト

```bash
# 1. 合成音声テスト（GPU不要、外部依存なし）
python tests/test_analyzer.py --no-demucs --whisper tiny

# 2. 実音声テスト（GPU使用）
python tests/test_analyzer.py "path/to/song.mp3" --device cuda --whisper base

# 3. バッチテスト
# source_audio/masatomo-pops/ を配置してから:
python tests/batch_test.py

# 4. JSON出力確認
python tests/test_analyzer.py "path/to/song.mp3" --json > /tmp/test_result.json
python -c "import json; d=json.load(open('/tmp/test_result.json')); print(len(d['sections']), 'sections')"
```

### 4.3 API サーバーテスト

```bash
# サーバー起動
python -m acestep.api_server --host 0.0.0.0 --port 8000

# 同期モードテスト
curl -X POST http://localhost:8000/v1/analyze_audio \
  -F "audio_file=@/path/to/song.mp3" \
  -F "sync=true" \
  -F "whisper_model=tiny"

# 非同期モードテスト
JOB_ID=$(curl -s -X POST http://localhost:8000/v1/analyze_audio \
  -F "audio_file=@/path/to/song.mp3" | jq -r '.data.job_id')
curl http://localhost:8000/v1/analyze_audio/$JOB_ID
```

---

## 5. WSL 再テスト結果（2026-02-27 完了）

- [x] 全 14 ファイルのバッチテスト完走 → **14/14 成功**（187.8秒、平均13.4秒/曲）
- [x] pyworld DIO が Linux 環境で安定動作 → **全14ファイルで安定動作**（pYIN fallback不要）
- [x] demucs GPU 推論が正常動作 → **RTX 4090 で全ファイル正常分離**（~6秒/曲）
- [x] Whisper base で出力品質確認 → **日本語歌詞を正しく検出・文字起こし**
- [x] API サーバー経由の同期・非同期テスト → **両モード成功**
- [x] JSON 出力の妥当性検証 → **コード進行、歌詞、F0 すべて妥当な範囲**
- [ ] GitHub へのコミット＆プッシュ

### 5.1 追加修正（WSL / API サーバー併用対応）

| 修正 | 理由 |
|------|------|
| demucs: `model.to(torch.float32)` 強制 | nano-vllm が default dtype を bfloat16 に変更するため |
| Whisper: `whisper_device="cpu"` デフォルト | nano-vllm の CUDA graph と Whisper の multinomial が衝突 |
| Whisper: `torch.set_default_dtype(float32)` でロード | bfloat16 環境で LayerNorm weight が bfloat16 になる問題回避 |
| `run_analysis()` に `whisper_device` パラメータ追加 | API/スタンドアロンで切替可能に |

---

## 6. 既知の注意点

| 項目 | 詳細 |
|------|------|
| Python バージョン | Windows は 3.14（新しすぎて互換性問題多数）。WSL 側は 3.10-3.12 推奨 |
| GPU メモリ | demucs htdemucs_ft は ~3GB VRAM 必要。Whisper large は ~10GB |
| pyworld 安定性 | DIO に変更済だが、Linux 環境では HARVEST が安定する可能性あり |
| scipy | Python 3.14 でハングする問題は numpy 置換で回避済。Linux では問題ない可能性あり |
| 一時ファイル | `job.cleanup()` を必ず呼ぶこと。呼ばないと `/tmp/ace_analyze_*` が残る |

---

## 7. ファイル構成（analyzer.py の関数一覧）

```
analyzer.py
├── _uniform_filter1d()        # scipy.ndimage 代替
├── _get_torch/whisper/pyworld()  # 遅延ロード
├── _build_chord_templates()    # 84コードテンプレート生成
├── AnalysisJob (dataclass)     # ジョブ状態管理 + cleanup
├── _safe_filename()            # 非ASCII→アンダースコア
├── _prepare_audio()            # 2分トリム + WAV変換 (soundfile優先)
├── _separate_demucs()          # HTDemucs FT 音源分離 (GPU)
├── _separate_hpss_fallback()   # HPSS フォールバック (CPU)
├── _analyze_accompaniment()    # コード進行 + RMS + キー推定
├── _transcribe_vocals()        # Whisper 文字起こし
├── _pyworld_analysis()         # DIO + StoneMask + CheapTrick + D4C
├── _pyin_fallback()            # pYIN + spectral flatness
├── _analyze_vocal_emotion()    # ボーカル感情解析（pyworld/pYIN 自動選択）
├── _merge_to_sections()        # セクション統合
└── run_analysis()              # パブリック API
```

---

*このログは Windows → WSL 移行時の参照資料として作成。*
