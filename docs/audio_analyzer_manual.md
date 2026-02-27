# ACE-Step 1.5 Audio Analyzer — LLM 向け操作マニュアル

> **Version 1.1** — 2026-02-27 — WSL/Linux 完全対応版
>
> **目的**: LLM（o3, Claude, Gemini 等）が ACE-Step 1.5 の **Audio Dissection Pipeline** を
> 正しく呼び出し、返却される JSON を完全に理解するためのリファレンスマニュアル。

---

## 1. 概要

Audio Dissection Pipeline (`acestep/analyzer.py`) は、音声ファイルを入力として受け取り、
以下の 5 段階の解析を経て **セクション単位の構造化 JSON** を返却する。

```
音声ファイル → [前処理] → [音源分離] → [伴奏解析] → [歌詞同期] → [ボーカル感情解析] → JSON
```

| Stage | 処理 | 使用技術 |
|-------|------|----------|
| 0 | 前処理（2分トリム + 安全ファイル名 + WAV変換） | soundfile / librosa |
| 1 | 音源分離（ボーカル / 伴奏） | demucs htdemucs_ft (GPU) / HPSS (CPU) |
| 2 | 伴奏解析（コード進行 + ダイナミクス + キー推定） | librosa Chroma CQT + Krumhansl-Schmuckler |
| 3 | 歌詞同期（文字起こし + 単語タイムスタンプ） | OpenAI Whisper |
| 4 | ボーカル感情解析（F0 + 非周期成分 + 息成分） | pyworld DIO+StoneMask / pYIN fallback |
| 5 | JSON統合（セクション単位タイムライン） | numpy |

---

## 2. API エンドポイント

### 2.1 同期モード（sync=true）

```http
POST /v1/analyze_audio
Content-Type: multipart/form-data

audio_file: <バイナリ>
whisper_model: base        # tiny / base / small / medium / large
whisper_device: cpu        # cpu (推奨) / cuda  ※nano-vllm併用時はcpu必須
use_demucs: true           # false = HPSS fallback
device: auto               # auto / cuda / cpu (demucs用)
sync: true
```

レスポンス: 解析完了後に直接 JSON を返却（処理時間: 15-50秒/曲 GPU時）。

### 2.2 非同期モード（sync=false, デフォルト）

```http
POST /v1/analyze_audio
Content-Type: multipart/form-data

audio_file: <バイナリ>
sync: false
```

レスポンス:
```json
{"status": "ok", "data": {"job_id": "abc123", "status": "running"}}
```

ポーリング:
```http
GET /v1/analyze_audio/{job_id}
```

### 2.3 ローカルファイルパス指定

```http
POST /v1/analyze_audio
Content-Type: application/json

{"audio_path": "/home/user/song.mp3", "sync": true}
```

---

## 3. Python API

```python
from acestep.analyzer import run_analysis

job = run_analysis(
    "path/to/song.mp3",
    device="cuda",           # "auto", "cuda", "cpu" (demucs用)
    whisper_model="base",    # "tiny", "base", "small", "medium", "large"
    whisper_device="cpu",    # "cpu" (推奨) / "cuda" (API server併用時はcpu必須)
    use_demucs=True,         # False = HPSS fallback (no GPU required)
)

if job.error:
    print(f"Error: {job.error}")
else:
    result = job.result      # 構造化 JSON dict
    print(result["global"]["estimated_key"])
    for section in result["sections"]:
        print(section["lyrics"], section["chords_playing"])

job.cleanup()  # 一時ファイル削除（必須）
```

---

## 4. 出力 JSON スキーマ

### 4.1 トップレベル

```json
{
  "job_id": "e2be17f19097",
  "source_file": "01 Fantastic Future.mp3",
  "analysis_duration_sec": 36.54,
  "global": { ... },
  "full_lyrics": "なりたい きみなりたい ...",
  "sections": [ ... ],
  "raw": { ... }
}
```

### 4.2 global（グローバルメタデータ）

| フィールド | 型 | 説明 | 例 |
|-----------|------|------|-----|
| `estimated_key` | string | 推定キー（Krumhansl-Schmuckler） | `"F# major"` |
| `estimated_tempo_bpm` | float | 推定 BPM | `161.5` |
| `detected_language` | string | 検出言語 (Whisper) | `"ja"` |
| `vocal_median_f0_hz` | float | ボーカル F0 中央値 (Hz) | `375.39` |
| `vocal_mean_f0_hz` | float | ボーカル F0 平均値 (Hz) | `380.12` |
| `vocal_jitter_percent` | float | ジッター（F0の揺らぎ度合い）% | `1.39` |

### 4.3 sections（セクション配列 — LLM の主要データソース）

各セクションは Whisper が検出した 1 フレーズに対応する。

```json
{
  "section_id": 0,
  "start": 0.0,
  "end": 3.2,
  "lyrics": "なりたい きみなりたい",
  "words": [
    {"word": "なりたい", "start": 0.0, "end": 0.8},
    {"word": "きみなりたい", "start": 0.9, "end": 2.1}
  ],
  "chords_playing": [
    {"chord": "Gm7", "start": 0.4, "end": 0.7},
    {"chord": "G#m7", "start": 0.7, "end": 1.5},
    {"chord": "A#m7", "start": 1.7, "end": 2.9}
  ],
  "dynamics_db": [
    {"time": 0.0, "rms_db": -15.2},
    {"time": 1.0, "rms_db": -12.8}
  ],
  "vocal": {
    "avg_f0_hz": 295.0,
    "avg_breathiness": 0.939,
    "voice_cracks": [
      {"time": 2.5, "cents_jump": 302}
    ],
    "high_breathiness_regions": [
      {"start": 1.2, "end": 1.8, "avg_breathiness": 0.72}
    ],
    "frames": [
      {"time": 0.0, "f0_hz": 280.5, "voiced": true, "aperiodicity": 0.12, "breathiness": 0.95}
    ]
  }
}
```

### 4.4 フィールド解説

| フィールド | 意味 | LLM 解釈ガイド |
|-----------|------|---------------|
| `lyrics` | その区間の歌詞テキスト | 歌詞の感情・内容分析に使用 |
| `words` | 単語ごとのタイムスタンプ | 特定の単語がどのコードの上で歌われたかを特定可能 |
| `chords_playing` | その区間で鳴っているコード | 和声の緊張/解放を読み取る。m7=メランコリック、7=ブルージー等 |
| `dynamics_db` | RMS エネルギー (dB) | -30dB以下=静寂、-10dB以上=フォルテ |
| `avg_f0_hz` | 平均ピッチ | 高い(>400Hz)=力強い/叫び、低い(<200Hz)=囁き/語り |
| `avg_breathiness` | 平均息成分比 | 0.0=クリア、>0.6=息漏れ/囁き、>0.8=強い息成分 |
| `voice_cracks` | ボイスクラック（声の裏返り） | cents_jump>300 は明確な声の裏返り。感情の高まりを示す |
| `high_breathiness_regions` | 息成分の高い区間 | 感情的なウィスパー、疲労、意図的な表現技法を示す |
| `aperiodicity` | 非周期成分 | 高い値=かすれ声/ノイジー、低い値=クリアな発声 |
| `jitter_percent` | F0 の cycle-to-cycle 変動 | >2%=不安定な声（感情的/疲労）、<1%=安定した発声 |

### 4.5 raw（生データ）

`sections` を構成する元データ。フレーム単位の詳細分析や独自のセグメンテーションが必要な場合に使用。

- `chord_progression`: 全コード進行（30ms単位）
- `dynamics`: 全ダイナミクスデータ
- `lyrics_segments`: Whisper の全セグメント
- `vocal_emotion_frames`: ~20fps のボーカルフレームデータ
- `voice_cracks`: 全ボイスクラックイベント
- `high_breathiness_regions`: 全高息成分区間

---

## 5. LLM による分析プロンプト例

### 5.1 楽曲全体の感情分析

```
以下は楽曲「{source_file}」の解析データです。
キー: {global.estimated_key}、テンポ: {global.estimated_tempo_bpm} BPM
歌詞言語: {global.detected_language}

各セクションの歌詞、コード進行、ボーカルの感情指標を分析し、
楽曲全体の感情的アークを描写してください。
特に voice_cracks と high_breathiness_regions に注目し、
歌手がどこで感情を高めているかを特定してください。

[sections データを挿入]
```

### 5.2 特定の歌詞とコードの関係分析

```
セクション {section_id} において:
- 歌詞: "{lyrics}"
- コード: {chords_playing}
- ボーカル F0: {avg_f0_hz} Hz
- 息成分: {avg_breathiness}

この歌詞が歌われている瞬間の和声と声質から、
歌手が伝えようとしている感情を分析してください。
```

### 5.3 楽曲制作のためのリファレンス分析

```
この楽曲の解析データを基に、ACE-Step 1.5 で類似楽曲を生成するための
プロンプトを構成してください。

参考データ:
- キー: {estimated_key}
- テンポ: {estimated_tempo_bpm} BPM  
- 主なコード進行: {最頻出コードパターン}
- ボーカル特性: F0中央値={vocal_median_f0_hz}Hz, ジッター={vocal_jitter_percent}%
```

---

## 6. CLI テスト

```bash
# 合成テスト音声で動作確認（GPU不要）
python tests/test_analyzer.py --no-demucs --whisper tiny

# 実音声テスト（GPU使用）
python tests/test_analyzer.py "path/to/song.mp3" --device cuda --whisper base

# JSON ファイル出力
python tests/test_analyzer.py "song.mp3" --json > result.json

# バッチテスト（source_audio/ 内の全ファイル）
python tests/batch_test.py
```

---

## 7. 技術仕様

### 7.1 処理時間（実測値: RTX 4090, WSL2 Ubuntu）

14ファイルバッチテスト結果（全14曲成功、平均13.4秒/曲）:

| 処理 | GPU (RTX 4090) | CPU |
|------|----------------|-----|
| 前処理 (2分音源) | ~0.3s | ~2s |
| Demucs htdemucs_ft 分離 | ~6s | ~60s |
| HPSS 分離 (fallback) | - | ~3s |
| 伴奏解析 (chroma+RMS) | ~0.3s | ~1s |
| Whisper base (CPU) | ~4-8s | ~30s |
| pyworld DIO | ~3s | ~15s |
| 合計 (API経由) | ~15-50s | ~120s+ |

> **NOTE**: API サーバー（nano-vllm）併用時は Whisper を CPU で実行する。
> スタンドアロン実行時は Whisper を CUDA で実行可能（~10s高速化）。

### 7.2 入力フォーマット

- 対応形式: WAV, MP3, FLAC, OGG, M4A（soundfile / librosa 対応形式全て）
- 自動トリム: 最大 2 分（120秒）に制限
- 日本語ファイル名: 自動で安全な ASCII ファイル名に変換
- サンプルレート: 自動で適切なレートにリサンプリング

### 7.3 コード認識

7 種類のコードタイプ × 12 音名 = 84 コードテンプレート:

| タイプ | インターバル | 例 |
|--------|------------|-----|
| Major | 0,4,7 | C, F#, Bb |
| Minor (m) | 0,3,7 | Am, D#m |
| Dominant 7 (7) | 0,4,7,10 | G7, C#7 |
| Minor 7 (m7) | 0,3,7,10 | Am7, F#m7 |
| Diminished (dim) | 0,3,6 | Bdim |
| Augmented (aug) | 0,4,8 | Caug |
| Suspended 4 (sus4) | 0,5,7 | Dsus4 |

### 7.4 ボーカル解析メソッド

- **Primary**: pyworld DIO + StoneMask → CheapTrick → D4C
  - DIO: 高速な F0 推定（HARVEST より安定、Python 3.14 互換性向上）
  - StoneMask: F0 の精密化
  - CheapTrick: スペクトル包絡推定
  - D4C: 非周期成分推定
  - 入力正規化: NaN/Inf 除去 + ピーク正規化で native crash を防止
- **Fallback**: librosa pYIN + spectral flatness
  - pyworld 失敗時に自動切替
  - F0 精度はやや低下するが安定動作を保証

---

## 8. エラーハンドリング

| エラー | 挙動 |
|--------|------|
| demucs 失敗 | 自動的に HPSS に fallback |
| pyworld 失敗 | 自動的に pYIN に fallback |
| Whisper 失敗 | job.error にメッセージ、空の歌詞データ |
| ファイル読み込み失敗 | soundfile 失敗時に librosa にfallback |
| 一時ファイル | `job.cleanup()` で確実に削除（必ず呼ぶこと） |

---

## 9. テスト実績（WSL2, RTX 4090, 2026-02-27）

14曲の J-POP 音源で全数テスト完了。demucs GPU分離 + Whisper base + pyworld DIO すべて安定動作。

| # | ファイル | 時間 | キー | BPM | F0 (Hz) | セクション | コード | クラック |
|---|---------|------|------|-----|---------|-----------|--------|---------|
| 1 | 01 Fantastic Future.mp3 | 16.1s | F# major | 161.5 | 374 | 25 | 140 | 116 |
| 2 | 01 童話迷宮.mp3 | 12.4s | G# minor | 80.7 | 367 | 39 | 135 | 80 |
| 3 | 01_Sparkling.mp3 | 10.9s | E major | 92.3 | 378 | 29 | 138 | 80 |
| 4 | 02 虹色バルーン.mp3 | 11.6s | F# major | 92.3 | 365 | 23 | 107 | 68 |
| 5 | 04 咲かせて乙女.mp3 | 14.4s | F major | 64.6 | 348 | 23 | 131 | 47 |
| 6 | 05 エトランゼ.mp3 | 11.3s | D major | 92.3 | 374 | 9 | 137 | 20 |
| 7 | 07 おしえて A to Z.mp3 | 11.8s | F# major | 107.7 | 407 | 14 | 134 | 12 |
| 8 | 08 Endless Story.mp3 | 12.6s | G minor | 92.3 | 349 | 24 | 120 | 22 |
| 9 | 08 プラチナLover's Day.mp3 | 18.3s | G# major | 129.2 | 382 | 28 | 129 | 57 |
| 10 | 10 fancy baby doll.mp3 | 13.0s | E major | 92.3 | 351 | 59 | 131 | 60 |
| 11 | 11 Cherry Kiss.mp3 | 14.5s | G# minor | 92.3 | 368 | 29 | 129 | 70 |
| 12 | 11 Honey Moon.mp3 | 10.6s | B major | 161.5 | 311 | 35 | 131 | 80 |
| 13 | 11 チェルシーガール.mp3 | 17.9s | E major | 92.3 | 329 | 62 | 128 | 59 |
| 14 | W_WonderTale.mp3 | 11.8s | G# major | 92.3 | 415 | 18 | 129 | 46 |

---

*Version 1.1 — 2026-02-27 — WSL/Linux 完全対応版 — ACE-Step 1.5 Audio Dissection Pipeline*
