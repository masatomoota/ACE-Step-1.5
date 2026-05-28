# VM125 (RX 6600 XT, ROCm 6.3) — `/v1/analyze_audio` 検証ノート

`feat/vm105-local-http-route` (commit `61075df`) のコードをそのまま VM125 (AMD
ROCm 環境) に適用して `/v1/analyze_audio` を動作させた検証結果を記録する。

## TL;DR

- **コード変更不要**: `analyzer.py` / `analyze_audio_route.py` / `route_setup.py`
  はそのまま ROCm で動く。`torch.cuda.is_available()` は ROCm でも `True` を返し、
  `torch.cuda.empty_cache()` も期待どおり動作するため、デバイス検出ロジックは
  CUDA / ROCm 共通でよい。
- **ホスト依存だけが ROCm 固有**: PyTorch の ROCm wheel
  (`torch==2.9.1+rocm6.3`) と `HSA_OVERRIDE_GFX_VERSION=10.3.0` が必要。
- **依存パッケージ**: `librosa`, `demucs`, `openai-whisper`, `pyworld` を venv に追加。
  `pyworld` は `pkg_resources` を要求するため `setuptools<81` を pin する必要がある。

## 検証ハードウェア / ソフトウェア

| 項目 | 値 |
|---|---|
| GPU | AMD Radeon RX 6600 XT (gfx1032, 8 GB VRAM) |
| ROCm | 7.2.0 (HIP 6.3.42134-a9a80e791) |
| OS | Ubuntu 24.04 |
| Python | 3.12 |
| PyTorch | 2.9.1+rocm6.3 |
| ACE-Step | このブランチ (rocm/vm125-analyze-audio = feat/vm105-local-http-route) |

## smoke test 結果 (1.2 MB MP3, トリム後 30 秒, ACE-Step API :8011)

### `analysis_profile=accompaniment` (use_demucs=true)

```
status=200
prepareSec       : 0.069
separationSec    : 26.59  (htdemucs_ft on cuda → 実体は ROCm)
accompanimentSec : 7.17
mergeSec         : 0.00
total            : ~34s
```

estimated_key=`D major`, tempo=`129.2 bpm`, chord 32 個。

### `analysis_profile=full` (whisper=small/cpu, use_demucs=true)

```
status=200
prepareSec        : 0.07
separationSec     : 8.57   (キャッシュ後)
accompanimentSec  : 0.18
lyricsSec         : 101.94 (whisper-small CPU)
vocalEmotionSec   : 0.98   (pyworld)
total             : ~112s
```

vocal_median_f0=87.18 Hz, mean=226.13 Hz, jitter=6.9%, emotion_frames=624 個。

### VRAM ピーク

`rocm-smi` 観測値: 8 GB 中 ~414 MB。htdemucs_ft + その他の合計で 0.5 GB 以下。
8 GB 制約でも余裕。

## 依存追加コマンド (ROCm venv)

```bash
source /opt/ace-step/venv_rocm/bin/activate

pip install librosa demucs openai-whisper pyworld

# pyworld が pkg_resources を要求するため setuptools を pin
pip install "setuptools<81"

# triton は ROCm では pytorch-triton-rocm が代替する。
# openai-whisper の依存解決には triton が出るが、未インストールでも動く。
```

`pip check` で `openai-whisper requires triton` の警告が残るが、Whisper を CPU
で動かす分には triton は不要 (analyze_audio route のデフォルトは
`whisper_device=cpu`)。

## VM105 (CUDA) との差分

`feat/vm105-local-http-route` のコードを VM125 (ROCm) に適用しただけで、コードの
追加変更は不要だった。差分は以下のホスト・運用面のみ:

| 項目 | VM105 (CUDA) | VM125 (ROCm) |
|---|---|---|
| GPU | RTX 4060 Ti 16 GB | RX 6600 XT 8 GB |
| Torch | `torch+cu121` | `torch+rocm6.3` |
| 環境変数 | (なし) | `HSA_OVERRIDE_GFX_VERSION=10.3.0` |
| `torch.cuda.is_available()` | True | True (ROCm が CUDA API をエミュレート) |
| `device='auto'` の解釈 | `'cuda'` | `'cuda'` (実体は ROCm) |
| Whisper デフォルト | CPU | CPU (VRAM 節約のため変更なし) |
| `torch.cuda.empty_cache()` | OK | OK |

## E2E (VM139 orchestrator → VM125 worker) 確認

`scripts/pipeline_distributed_stress_test.py --jobs 4 --parallel-uploads 4
--min-minutes 5 --max-minutes 8` (Vectune Studio 側) を実行し:

- 4 jobs / 7 subtasks ずつ全て `completed` (terminalRate=1.0)
- VM125 worker が `ace_step_bundle` を 2 件 `completed` (404/500 ゼロ)
- `/v1/analyze_audio` への POST が全て `200 OK`

## 既知の制約 / 残課題

- `flash-attn`, `torchao`, `torchcodec` は ROCm 非対応のため使わない。`audio_utils.py`
  の `_soundfile_save()` パッチ (rocm/vm125-gfx1032 branch) と組み合わせて MP3 保存
  問題を回避済み。
- 8 GB VRAM 制約のため、ACE-Step DiT 生成 (~5.6 GB peak) と Whisper-medium GPU
  推論を同時には行えない。Whisper は CPU 固定運用を推奨。
- demucs (`htdemucs_ft`) は ROCm で動作する (検証済み) が、初回 MIOpen warm-up が
  ~26 秒。2 回目以降は ~9 秒。
