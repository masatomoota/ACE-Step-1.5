"""
analyzer.py  --  Full Audio Dissection Pipeline
=================================================
Decomposes an audio file into LLM-readable structured JSON covering:

  1. Source Separation  (demucs htdemucs_ft / HPSS fallback)
  2. Accompaniment      (chord progression + RMS dynamics)
  3. Lyrics Sync        (Whisper word-level timestamps)
  4. Vocal Emotion      (pyworld F0, aperiodicity, breathiness)
  5. JSON Assembly      (section-based timeline)

All heavy I/O is file-based via tempfile; callers are responsible for
calling ``cleanup()`` on the returned ``AnalysisJob`` when done.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import librosa
import soundfile as sf
from loguru import logger


def _uniform_filter1d(arr: np.ndarray, size: int, axis: int = -1) -> np.ndarray:
    """Moving-average filter (replaces scipy.ndimage.uniform_filter1d)."""
    if size <= 1:
        return arr
    kernel = np.ones(size, dtype=arr.dtype) / size
    if arr.ndim == 1:
        return np.convolve(arr, kernel, mode="same")
    if axis == 1 or axis == -1:
        out = np.empty_like(arr)
        for i in range(arr.shape[0]):
            out[i] = np.convolve(arr[i], kernel, mode="same")
        return out
    out = np.empty_like(arr)
    for i in range(arr.shape[1]):
        out[:, i] = np.convolve(arr[:, i], kernel, mode="same")
    return out

# ---------------------------------------------------------------------------
# Lazy imports  (heavy deps loaded only when needed)
# ---------------------------------------------------------------------------

_torch = None
_whisper = None
_pyworld = None


def _get_torch():
    global _torch
    if _torch is None:
        import torch
        _torch = torch
    return _torch


def _get_whisper():
    global _whisper
    if _whisper is None:
        import whisper as _w
        _whisper = _w
    return _whisper


def _get_pyworld():
    global _pyworld
    if _pyworld is None:
        import pyworld as pw
        _pyworld = pw
    return _pyworld


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_ANALYSIS_DURATION_SEC = 120.0   # trim to first 2 min
DEMUCS_SR = 44100                   # demucs native sample rate
ANALYSIS_SR = 22050                 # librosa / pyworld analysis rate
WHISPER_SR = 16000                  # Whisper native rate
ANALYSIS_PROFILE_FULL = "full"
ANALYSIS_PROFILE_ACCOMPANIMENT = "accompaniment"
ANALYSIS_PROFILE_ALIASES = {
    "": ANALYSIS_PROFILE_FULL,
    "default": ANALYSIS_PROFILE_FULL,
    "full": ANALYSIS_PROFILE_FULL,
    "studio": ANALYSIS_PROFILE_ACCOMPANIMENT,
    "studio_fast": ANALYSIS_PROFILE_ACCOMPANIMENT,
    "studio_mix": ANALYSIS_PROFILE_ACCOMPANIMENT,
    "studio_arrange": ANALYSIS_PROFILE_ACCOMPANIMENT,
    "studio_compose": ANALYSIS_PROFILE_ACCOMPANIMENT,
    "mix": ANALYSIS_PROFILE_ACCOMPANIMENT,
    "arrange": ANALYSIS_PROFILE_ACCOMPANIMENT,
    "compose": ANALYSIS_PROFILE_ACCOMPANIMENT,
    "music_only": ANALYSIS_PROFILE_ACCOMPANIMENT,
    "accompaniment": ANALYSIS_PROFILE_ACCOMPANIMENT,
    "fast_accompaniment": ANALYSIS_PROFILE_ACCOMPANIMENT,
}

# Chord templates
_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

_CHORD_INTERVALS = {
    "":     [0, 4, 7],
    "m":    [0, 3, 7],
    "7":    [0, 4, 7, 10],
    "m7":   [0, 3, 7, 10],
    "dim":  [0, 3, 6],
    "aug":  [0, 4, 8],
    "sus4": [0, 5, 7],
}

_CHORD_TEMPLATES: Dict[str, np.ndarray] = {}


def _normalize_analysis_profile(value: str | None) -> str:
    token = str(value or "").strip().lower().replace("-", "_")
    return ANALYSIS_PROFILE_ALIASES.get(token, ANALYSIS_PROFILE_FULL)


def _empty_lyrics_payload() -> Dict[str, Any]:
    return {
        "language": "",
        "full_text": "",
        "segments": [],
        "skipped": True,
        "reason": "analysis_profile_skips_lyrics",
    }


def _empty_vocal_emotion_payload() -> Dict[str, Any]:
    return {
        "method": "skipped",
        "median_f0_hz": 0.0,
        "mean_f0_hz": 0.0,
        "std_f0_hz": 0.0,
        "jitter_percent": 0.0,
        "frames": [],
        "voice_cracks": [],
        "high_breathiness_regions": [],
        "skipped": True,
        "reason": "analysis_profile_skips_vocal_emotion",
    }


def _build_chord_templates():
    if _CHORD_TEMPLATES:
        return _CHORD_TEMPLATES
    for root_idx, root_name in enumerate(_NOTE_NAMES):
        for suffix, ivs in _CHORD_INTERVALS.items():
            t = np.zeros(12, dtype=np.float32)
            for i in ivs:
                t[(root_idx + i) % 12] = 1.0
            t /= np.linalg.norm(t) + 1e-10
            _CHORD_TEMPLATES[f"{root_name}{suffix}"] = t
    return _CHORD_TEMPLATES


# ---------------------------------------------------------------------------
# AnalysisJob — lifecycle wrapper
# ---------------------------------------------------------------------------

@dataclass
class AnalysisJob:
    """Holds all state and temp paths for one analysis run."""

    job_id: str = ""
    work_dir: str = ""
    original_path: str = ""
    safe_path: str = ""          # trimmed + renamed copy
    vocal_path: str = ""
    accompaniment_path: str = ""

    result: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    elapsed_sec: float = 0.0

    def cleanup(self):
        if self.work_dir and os.path.isdir(self.work_dir):
            shutil.rmtree(self.work_dir, ignore_errors=True)
            logger.info(f"[analyzer] cleaned up {self.work_dir}")


# ===================================================================
# 0.  Prepare: trim + safe-rename
# ===================================================================

def _safe_filename(name: str) -> str:
    """Replace non-ASCII / spaces / special chars with underscores."""
    name = unicodedata.normalize("NFKD", name)
    name = re.sub(r"[^\w.\-]", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "audio"


def _prepare_audio(src_path: str, work_dir: str) -> str:
    """
    Copy *src_path* into *work_dir* with a safe filename, trimmed to
    MAX_ANALYSIS_DURATION_SEC.  Always outputs WAV for reliable downstream reads.
    Uses soundfile for MP3/FLAC/OGG to avoid librosa audioread hangs.
    """
    stem = Path(src_path).stem
    safe_stem = _safe_filename(stem)
    safe_name = f"{safe_stem}.wav"
    dest = os.path.join(work_dir, safe_name)

    try:
        y, sr = sf.read(src_path, always_2d=True)
    except Exception:
        y, sr = librosa.load(src_path, sr=None, mono=False)
        if y.ndim == 1:
            y = y[:, np.newaxis]
        else:
            y = y.T  # librosa returns (channels, samples) -> (samples, channels)

    max_samples = int(MAX_ANALYSIS_DURATION_SEC * sr)
    y = y[:max_samples]
    sf.write(dest, y, sr)
    dur = len(y) / sr
    logger.info(f"[analyzer] prepared {safe_name}  ({dur:.1f}s @ {sr}Hz)")
    return dest


# ===================================================================
# 1.  Source Separation  (demucs htdemucs_ft → vocals / no_vocals)
# ===================================================================

def _separate_demucs(audio_path: str, work_dir: str, device: str = "auto") -> Tuple[str, str]:
    """
    Separate using demucs htdemucs_ft (UVR-style).
    Returns (vocal_path, accompaniment_path).
    """
    torch = _get_torch()

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    from demucs.pretrained import get_model
    from demucs.apply import apply_model

    logger.info(f"[analyzer] loading htdemucs_ft on {device} ...")
    model = get_model("htdemucs_ft")
    model.to(torch.float32)
    model.to(device)
    model.eval()

    # Load at demucs native rate (44.1 kHz), stereo
    mix_np, sr = librosa.load(audio_path, sr=DEMUCS_SR, mono=False)
    if mix_np.ndim == 1:
        mix_np = np.stack([mix_np, mix_np])  # mono → stereo
    if mix_np.shape[0] > 2:
        mix_np = mix_np[:2]

    mix_t = torch.tensor(mix_np, dtype=torch.float32).unsqueeze(0).to(device)

    # UVR-style normalisation
    ref = mix_t.mean(1, keepdim=True)
    mix_norm = (mix_t - ref.mean()) / (ref.std() + 1e-8)

    with torch.no_grad():
        sources = apply_model(
            model, mix_norm,
            shifts=1,
            split=True,
            overlap=0.25,
            device=device,
        )[0]  # (sources, channels, samples)

    sources = (sources * ref.std() + ref.mean()).cpu().float().numpy()

    # htdemucs_ft sources order: drums, bass, other, vocals
    source_names = model.sources  # ['drums', 'bass', 'other', 'vocals']
    vocal_idx = source_names.index("vocals")

    vocals = sources[vocal_idx]
    accompaniment = np.sum(np.delete(sources, vocal_idx, axis=0), axis=0)

    vocal_path = os.path.join(work_dir, "vocals.wav")
    acc_path = os.path.join(work_dir, "accompaniment.wav")

    sf.write(vocal_path, vocals.T, DEMUCS_SR)
    sf.write(acc_path, accompaniment.T, DEMUCS_SR)

    del model, sources, mix_t
    if device == "cuda":
        torch.cuda.empty_cache()

    logger.info("[analyzer] demucs separation complete")
    return vocal_path, acc_path


def _separate_hpss_fallback(audio_path: str, work_dir: str) -> Tuple[str, str]:
    """Lightweight HPSS-based fallback when demucs is unavailable."""
    y, sr = librosa.load(audio_path, sr=ANALYSIS_SR, mono=True)
    y_h, y_p = librosa.effects.hpss(y, margin=3.0)

    vocal_path = os.path.join(work_dir, "vocals.wav")
    acc_path = os.path.join(work_dir, "accompaniment.wav")
    sf.write(vocal_path, y_h, sr)
    sf.write(acc_path, y_p + (y - y_h - y_p), sr)
    logger.info("[analyzer] HPSS fallback separation complete")
    return vocal_path, acc_path


# ===================================================================
# 2.  Accompaniment Analysis  (chords + dynamics)
# ===================================================================

def _analyze_accompaniment(acc_path: str, hop_length: int = 2048) -> Dict[str, Any]:
    """Chord progression + RMS dynamics from accompaniment stem."""
    y, sr = librosa.load(acc_path, sr=ANALYSIS_SR, mono=True)
    hop_sec = hop_length / sr

    # --- Chroma CQT ---
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
    chroma = _uniform_filter1d(chroma, size=5, axis=1)
    norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-10
    chroma_n = chroma / norms

    templates = _build_chord_templates()
    tnames = list(templates.keys())
    tmat = np.stack([templates[n] for n in tnames])
    sim = tmat @ chroma_n
    best_idx = np.argmax(sim, axis=0)
    best_conf = np.max(sim, axis=0)

    # Run-length collapse
    chords: List[Dict[str, Any]] = []
    n = chroma.shape[1]
    seg_start = 0
    for i in range(1, n + 1):
        if i == n or best_idx[i] != best_idx[seg_start]:
            c = tnames[best_idx[seg_start]]
            conf = float(np.mean(best_conf[seg_start:i]))
            dur = (i - seg_start) * hop_sec
            if dur >= 0.3:
                chords.append({
                    "start": round(seg_start * hop_sec, 3),
                    "end": round(i * hop_sec, 3),
                    "chord": c,
                    "confidence": round(conf, 3),
                })
            seg_start = i

    # --- RMS dynamics ---
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    rms_db = librosa.amplitude_to_db(rms + 1e-10, ref=np.max)
    dynamics: List[Dict[str, Any]] = []
    step = max(1, int(1.0 / hop_sec))
    for i in range(0, len(rms_db), step):
        dynamics.append({
            "time": round(i * hop_sec, 2),
            "rms_db": round(float(rms_db[i]), 1),
        })

    # Key estimation (Krumhansl-Schmuckler)
    major_p = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88])
    minor_p = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])
    mc = np.mean(chroma, axis=1)
    best_corr, best_key = -1.0, "C major"
    for s in range(12):
        r = np.roll(mc, -s)
        for p, m in [(major_p, "major"), (minor_p, "minor")]:
            c = float(np.corrcoef(r, p)[0, 1])
            if c > best_corr:
                best_corr, best_key = c, f"{_NOTE_NAMES[s]} {m}"

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length)
    if hasattr(tempo, "__len__"):
        tempo = float(tempo[0])

    return {
        "key": best_key,
        "tempo_bpm": round(tempo, 1),
        "chords": chords,
        "dynamics": dynamics,
    }


# ===================================================================
# 3.  Lyrics Synchronisation  (Whisper word-level)
# ===================================================================

_whisper_model = None


def _transcribe_vocals(
    vocal_path: str,
    whisper_model_size: str = "base",
    whisper_device: str = "cpu",
) -> Dict[str, Any]:
    """
    Run OpenAI Whisper on the vocal stem and return word-level timestamps.
    Uses CPU by default to avoid CUDA graph conflicts with nano-vllm.
    """
    global _whisper_model
    torch = _get_torch()
    whisper = _get_whisper()

    need_reload = (
        _whisper_model is None
        or getattr(_whisper_model, "_model_size", None) != whisper_model_size
        or getattr(_whisper_model, "_wdevice", None) != whisper_device
    )
    if need_reload:
        logger.info(f"[analyzer] loading Whisper {whisper_model_size} on {whisper_device} ...")
        saved_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            _whisper_model = whisper.load_model(whisper_model_size, device=whisper_device)
        finally:
            torch.set_default_dtype(saved_dtype)
        _whisper_model._model_size = whisper_model_size
        _whisper_model._wdevice = whisper_device

    _whisper_model = _whisper_model.float()

    result = whisper.transcribe(
        _whisper_model,
        vocal_path,
        word_timestamps=True,
        verbose=False,
        fp16=False,
    )

    segments: List[Dict[str, Any]] = []
    for seg in result.get("segments", []):
        words = []
        for w in seg.get("words", []):
            words.append({
                "word": w["word"].strip(),
                "start": round(w["start"], 3),
                "end": round(w["end"], 3),
            })
        segments.append({
            "id": seg["id"],
            "start": round(seg["start"], 3),
            "end": round(seg["end"], 3),
            "text": seg["text"].strip(),
            "words": words,
        })

    return {
        "language": result.get("language", ""),
        "full_text": result.get("text", "").strip(),
        "segments": segments,
    }


# ===================================================================
# 4.  Vocal Emotion / Pitch Analysis
#     Primary: pyworld (HARVEST + CheapTrick + D4C)
#     Fallback: librosa pYIN + spectral flatness
# ===================================================================

def _pyworld_analysis(y: np.ndarray, sr: int, hop_ms: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run pyworld DIO + StoneMask (more stable than HARVEST on edge cases),
    then CheapTrick + D4C.  Input is sanitized to prevent native crashes.
    """
    pw = _get_pyworld()
    y64 = y.astype(np.float64)

    # Sanitize: clip extreme values & replace NaN/Inf
    y64 = np.nan_to_num(y64, nan=0.0, posinf=1.0, neginf=-1.0)
    peak = np.max(np.abs(y64))
    if peak > 0:
        y64 = y64 / peak  # normalize to [-1, 1]

    # DIO is faster and more stable than HARVEST
    f0, timeaxis = pw.dio(y64, sr, frame_period=hop_ms)
    f0 = pw.stonemask(y64, f0, timeaxis, sr)

    sp = pw.cheaptrick(y64, f0, timeaxis, sr)
    ap = pw.d4c(y64, f0, timeaxis, sr)

    ap_mean = np.mean(ap, axis=1) if ap.ndim > 1 else ap
    sp_mean = np.mean(sp, axis=1) if sp.ndim > 1 else sp
    breathiness = ap_mean / (sp_mean + ap_mean + 1e-30)
    return f0, breathiness, ap_mean


def _pyin_fallback(y: np.ndarray, sr: int, hop_length: int = 110) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fallback using librosa pYIN + spectral flatness when pyworld crashes."""
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y, fmin=65.0, fmax=1047.0, sr=sr, hop_length=hop_length,
    )
    f0 = np.nan_to_num(f0, nan=0.0)

    flatness = librosa.feature.spectral_flatness(y=y, hop_length=hop_length)[0]
    n = min(len(f0), len(flatness))
    f0 = f0[:n]
    flatness = flatness[:n]

    breathiness = flatness
    ap_proxy = flatness
    return f0, breathiness, ap_proxy


def _analyze_vocal_emotion(vocal_path: str, hop_ms: float = 5.0) -> Dict[str, Any]:
    """
    Extract F0, aperiodicity, and breathiness from vocal stem.

    Tries pyworld first; on any failure (including native crashes
    on Python 3.14) falls back to librosa pYIN.
    """
    y, sr = librosa.load(vocal_path, sr=ANALYSIS_SR, mono=True)
    hop_sec = hop_ms / 1000.0
    hop_samples = int(hop_ms / 1000.0 * sr)

    method = "pyworld"
    try:
        f0, breathiness, ap_mean = _pyworld_analysis(y, sr, hop_ms)
    except Exception as exc:
        logger.warning(f"[analyzer] pyworld failed ({exc}), using pYIN fallback")
        method = "pyin"
        f0, breathiness, ap_mean = _pyin_fallback(y, sr, hop_length=hop_samples)
        hop_sec = hop_samples / sr

    n_frames = len(f0)
    voiced_mask = f0 > 0

    voiced_f0 = f0[voiced_mask]
    if len(voiced_f0) > 0:
        median_f0 = float(np.median(voiced_f0))
        mean_f0 = float(np.mean(voiced_f0))
        std_f0 = float(np.std(voiced_f0))
    else:
        median_f0, mean_f0, std_f0 = 0.0, 0.0, 0.0

    if len(voiced_f0) > 2:
        jitter = float(np.mean(np.abs(np.diff(voiced_f0))) / (mean_f0 + 1e-10) * 100)
    else:
        jitter = 0.0

    decimate = max(1, int(0.05 / hop_sec))
    frames: List[Dict[str, Any]] = []
    for i in range(0, n_frames, decimate):
        frames.append({
            "time": round(i * hop_sec, 3),
            "f0_hz": round(float(f0[i]), 2),
            "voiced": bool(voiced_mask[i]),
            "aperiodicity": round(float(ap_mean[i]), 4) if i < len(ap_mean) else 0.0,
            "breathiness": round(float(breathiness[i]), 4) if i < len(breathiness) else 0.0,
        })

    cracks: List[Dict[str, Any]] = []
    voiced_indices = np.where(voiced_mask)[0]
    if len(voiced_indices) > 2:
        for k in range(1, len(voiced_indices)):
            i_prev = voiced_indices[k - 1]
            i_cur = voiced_indices[k]
            if i_cur - i_prev == 1:
                cents_jump = abs(1200 * np.log2((f0[i_cur] + 1e-10) / (f0[i_prev] + 1e-10)))
                if cents_jump > 300:
                    cracks.append({
                        "time": round(i_cur * hop_sec, 3),
                        "cents_jump": round(float(cents_jump), 0),
                    })

    breath_threshold = 0.6
    high_breath: List[Dict[str, Any]] = []
    in_breath = False
    b_start = 0
    for i in range(n_frames):
        bval = float(breathiness[i]) if i < len(breathiness) else 0.0
        is_high = bval > breath_threshold and voiced_mask[i]
        if is_high and not in_breath:
            b_start = i
            in_breath = True
        elif not is_high and in_breath:
            if (i - b_start) * hop_sec >= 0.05:
                high_breath.append({
                    "start": round(b_start * hop_sec, 3),
                    "end": round(i * hop_sec, 3),
                    "avg_breathiness": round(float(np.mean(breathiness[b_start:i])), 4),
                })
            in_breath = False

    return {
        "method": method,
        "median_f0_hz": round(median_f0, 2),
        "mean_f0_hz": round(mean_f0, 2),
        "std_f0_hz": round(std_f0, 2),
        "jitter_percent": round(jitter, 4),
        "frames": frames,
        "voice_cracks": cracks,
        "high_breathiness_regions": high_breath,
    }


# ===================================================================
# 5.  Merge into section-based timeline
# ===================================================================

def _merge_to_sections(
    accompaniment: Dict[str, Any],
    lyrics: Dict[str, Any],
    vocal_emotion: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Align all analyses into a unified section array.
    Each section corresponds to a Whisper segment (phrase / sentence).
    """
    chords = accompaniment.get("chords", [])
    dynamics = accompaniment.get("dynamics", [])
    emotion_frames = vocal_emotion.get("frames", [])
    cracks = vocal_emotion.get("voice_cracks", [])
    breath_regions = vocal_emotion.get("high_breathiness_regions", [])

    sections: List[Dict[str, Any]] = []

    for seg in lyrics.get("segments", []):
        sec_start = seg["start"]
        sec_end = seg["end"]

        # Chords in this window
        sec_chords = [
            c for c in chords
            if c["end"] > sec_start and c["start"] < sec_end
        ]

        # Dynamics samples in window
        sec_dynamics = [
            d for d in dynamics
            if sec_start <= d["time"] <= sec_end
        ]

        # Vocal emotion in window
        sec_emotion = [
            f for f in emotion_frames
            if sec_start <= f["time"] <= sec_end
        ]

        # Voice cracks
        sec_cracks = [
            c for c in cracks
            if sec_start <= c["time"] <= sec_end
        ]

        # Breathiness
        sec_breath = [
            b for b in breath_regions
            if b["end"] > sec_start and b["start"] < sec_end
        ]

        # Aggregate vocal stats for this section
        voiced_f0 = [f["f0_hz"] for f in sec_emotion if f["voiced"] and f["f0_hz"] > 0]
        avg_f0 = round(float(np.mean(voiced_f0)), 1) if voiced_f0 else 0.0
        avg_breathiness = round(
            float(np.mean([f["breathiness"] for f in sec_emotion])), 4
        ) if sec_emotion else 0.0

        sections.append({
            "section_id": seg["id"],
            "start": sec_start,
            "end": sec_end,
            "lyrics": seg["text"],
            "words": seg.get("words", []),
            "chords_playing": [
                {"chord": c["chord"], "start": c["start"], "end": c["end"]}
                for c in sec_chords
            ],
            "dynamics_db": sec_dynamics,
            "vocal": {
                "avg_f0_hz": avg_f0,
                "avg_breathiness": avg_breathiness,
                "voice_cracks": sec_cracks,
                "high_breathiness_regions": sec_breath,
                "frames": sec_emotion,
            },
        })

    return sections


# ===================================================================
# Public API
# ===================================================================

def run_analysis(
    audio_path: str,
    *,
    device: str = "auto",
    whisper_model: str = "base",
    whisper_device: str = "cpu",
    use_demucs: bool = True,
    analysis_profile: str = ANALYSIS_PROFILE_FULL,
) -> AnalysisJob:
    """
    Full analysis pipeline.

    Args:
        audio_path: Path to input audio (.wav / .mp3 / .flac / …).
        device: "auto", "cuda", or "cpu"  (for demucs separation).
        whisper_model: Whisper model size ("tiny", "base", "small", "medium", "large").
        whisper_device: Device for Whisper ("cpu" recommended to avoid CUDA graph conflicts).
        use_demucs: If False, use HPSS fallback instead of demucs.
        analysis_profile: "full" runs the legacy pipeline. "accompaniment" keeps
            preparation, separation, key/tempo/chord/dynamics, and skips Whisper
            plus vocal F0/emotion for low-latency Studio analyses.

    Returns:
        AnalysisJob with ``result`` dict and ``work_dir`` to clean up.
    """
    t0 = time.time()
    profile = _normalize_analysis_profile(analysis_profile)
    include_lyrics = profile == ANALYSIS_PROFILE_FULL
    include_vocal_emotion = profile == ANALYSIS_PROFILE_FULL
    job_id = hashlib.md5(f"{audio_path}-{time.time()}".encode()).hexdigest()[:12]
    work_dir = tempfile.mkdtemp(prefix=f"ace_analyze_{job_id}_")
    job = AnalysisJob(job_id=job_id, work_dir=work_dir, original_path=audio_path)
    stage_timings: Dict[str, float] = {}

    def _record_stage(stage_name: str, started_at: float) -> None:
        stage_timings[stage_name] = round(time.time() - started_at, 4)

    try:
        # 0. Prepare
        logger.info(f"[analyzer:{job_id}] === START ===  {audio_path}")
        stage_started = time.time()
        job.safe_path = _prepare_audio(audio_path, work_dir)
        _record_stage("prepareSec", stage_started)

        # 1. Separate
        stage_started = time.time()
        if use_demucs:
            try:
                job.vocal_path, job.accompaniment_path = _separate_demucs(
                    job.safe_path, work_dir, device
                )
            except Exception as e:
                logger.warning(f"[analyzer:{job_id}] demucs failed ({e}), falling back to HPSS")
                job.vocal_path, job.accompaniment_path = _separate_hpss_fallback(
                    job.safe_path, work_dir
                )
        else:
            job.vocal_path, job.accompaniment_path = _separate_hpss_fallback(
                job.safe_path, work_dir
            )
        _record_stage("separationSec", stage_started)

        # 2. Accompaniment
        logger.info(f"[analyzer:{job_id}] analyzing accompaniment ...")
        stage_started = time.time()
        accompaniment = _analyze_accompaniment(job.accompaniment_path)
        _record_stage("accompanimentSec", stage_started)

        # 3. Lyrics sync
        if include_lyrics:
            logger.info(f"[analyzer:{job_id}] transcribing vocals (Whisper {whisper_model}) ...")
            stage_started = time.time()
            lyrics = _transcribe_vocals(job.vocal_path, whisper_model, whisper_device)
            _record_stage("lyricsSec", stage_started)
            stage_timings["lyricsSkipped"] = 0.0
        else:
            logger.info(f"[analyzer:{job_id}] skipping Whisper lyrics for profile={profile}")
            lyrics = _empty_lyrics_payload()
            stage_timings["lyricsSec"] = 0.0
            stage_timings["lyricsSkipped"] = 1.0

        # 4. Vocal emotion
        if include_vocal_emotion:
            logger.info(f"[analyzer:{job_id}] analyzing vocal emotion (pyworld) ...")
            stage_started = time.time()
            vocal_emotion = _analyze_vocal_emotion(job.vocal_path)
            _record_stage("vocalEmotionSec", stage_started)
            stage_timings["vocalEmotionSkipped"] = 0.0
        else:
            logger.info(f"[analyzer:{job_id}] skipping vocal emotion for profile={profile}")
            vocal_emotion = _empty_vocal_emotion_payload()
            stage_timings["vocalEmotionSec"] = 0.0
            stage_timings["vocalEmotionSkipped"] = 1.0

        # 5. Merge
        logger.info(f"[analyzer:{job_id}] assembling sections ...")
        stage_started = time.time()
        sections = _merge_to_sections(accompaniment, lyrics, vocal_emotion)
        _record_stage("mergeSec", stage_started)

        job.elapsed_sec = round(time.time() - t0, 2)

        job.result = {
            "job_id": job_id,
            "source_file": os.path.basename(audio_path),
            "analysis_profile": profile,
            "analysis_duration_sec": job.elapsed_sec,
            "global": {
                "estimated_key": accompaniment["key"],
                "estimated_tempo_bpm": accompaniment["tempo_bpm"],
                "detected_language": lyrics.get("language", ""),
                "vocal_median_f0_hz": vocal_emotion["median_f0_hz"],
                "vocal_mean_f0_hz": vocal_emotion["mean_f0_hz"],
                "vocal_jitter_percent": vocal_emotion["jitter_percent"],
            },
            "full_lyrics": lyrics.get("full_text", ""),
            "sections": sections,
            "raw": {
                "chord_progression": accompaniment["chords"],
                "dynamics": accompaniment["dynamics"],
                "lyrics_segments": lyrics["segments"],
                "vocal_emotion_frames": vocal_emotion["frames"],
                "voice_cracks": vocal_emotion["voice_cracks"],
                "high_breathiness_regions": vocal_emotion["high_breathiness_regions"],
                "profile_timings": stage_timings,
            },
        }

        logger.info(f"[analyzer:{job_id}] === DONE === {job.elapsed_sec}s  "
                     f"({len(sections)} sections, "
                     f"{len(accompaniment['chords'])} chords)")
        return job

    except Exception as exc:
        job.error = str(exc)
        job.elapsed_sec = round(time.time() - t0, 2)
        logger.exception(f"[analyzer:{job_id}] FAILED: {exc}")
        return job
