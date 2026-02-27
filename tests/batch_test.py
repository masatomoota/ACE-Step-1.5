#!/usr/bin/env python3
"""Batch test for Audio Dissection Pipeline — runs all files in source_audio/."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from acestep.analyzer import run_analysis, AnalysisJob

AUDIO_DIR = Path(__file__).resolve().parent.parent.parent / "source_audio" / "masatomo-pops"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"


def _validate_result(result: dict) -> list[str]:
    """Return list of warning messages for suspicious values."""
    warnings = []
    g = result.get("global", {})

    tempo = g.get("estimated_tempo_bpm", 0)
    if tempo < 40 or tempo > 250:
        warnings.append(f"Suspicious tempo: {tempo} BPM")

    f0 = g.get("vocal_median_f0_hz", 0)
    if f0 < 50 or f0 > 1200:
        warnings.append(f"Suspicious median F0: {f0} Hz")

    sections = result.get("sections", [])
    if len(sections) == 0:
        warnings.append("No sections detected")

    chords = result.get("raw", {}).get("chord_progression", [])
    if len(chords) < 5:
        warnings.append(f"Very few chords: {len(chords)}")

    lyrics = result.get("full_lyrics", "")
    if len(lyrics) < 10:
        warnings.append(f"Lyrics too short: '{lyrics[:50]}'")

    return warnings


def run_batch(
    audio_dir: Path = AUDIO_DIR,
    device: str = "auto",
    whisper_model: str = "base",
    use_demucs: bool = True,
    save_json: bool = True,
):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(audio_dir.glob("*.mp3")) + sorted(audio_dir.glob("*.wav"))
    if not files:
        print(f"[ERROR] No audio files found in {audio_dir}")
        return

    print(f"\n{'='*70}")
    print(f"  Audio Dissection Pipeline — Batch Test")
    print(f"  Files: {len(files)}  |  Device: {device}  |  Whisper: {whisper_model}")
    print(f"  Demucs: {use_demucs}")
    print(f"{'='*70}\n")

    results_summary = []
    total_t0 = time.time()

    for i, f in enumerate(files):
        print(f"\n[{i+1}/{len(files)}] {f.name}")
        print("-" * 60)

        t0 = time.time()
        job: AnalysisJob = run_analysis(
            str(f),
            device=device,
            whisper_model=whisper_model,
            use_demucs=use_demucs,
        )
        elapsed = time.time() - t0

        if job.error:
            print(f"  ❌ FAILED ({elapsed:.1f}s): {job.error}")
            results_summary.append({
                "file": f.name,
                "status": "FAILED",
                "error": job.error,
                "time_sec": round(elapsed, 1),
            })
        else:
            r = job.result
            g = r.get("global", {})
            n_sections = len(r.get("sections", []))
            n_chords = len(r.get("raw", {}).get("chord_progression", []))
            n_cracks = len(r.get("raw", {}).get("voice_cracks", []))
            warnings = _validate_result(r)

            status = "OK" if not warnings else "WARN"
            print(f"  ✅ {status} ({elapsed:.1f}s)")
            print(f"     Key: {g.get('estimated_key')}  |  Tempo: {g.get('estimated_tempo_bpm')} BPM")
            print(f"     F0: {g.get('vocal_median_f0_hz')} Hz  |  Sections: {n_sections}  |  Chords: {n_chords}  |  Cracks: {n_cracks}")
            print(f"     Lang: {g.get('detected_language')}  |  Lyrics: {r.get('full_lyrics', '')[:80]}...")
            if warnings:
                for w in warnings:
                    print(f"     ⚠️  {w}")

            results_summary.append({
                "file": f.name,
                "status": status,
                "time_sec": round(elapsed, 1),
                "key": g.get("estimated_key"),
                "tempo": g.get("estimated_tempo_bpm"),
                "f0": g.get("vocal_median_f0_hz"),
                "sections": n_sections,
                "chords": n_chords,
                "cracks": n_cracks,
                "warnings": warnings,
            })

            if save_json:
                out_name = f.stem.replace(" ", "_") + ".json"
                out_path = OUTPUT_DIR / out_name
                with open(out_path, "w", encoding="utf-8") as fp:
                    json.dump(r, fp, ensure_ascii=False, indent=2)
                print(f"     📄 Saved: {out_path.name}")

        job.cleanup()

    total_elapsed = time.time() - total_t0

    print(f"\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}")

    ok = sum(1 for r in results_summary if r["status"] in ("OK", "WARN"))
    fail = sum(1 for r in results_summary if r["status"] == "FAILED")
    warn = sum(1 for r in results_summary if r["status"] == "WARN")

    print(f"  Total: {len(results_summary)}  |  OK: {ok}  |  WARN: {warn}  |  FAILED: {fail}")
    print(f"  Total time: {total_elapsed:.1f}s  |  Avg: {total_elapsed/max(len(files),1):.1f}s/file")

    for r in results_summary:
        flag = "✅" if r["status"] in ("OK", "WARN") else "❌"
        print(f"  {flag} {r['file']}: {r['status']} ({r['time_sec']}s)")
        if r.get("warnings"):
            for w in r["warnings"]:
                print(f"      ⚠️  {w}")
        if r.get("error"):
            print(f"      Error: {r['error'][:100]}")

    summary_path = OUTPUT_DIR / "_batch_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fp:
        json.dump(results_summary, fp, ensure_ascii=False, indent=2)
    print(f"\n  Summary saved: {summary_path}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-dir", type=str, default=str(AUDIO_DIR))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--whisper", default="base")
    parser.add_argument("--no-demucs", action="store_true")
    parser.add_argument("--no-json", action="store_true")
    args = parser.parse_args()

    run_batch(
        audio_dir=Path(args.audio_dir),
        device=args.device,
        whisper_model=args.whisper,
        use_demucs=not args.no_demucs,
        save_json=not args.no_json,
    )
