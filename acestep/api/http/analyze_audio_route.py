"""HTTP route for synchronous audio analysis via ``acestep.analyzer``."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile


def _parse_bool(raw: str | bool | None, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() not in {"0", "false", "no", "off", ""}


def _parse_candidate_genres(raw: str | None) -> list[str]:
    text = str(raw or "").strip()
    if not text:
        return []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"candidate_genres must be a JSON array: {exc}") from exc
    if not isinstance(payload, list) or any(not isinstance(item, str) or not item.strip() for item in payload):
        raise HTTPException(status_code=400, detail="candidate_genres must be a JSON array of non-empty strings")
    return [item.strip() for item in payload]


def _normalize_candidate_token(raw: str) -> str:
    import re
    import unicodedata

    text = unicodedata.normalize("NFKC", str(raw or "")).strip().lower()
    text = text.replace("&", " and ")
    text = text.replace("/", " ")
    text = text.replace("-", " ")
    text = re.sub(r"[^0-9a-z]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def _display_from_token(raw: str) -> str:
    token = _normalize_candidate_token(raw)
    if token == "edm":
        return "EDM"
    if not token:
        return ""
    return " ".join(part.upper() if len(part) <= 3 else part.title() for part in token.split("_"))


def _infer_parent_display(raw: str) -> str:
    token = _normalize_candidate_token(raw)
    haystack = token.replace("_", " ")
    if any(marker in haystack for marker in ("trap", "phonk", "hip hop", "hiphop", "rap")):
        return "Hip Hop"
    if any(marker in haystack for marker in ("pop", "synth", "electropop")):
        return "Pop"
    if "disco" in haystack or "boogie" in haystack or "funk" in haystack:
        return "Funk Soul"
    return "Electronic"


def _descriptor_prompt(raw: str) -> str:
    display = _display_from_token(raw)
    parent_display = _infer_parent_display(raw)
    return (
        f"This audio is {display} music with {parent_display.lower()} production, "
        "a dance-oriented rhythmic pulse, and club-friendly arrangement energy."
    )


def _resolve_zero_shot_windows(total_duration_sec: float, *, window_duration_sec: float = 10.0) -> list[dict[str, float | str]]:
    total_duration = max(0.0, float(total_duration_sec or 0.0))
    target_duration = max(1.0, float(window_duration_sec))
    if total_duration > 0.0 and total_duration < target_duration:
        target_duration = total_duration

    def _clamp_start(raw_start: float) -> float:
        start = max(0.0, float(raw_start))
        if total_duration > 0.0 and start + target_duration > total_duration:
            start = max(0.0, total_duration - target_duration)
        return round(start, 4)

    windows = []
    seen_starts: list[float] = []
    for name, raw_start in (
        ("intro", 0.0),
        ("mid_centered", total_duration / 2.0 - target_duration / 2.0 if total_duration > 0.0 else 0.0),
        ("tail_centered", total_duration - target_duration if total_duration > 0.0 else 0.0),
    ):
        start_sec = _clamp_start(raw_start)
        if any(abs(start_sec - seen) < 0.75 for seen in seen_starts):
            continue
        seen_starts.append(start_sec)
        windows.append({"name": name, "start_sec": start_sec, "duration_sec": round(target_duration, 4)})
    return windows or [{"name": "intro", "start_sec": 0.0, "duration_sec": round(target_duration, 4)}]


def _get_or_create_clap_bundle(app: FastAPI, model_id: str, device: str):
    import torch
    from transformers import ClapModel, ClapProcessor

    resolved_device = str(device or "auto").strip() or "auto"
    if resolved_device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    existing = getattr(app.state, "clap_bundle", None)
    if (
        isinstance(existing, dict)
        and existing.get("model_id") == model_id
        and existing.get("device") == resolved_device
    ):
        return existing["processor"], existing["model"], resolved_device
    processor = ClapProcessor.from_pretrained(model_id)
    model = ClapModel.from_pretrained(model_id).to(resolved_device)
    model.eval()
    app.state.clap_bundle = {
        "model_id": model_id,
        "device": resolved_device,
        "processor": processor,
        "model": model,
    }
    app.state.clap_model_id = model_id
    return processor, model, resolved_device


def _load_audio_for_clap(path: str, *, sample_rate: int) -> tuple[Any, int]:
    import torchaudio

    waveform, original_sr = torchaudio.load(path)
    if waveform.ndim == 2 and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if waveform.ndim == 2:
        waveform = waveform[0]
    if int(original_sr) != int(sample_rate):
        waveform = torchaudio.functional.resample(waveform, int(original_sr), int(sample_rate))
    return waveform.detach().cpu().numpy(), int(sample_rate)


def _load_audio_window_for_clap(
    path: str,
    *,
    sample_rate: int,
    start_sec: float,
    duration_sec: float,
) -> tuple[Any, int]:
    import torchaudio

    frame_offset = max(0, int(float(start_sec) * sample_rate))
    num_frames = max(1, int(float(duration_sec) * sample_rate))
    waveform, original_sr = torchaudio.load(path, frame_offset=frame_offset, num_frames=num_frames)
    if waveform.ndim == 2 and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if waveform.ndim == 2:
        waveform = waveform[0]
    if int(original_sr) != int(sample_rate):
        waveform = torchaudio.functional.resample(waveform, int(original_sr), int(sample_rate))
    return waveform.detach().cpu().numpy(), int(sample_rate)


def _get_audio_duration_sec(path: str) -> float:
    import torchaudio

    info = torchaudio.info(path)
    if getattr(info, "sample_rate", 0) and getattr(info, "num_frames", 0):
        return float(info.num_frames) / float(info.sample_rate)
    return 0.0


def _run_candidate_genre_analysis(app: FastAPI, audio_path: str, candidate_labels: list[str], device: str) -> dict[str, Any]:
    import torch

    model_id = str(getattr(app.state, "clap_model_id", "") or "laion/larger_clap_music")
    processor, model, resolved_device = _get_or_create_clap_bundle(app, model_id, device)
    sample_rate = int(getattr(getattr(processor, "feature_extractor", None), "sampling_rate", 48000) or 48000)
    prompt_groups = [
        [
            _display_from_token(label),
            f"This audio is a {_display_from_token(label)} song in the {_infer_parent_display(label)} style.",
            _descriptor_prompt(label),
        ]
        for label in candidate_labels
    ]
    flat_prompts = [prompt for group in prompt_groups for prompt in group]
    text_inputs = processor(text=flat_prompts, return_tensors="pt", padding=True)
    text_inputs = {key: value.to(resolved_device) for key, value in text_inputs.items()}
    total_duration_sec = _get_audio_duration_sec(audio_path)
    windows = _resolve_zero_shot_windows(total_duration_sec)
    with torch.no_grad():
        text_features = model.get_text_features(**text_inputs)
        text_features = torch.nn.functional.normalize(text_features, dim=-1)
        grouped_text_features = []
        cursor = 0
        for group in prompt_groups:
            chunk = text_features[cursor : cursor + len(group)]
            cursor += len(group)
            averaged = chunk.mean(dim=0, keepdim=True)
            grouped_text_features.append(torch.nn.functional.normalize(averaged, dim=-1)[0])
        candidate_features = torch.stack(grouped_text_features, dim=0)

    per_window_scores: list[list[float]] = []
    for window in windows:
        audio, loaded_sr = _load_audio_window_for_clap(
            audio_path,
            sample_rate=sample_rate,
            start_sec=float(window["start_sec"]),
            duration_sec=float(window["duration_sec"]),
        )
        audio_inputs = processor(audio=audio, sampling_rate=loaded_sr, return_tensors="pt")
        audio_inputs = {key: value.to(resolved_device) for key, value in audio_inputs.items()}
        with torch.no_grad():
            audio_features = model.get_audio_features(**audio_inputs)
            audio_features = torch.nn.functional.normalize(audio_features, dim=-1)
            logits = torch.matmul(candidate_features, audio_features[0]) / 0.07
            probabilities = torch.softmax(logits, dim=0).detach().cpu().tolist()
        per_window_scores.append(probabilities)
    if resolved_device == "cuda":
        torch.cuda.empty_cache()
    if not per_window_scores:
        raise RuntimeError("no audio windows available for genre_analysis")
    averaged_scores = [
        round(sum(window_scores[index] for window_scores in per_window_scores) / len(per_window_scores), 6)
        for index in range(len(candidate_labels))
    ]
    scores = {
        label: round(float(score), 6)
        for label, score in sorted(
            zip(candidate_labels, averaged_scores),
            key=lambda item: item[1],
            reverse=True,
        )
    }
    dominant_subgenre = next(iter(scores.keys()), "")
    return {
        "dominant_subgenre": dominant_subgenre,
        "confidence_scores": scores,
        "model_id": model_id,
        "candidate_labels": list(candidate_labels),
        "candidate_source": "api_supplied",
        "prompt_profile": "multi_prompt_mean",
        "window_policy": "deterministic_10s_v1",
    }


def _inject_genre_analysis(response: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    wrapped = dict(response)
    data = wrapped.get("data")
    if isinstance(data, dict):
        merged = dict(data)
        merged["genre_analysis"] = payload
        wrapped["data"] = merged
        return wrapped
    wrapped["genre_analysis"] = payload
    return wrapped


def register_analyze_audio_route(
    app: FastAPI,
    verify_api_key: Callable[..., Any],
    wrap_response: Callable[..., Dict[str, Any]],
) -> None:
    """Register ``POST /v1/analyze_audio`` for synchronous signal analysis."""

    @app.post("/v1/analyze_audio")
    async def analyze_audio(
        _: None = Depends(verify_api_key),
        audio_file: UploadFile = File(...),
        sync: str = Form("true"),
        use_demucs: str = Form("true"),
        whisper_model: str = Form("small"),
        whisper_device: str = Form("cpu"),
        device: str = Form("auto"),
        analysis_profile: str = Form("full"),
        candidate_genres: str = Form(""),
    ):
        if not _parse_bool(sync, True):
            raise HTTPException(
                status_code=400,
                detail="Only sync=true is supported for /v1/analyze_audio",
            )

        suffix = Path(audio_file.filename or "audio.bin").suffix or ".bin"
        fd, temp_path = tempfile.mkstemp(prefix="ace_analyze_upload_", suffix=suffix)
        os.close(fd)
        try:
            with open(temp_path, "wb") as file_obj:
                while True:
                    chunk = await audio_file.read(1024 * 1024)
                    if not chunk:
                        break
                    file_obj.write(chunk)
        finally:
            await audio_file.close()

        try:
            parsed_candidate_genres = _parse_candidate_genres(candidate_genres)
            from acestep.analyzer import run_analysis

            loop = asyncio.get_running_loop()
            job = await loop.run_in_executor(
                app.state.executor,
                lambda: run_analysis(
                    temp_path,
                    device=device or "auto",
                    whisper_model=whisper_model or "small",
                    whisper_device=whisper_device or "cpu",
                    use_demucs=_parse_bool(use_demucs, True),
                    analysis_profile=analysis_profile or "full",
                ),
            )
            try:
                if job.error:
                    return wrap_response(None, code=500, error=f"analyze_audio failed: {job.error}")
                response = wrap_response(job.result)
                if parsed_candidate_genres:
                    try:
                        genre_analysis = await loop.run_in_executor(
                            app.state.executor,
                            lambda: _run_candidate_genre_analysis(
                                app,
                                temp_path,
                                parsed_candidate_genres,
                                device or "auto",
                            ),
                        )
                    except Exception as exc:
                        return wrap_response(None, code=500, error=f"genre_analysis failed: {exc}")
                    response = _inject_genre_analysis(response, genre_analysis)
                return response
            finally:
                job.cleanup()
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass

    @app.get("/v1/analyze_audio/{job_id}")
    async def get_analyze_audio_result(job_id: str, _: None = Depends(verify_api_key)):
        return wrap_response(
            None,
            code=404,
            error=f"analyze_audio job lookup is not available for job_id={job_id}; use sync=true",
        )
