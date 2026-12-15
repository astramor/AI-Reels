#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Shared WhisperX CLI construction and SRT/JSON transcript slicing helpers."""

import json
import math
import os
import re
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import srt
from loguru import logger

from core.commands import resolve_venv_binary
from core.time_utils import parse_time_to_seconds

_SERMON_TIME_RE = re.compile(r"\d+(?:\.\d+)?(?::\d+(?:\.\d+)?){0,2}")


def parse_sermon_boundary(value: str, label: str) -> float:
    """Parse and validate a sermon start/end timestamp string into seconds."""
    text = str(value).strip()
    if not _SERMON_TIME_RE.fullmatch(text):
        raise ValueError(f"Ungültige {label}: {value!r}")
    parsed = parse_time_to_seconds(text)
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"Ungültige {label}: {value!r}")
    return parsed


def build_whisperx_cmd(
    video_path: Path,
    output_dir: Path,
    settings_obj: Any,
) -> List[str]:
    """Build the canonical WhisperX CLI command shared by single-video and batch modes."""
    cmd = [
        resolve_venv_binary("whisperx"),
        str(video_path),
        "--model",
        str(settings_obj.whisper_model),
        "--output_dir",
        str(output_dir),
        "--output_format",
        "all",
        "--device",
        str(settings_obj.whisper_device),
        "--compute_type",
        str(settings_obj.whisper_compute_type),
        "--batch_size",
        str(settings_obj.whisper_batch_size),
        "--vad_onset",
        str(settings_obj.vad_onset),
        "--vad_offset",
        str(settings_obj.vad_offset),
    ]
    if getattr(settings_obj, "whisper_language", None):
        cmd.extend(["--language", str(settings_obj.whisper_language)])
    if getattr(settings_obj, "align_model", None):
        cmd.extend(["--align_model", str(settings_obj.align_model)])
    if getattr(settings_obj, "diarization_enabled", False):
        cmd.append("--diarize")
        if getattr(settings_obj, "min_speakers", None):
            cmd.extend(["--min_speakers", str(settings_obj.min_speakers)])
        if getattr(settings_obj, "max_speakers", None):
            cmd.extend(["--max_speakers", str(settings_obj.max_speakers)])
    return cmd


def build_whisperx_env(no_cudnn: bool = False) -> Dict[str, str]:
    """Build the subprocess environment for WhisperX."""
    env = os.environ.copy()
    if no_cudnn:
        env["CT2_USE_CUDNN"] = "0"
    return env


def load_srt_subtitles(path: Path) -> List[srt.Subtitle]:
    return list(srt.parse(Path(path).read_text(encoding="utf-8")))


def slice_whisper_json(
    json_path: Optional[Path], start_sec: float, end_sec: float
) -> Optional[Dict[str, Any]]:
    """Extract word-aligned segments overlapping [start_sec, end_sec]."""
    if not json_path or not Path(json_path).exists():
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception as exc:
        logger.warning(f"Fehler beim Laden von JSON ({json_path}): {exc}")
        return None

    new_segments = []
    s_buf = start_sec - 0.05
    e_buf = end_sec + 0.2

    for seg in data.get("segments", []):
        if seg["end"] < s_buf:
            continue
        if seg["start"] > e_buf:
            continue

        valid_words = [
            w.copy()
            for w in seg.get("words", [])
            if w["end"] > s_buf and w["start"] < e_buf
        ]
        if valid_words:
            new_seg = seg.copy()
            new_seg["words"] = valid_words
            new_seg["start"] = valid_words[0]["start"]
            new_seg["end"] = valid_words[-1]["end"]
            new_seg["text"] = " ".join(w["word"].strip() for w in valid_words)
            new_segments.append(new_seg)

    return {"segments": new_segments}


def slice_srt_subtitles(
    subs: Sequence[srt.Subtitle], start_sec: float, end_sec: float
) -> List[srt.Subtitle]:
    """Return SRT cues overlapping [start_sec - 0.2, end_sec + 0.2]."""
    slice_subs: List[srt.Subtitle] = []
    start_td = timedelta(seconds=start_sec - 0.2)
    end_td = timedelta(seconds=end_sec + 0.2)
    for sub in subs:
        if sub.end > start_td and sub.start < end_td:
            slice_subs.append(
                srt.Subtitle(
                    index=len(slice_subs) + 1,
                    start=sub.start,
                    end=sub.end,
                    content=sub.content,
                )
            )
    return slice_subs


def json_to_srt_subtitles(json_data: Dict[str, Any]) -> List[srt.Subtitle]:
    """Convert WhisperX JSON segments to a list of srt.Subtitle items."""
    slice_subs: List[srt.Subtitle] = []
    for idx, seg in enumerate(json_data.get("segments", []), start=1):
        slice_subs.append(
            srt.Subtitle(
                index=idx,
                start=timedelta(seconds=seg["start"]),
                end=timedelta(seconds=seg["end"]),
                content=seg.get("text", "").strip(),
            )
        )
    return slice_subs
