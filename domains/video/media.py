#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Shared media probing (ffprobe) and background music discovery helpers."""

import json
import math
import random
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from core.commands import run_command


def ffprobe_json(
    path: Path,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Run ffprobe and return parsed streams + format metadata JSON."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-print_format",
        "json",
        str(path),
    ]
    exec_fn = runner or run_command
    result = exec_fn(cmd)
    return json.loads(result.stdout)


def probe_wh(
    path: Path,
    *,
    probe_fn: Optional[Callable[[Path], Dict[str, Any]]] = None,
) -> Tuple[int, int]:
    """Return (width, height) of the first video stream."""
    info = (probe_fn or ffprobe_json)(path)
    for st in info.get("streams", []):
        if st.get("codec_type") == "video":
            return int(st["width"]), int(st["height"])
    raise RuntimeError("Konnte Video-Breite/Höhe nicht ermitteln")


def probe_duration(
    path: Path,
    *,
    probe_fn: Optional[Callable[[Path], Dict[str, Any]]] = None,
    runner: Optional[Callable[..., Any]] = None,
) -> float:
    """Return the source media duration in seconds via ffprobe."""
    if probe_fn is not None:
        info = probe_fn(path)
    elif runner is not None:
        info = ffprobe_json(path, runner=runner)
    else:
        info = ffprobe_json(path)
    duration = info.get("format", {}).get("duration")
    if duration is None:
        for st in info.get("streams", []):
            if st.get("codec_type") == "video" and st.get("duration") is not None:
                duration = st["duration"]
                break
    if duration is None:
        raise RuntimeError("Konnte Video-Dauer nicht ermitteln")
    duration = float(duration)
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError(f"Ungültige Video-Dauer: {duration!r}")
    return duration


def get_random_music(music_dir: Optional[Path]) -> Optional[Path]:
    """Return a random audio track from music_dir, or None if unavailable."""
    if not music_dir:
        return None
    directory = Path(music_dir)
    if not directory.exists():
        return None
    songs = (
        list(directory.glob("*.mp3"))
        + list(directory.glob("*.wav"))
        + list(directory.glob("*.m4a"))
    )
    if not songs:
        return None
    return random.choice(songs)
