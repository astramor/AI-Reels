#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import math
import os
import re
import shlex
import shutil
import signal
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import srt
import yaml
from loguru import logger

from core.artifacts import RunWorkspace, build_reel_filename, slugify_identifier
from core.commands import (
    ProcessRegistry,
    redact_command,
    run_command,
    warn_deprecated_api_key_flags,
)
from core.config import SETTINGS_ALIASES, Settings, load_dotenv_into_environ, settings
from core.llm_client import UnifiedLLM
from core.logging_setup import attach_file_log_sink, setup_logging
from core.span_contract import (
    ClipSpan,
    SpanValidationError,
    ensure_no_finalized_overlap,
    parse_finalized_flag,
    validate_span,
)
from core.time_utils import parse_time_to_seconds
from domains.highlights.parser import HighlightParser
from domains.transcription.whisperx_runner import (
    build_whisperx_cmd,
    build_whisperx_env,
    json_to_srt_subtitles as json_to_srt,
    load_srt_subtitles as load_srt_file,
    slice_srt_subtitles as get_srt_slice,
    slice_whisper_json as get_json_slice,
)
from domains.video.media import probe_duration as _probe_duration
from video_highlight_pipeline_smart import render_prepared_clips, run_smart_pipeline

# --- Logging Configuration ---
LOG_DIR = Path("output") / "_batch_logs"


def configure_logging(log_dir: Path = None, *, verbose: bool = False) -> None:
    """Konfiguriert Konsolen- und optionales Datei-Logging erst beim CLI-Start (nicht beim Import)."""
    log_file = (Path(log_dir) / "batch_{time}.log") if log_dir is not None else None
    setup_logging(verbose=verbose, log_file=log_file, intercept_stdlib=True)

VIDEO_ONLY_EXTS = {".mp4", ".mov", ".mkv", ".m4v", ".avi", ".webm"}
AUDIO_ONLY_EXTS = {".mp3", ".wav"}
VIDEO_EXTS = VIDEO_ONLY_EXTS | AUDIO_ONLY_EXTS


def signal_handler(sig, frame):
    """
    Abbruch-Handler für SIGINT und SIGTERM.
    Beendet alle laufenden Subprozesse.
    """
    signame = signal.Signals(sig).name
    logger.warning(f"🛑 Abbruch durch {signame} empfangen...")
    ProcessRegistry.terminate_all()
    logger.info("👋 Programm beendet.")
    sys.exit(0)


def register_signal_handlers() -> None:
    """Registriert SIGINT/SIGTERM-Handler für den CLI-Betrieb."""
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)


def run(cmd, *, env=None, dry_run=False, cwd=None, timeout=None):
    safe_cmd = redact_command([str(c) for c in cmd])
    if dry_run:
        logger.info(f"▶ (DRY-RUN) {' '.join(shlex.quote(c) for c in safe_cmd)}")
        return 0
    
    try:
        logger.info(f"▶ {' '.join(shlex.quote(c) for c in safe_cmd)}")
        if env and env.get("CT2_USE_CUDNN") == "0":
            logger.debug("  (ENV) CT2_USE_CUDNN=0")
            
        run_command(cmd, cwd=cwd, env=env, capture_output=False, timeout=timeout)
        return 0
    except Exception as e:
        logger.error(f"❌ Command failed: {e}")
        raise SystemExit(1)


# --- Helper ---

def parse_highlights_md(md_path: Path):
    if not md_path.exists():
        return []
    parser = HighlightParser()
    highlights = parser.load_highlights_from_md(md_path)
    spans = []
    for h in highlights:
        spans.append({
            "start": h.start,
            "end": h.end if h.end is not None else (h.start + 60),
            "title": h.label,
            "finalized": h.finalized,
        })
    ensure_no_finalized_overlap(spans)
    return spans


def parse_spans_json(json_path: Path):
    """Parse reel_spans.json (or a HighlightPayload) into numeric spans."""
    if not json_path.exists():
        return []
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        logger.warning(f"Fehler beim Parsen der Spans-JSON: {e}")
        return []

    items = data.get("highlights", data) if isinstance(data, dict) else data
    # Legacy fallback rule:
    # - reel_spans.json without metadata -> finalized
    # - any other artifact without metadata -> candidate
    # Explicit finalized metadata always wins, even after renaming/copying.
    legacy_finalized = json_path.name == "reel_spans.json"
    spans = []
    for item in items:
        if not isinstance(item, dict):
            continue
        start_val = item.get("start", 0.0)
        end_val = item.get("end", parse_time_to_seconds(start_val) + 60.0)
        try:
            finalized = parse_finalized_flag(
                item.get("finalized"), legacy_finalized
            )
        except SpanValidationError as e:
            logger.warning(
                f"⚠️ Span mit Start {start_val!r} verworfen: {e}"
            )
            continue
        spans.append({
            "start": parse_time_to_seconds(start_val),
            "end": parse_time_to_seconds(end_val),
            "title": item.get("title", "Highlight"),
            "finalized": finalized,
            "reel_id": item.get("reel_id"),
            "filename": item.get("filename"),
        })
    ensure_no_finalized_overlap(spans)
    return spans


def probe_media_duration(video_path: Path) -> float:
    """Return the source media duration in seconds via ffprobe."""
    return _probe_duration(video_path, runner=run_command)


def get_times_from_srt(subs):
    if not subs:
        return None, None
    return subs[0].start.total_seconds(), subs[-1].end.total_seconds()


def sanitize_stem(raw_stem: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", raw_stem)


def _find_whisper_artifact(
    out_dir: Path, stem: str, suffix: str, raw_stem: str = None
):
    candidates = [out_dir / f"{stem}{suffix}"]
    if raw_stem and raw_stem != stem:
        candidates.append(out_dir / f"{raw_stem}{suffix}")
    for cand in candidates:
        if cand.exists():
            return cand
    if out_dir.exists():
        for cand in sorted(out_dir.glob(f"*{suffix}")):
            if sanitize_stem(cand.stem) == stem:
                return cand
    return None


def find_whisper_json(out_dir: Path, stem: str, raw_stem: str = None) -> Path:
    return _find_whisper_artifact(out_dir, stem, ".json", raw_stem=raw_stem)


def find_whisper_srt(out_dir: Path, stem: str, raw_stem: str = None) -> Path:
    return _find_whisper_artifact(out_dir, stem, ".srt", raw_stem=raw_stem)


def _sync_render_settings_from_args(args) -> None:
    """Sync CLI/Namespace render overrides into the shared Pydantic settings."""
    if args is None:
        return
    explicit_keys = getattr(args, "_explicit_keys", None)
    for key, value in vars(args).items():
        if key.startswith("_"):
            continue
        if explicit_keys is not None and key not in explicit_keys:
            continue
        target = SETTINGS_ALIASES.get(key, key)
        if hasattr(settings, target) and value not in (None, ""):
            setattr(settings, target, value)


def render_clip(item, vid, reels_out, summ_dir, stem, args, workspace=None):
    """
    Rendert einen einzelnen Clip direkt in-process über die Smart-Pipeline.
    Alle CLI-/YAML-Settings (CRF, Preset, Blur-BG, Face-Tracking, Audio, Overlay)
    bleiben über ``core.config.settings`` erhalten.
    """
    idx = item["idx"]
    current_start = item["start"]
    current_end = item["end"]
    final_srt_arg = item.get("final_srt_arg")
    final_json_arg = item.get("final_json_arg")

    if getattr(args, "dry_run", False):
        logger.info(
            f"▶ (DRY-RUN) Render Clip {idx:02d}: '{item['title']}' "
            f"[{current_start:.2f}s -> {current_end:.2f}s] -> {reels_out}"
        )
        return None

    tmp_span_json = Path(summ_dir) / f"tmp_span_{idx}.json"
    try:
        span_entry = {
            "title": item["title"],
            "start": current_start,
            "end": current_end,
            "reason": item.get("reason", "Batch clip"),
            "finalized": item.get("finalized", True),
        }
        if item.get("reel_id"):
            span_entry["reel_id"] = item["reel_id"]
        if item.get("filename"):
            span_entry["filename"] = item["filename"]
        payload = {"highlights": [span_entry]}
        tmp_span_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        logger.info(f"🎬 Starte Rendering für Clip {idx}: {item['title']}")
        pipeline_kwargs = {
            "video_path": Path(vid),
            "spans_json": tmp_span_json,
            "srt_input": Path(final_srt_arg) if final_srt_arg else None,
            "out_dir": Path(reels_out),
            "transcription_json": Path(final_json_arg) if final_json_arg else None,
            "music_dir": Path(args.music_dir) if getattr(args, "music_dir", None) else None,
            "subtitles": Path(final_srt_arg) if final_srt_arg else None,
            "force_rebuild": bool(getattr(args, "force", False)),
            "prefix": f"{stem}_",
            "clip_index": idx,
        }
        if workspace is not None:
            pipeline_kwargs["workspace"] = workspace
        run_smart_pipeline(**pipeline_kwargs)
        logger.info(f"✅ Clip {idx} erfolgreich gerendert.")
    except Exception as e:
        logger.error(f"❌ Fehler beim Rendern von Clip {idx}: {e}")
        raise
    finally:
        if tmp_span_json.exists():
            tmp_span_json.unlink()


_DEFAULT_RENDER_CLIP = render_clip


def process_pre_cuts(
    raw_dir: Path,
    input_dir: Path,
    manifest_path: Path,
    out_whisper_root: Path,
    force: bool = False,
):
    if not manifest_path.exists():
        return
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    windows = data.get("sermon_windows", {})
    if not windows:
        return
    sanitized_windows = {sanitize_stem(str(k)): v for k, v in windows.items()}
    raw_dir.mkdir(parents=True, exist_ok=True)
    input_dir.mkdir(parents=True, exist_ok=True)
    for vid in raw_dir.glob("*"):
        if vid.suffix.lower() not in VIDEO_EXTS:
            continue
        stem = sanitize_stem(vid.stem)
        entry = (
            windows.get(vid.stem)
            or windows.get(stem)
            or sanitized_windows.get(stem)
        )
        if entry:
            start_str = entry.get("start", "00:00:00")
            end_str = entry.get("end", None)
            if not end_str:
                continue
            # Frame-accurate MP4 pre-cut avoids keyframe stream-copy drift while
            # keeping the video stream intact for face tracking and 9:16 rendering.
            target_file = input_dir / f"{vid.stem}.mp4"
            if target_file.exists() and not force:
                continue
            s_sec = parse_time_to_seconds(start_str)
            e_sec = parse_time_to_seconds(end_str)
            duration = e_sec - s_sec
            if duration <= 0:
                continue
            logger.info(f"✂️  Schneide Predigt: {stem} (Start: {start_str}, Dauer: {duration}s)")

            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-ss", str(start_str), "-to", str(end_str), "-i", str(vid),
                "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                str(target_file),
            ]
            run(cmd)
            whisper_dir = out_whisper_root / stem
            if whisper_dir.exists():
                shutil.rmtree(whisper_dir)


def setup_argparse(defaults):
    base = Settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--raw_dir", default=str(base.raw_dir))
    ap.add_argument("--input_dir", required=False)
    ap.add_argument("--out_root", default=str(base.out_root))
    ap.add_argument("--run-tag", default=None)
    ap.add_argument("--manifest", default=str(base.manifest_path))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")

    ap.add_argument("--whisper", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--whisper-model", default=base.whisper_model)
    ap.add_argument("--whisper-device", default="cuda")
    ap.add_argument("--whisper-batch-size", type=int, default=base.whisper_batch_size)
    ap.add_argument("--whisper-language", default=base.whisper_language)
    ap.add_argument("--whisper-compute-type", default="float16")
    ap.add_argument("--whisper-vad", action=argparse.BooleanOptionalAction, default=base.whisper_vad)
    ap.add_argument("--no-cudnn", action="store_true")

    ap.add_argument("--summarizer-script", default=base.summarizer_script)
    ap.add_argument("--summarizer-preset", default=base.summarizer_preset)
    ap.add_argument("--summarizer-timeout", type=int, default=base.summarizer_timeout)
    ap.add_argument("--strict-snap-tol", type=int, default=base.strict_snap_tol)
    ap.add_argument("--min-gap-sec", type=int, default=base.min_gap_sec)
    ap.add_argument("--max-highlights", type=int, default=base.max_highlights)
    ap.add_argument("--sermon-start")
    ap.add_argument("--sermon-end")
    ap.add_argument("--auto-sermon", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--verify-sermon-bounds", action=argparse.BooleanOptionalAction, default=base.verify_sermon_bounds)
    ap.add_argument("--min-sermon-minutes", type=int, default=10)
    ap.add_argument("--fix-spelling", action=argparse.BooleanOptionalAction, default=base.fix_spelling)
    ap.add_argument("--spelling-mode", choices=("off", "clips", "sermon"), default=None)

    ap.add_argument("--build-spans", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--spans-script", default=base.spans_script)
    ap.add_argument("--target-count", type=int, default=base.target_count)
    ap.add_argument("--span-min", type=int, default=base.span_min)
    ap.add_argument("--span-max", type=int, default=base.span_max)
    ap.add_argument("--span-target-min", type=int, default=base.span_target_min)
    ap.add_argument("--span-target-max", type=int, default=base.span_target_max)
    ap.add_argument("--title-min", type=int, default=base.title_min)
    ap.add_argument("--title-max", type=int, default=base.title_max)
    ap.add_argument("--end-boundary", default=base.end_boundary)
    ap.add_argument("--end-forward-tol", type=int, default=base.end_forward_tol)
    ap.add_argument("--llm-titles", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--church-yaml", default="besuchen.md")

    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--llm-provider", default=None)
    ap.add_argument("--llm-fallback-provider", default=None)
    ap.add_argument("--gemini-api-key", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--openrouter-api-key", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--openai-api-key", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--gemini-model", default=None)
    ap.add_argument("--openai-base-url", default=None)
    ap.add_argument("--openrouter-base-url", default=None)
    ap.add_argument("--ollama-host", default=None)
    ap.add_argument("--title-model", default=None)
    ap.add_argument("--scoring-model", default=None)
    ap.add_argument("--cutting-model", default=None)
    ap.add_argument("--caption-model", default=None)

    ap.add_argument("--render", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--confirm-spans", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--confirm-subtitles", action=argparse.BooleanOptionalAction, default=False)

    ap.add_argument("--reel", action=argparse.BooleanOptionalAction, default=base.reel)
    ap.add_argument("--loudnorm", action=argparse.BooleanOptionalAction, default=base.loudnorm)
    ap.add_argument("--fade-in", action=argparse.BooleanOptionalAction, default=base.fade_in)
    ap.add_argument("--fade-in-sec", type=float, default=base.fade_in_sec)
    ap.add_argument("--fade-out", action=argparse.BooleanOptionalAction, default=base.fade_out)
    ap.add_argument("--fade-sec", type=float, default=base.fade_sec)
    ap.add_argument("--overlay-title", action=argparse.BooleanOptionalAction, default=base.overlay_title)
    ap.add_argument("--overlay-fontsize", type=int, default=base.overlay_fontsize)
    ap.add_argument("--overlay-margin-top", type=int, default=base.overlay_margin_top)
    ap.add_argument("--subtitle-fontsize", type=int, default=base.subtitle_fontsize)
    ap.add_argument("--subtitle-style", default=base.subtitle_style)
    ap.add_argument("--export-srt", action=argparse.BooleanOptionalAction, default=base.export_srt)
    ap.add_argument("--reencode", action=argparse.BooleanOptionalAction, default=base.reencode)
    ap.add_argument("--nvenc", action=argparse.BooleanOptionalAction, default=base.nvenc)
    ap.add_argument("--crf", type=int, default=base.ffmpeg_crf)
    ap.add_argument("--preset", default=base.ffmpeg_preset)
    ap.add_argument("--audio-bitrate", default=base.ffmpeg_audio_bitrate)
    ap.add_argument("--blur-bg", action=argparse.BooleanOptionalAction, default=base.blur_bg)

    ap.add_argument("--color-grade", action=argparse.BooleanOptionalAction, default=base.color_grade)
    ap.add_argument("--music-dir")
    ap.add_argument("--music-volume", type=float)
    ap.add_argument("--ducking-threshold", type=float, default=base.ffmpeg_ducking_threshold)
    ap.add_argument("--ducking-ratio", type=float, default=base.ffmpeg_ducking_ratio)
    ap.add_argument("--ducking-attack", type=float, default=base.ffmpeg_ducking_attack)
    ap.add_argument("--ducking-release", type=float, default=base.ffmpeg_ducking_release)

    ap.add_argument("--preroll", type=float, default=base.preroll)
    ap.add_argument("--postroll", type=float, default=base.postroll)
    ap.add_argument("--max-window", type=float, default=base.max_window)
    ap.add_argument("--srt-min-first", type=float, default=base.srt_min_first)

    ap.add_argument("--face-center", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--face-track", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--face-sample-rate", type=float, default=base.face_sample_rate)
    ap.add_argument("--face-min-conf", type=float, default=base.face_min_conf)
    ap.add_argument("--face-smooth-sec", type=float, default=base.face_smooth_sec)
    ap.add_argument("--face-keys", type=int, default=base.face_keys)
    ap.add_argument("--face-detect-on-start", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--face-first-robust", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--face-first-range", type=float, default=base.face_first_range)
    ap.add_argument("--face-first-grid", type=float, default=base.face_first_grid)
    ap.add_argument("--face-first-steps", type=int, default=base.face_first_steps)
    ap.add_argument("--face-first-sample-rate", type=float, default=base.face_first_sample_rate)
    ap.add_argument("--face-use-pose-fallback", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--face-forward-probe", type=float, default=base.face_forward_probe)
    ap.add_argument("--fallback-third", default="none")
    ap.set_defaults(**defaults)
    return ap


def explicit_cli_args(argv: list[str]) -> dict:
    """Return only the CLI options that were explicitly supplied in argv."""
    probe = setup_argparse({})
    probe.argument_default = argparse.SUPPRESS
    probe._defaults.clear()
    for action in probe._actions:
        if action.dest != "help":
            action.default = argparse.SUPPRESS
    return vars(probe.parse_args(argv))


def execute_transcription(vid, stem, out_whisper_dir, args):
    logger.info("Starte WhisperX...")
    w_cmd = build_whisperx_cmd(Path(vid), Path(out_whisper_dir), settings)
    env = build_whisperx_env(no_cudnn=bool(getattr(args, "no_cudnn", False)))
    run(w_cmd, env=env, dry_run=args.dry_run)


def _build_llm_subprocess_env(args) -> dict:
    """Build subprocess environment with isolated LLM credentials and endpoints."""
    sub_env = os.environ.copy()
    env_map = (
        ("gemini_api_key", "GEMINI_API_KEY"),
        ("openrouter_api_key", "OPENROUTER_API_KEY"),
        ("openai_api_key", "OPENAI_API_KEY"),
        ("openai_base_url", "OPENAI_BASE_URL"),
        ("openrouter_base_url", "OPENROUTER_BASE_URL"),
        ("ollama_host", "OLLAMA_HOST"),
        ("llm_fallback_provider", "LLM_FALLBACK_PROVIDER"),
    )
    for attr, env_name in env_map:
        val = getattr(args, attr, None)
        if val:
            sub_env[env_name] = str(val)
    return sub_env


def execute_summarizer(srt_file, summ_dir, predigt_srt, defaults, args):
    if (
        not isinstance(args.max_highlights, int)
        or isinstance(args.max_highlights, bool)
        or args.max_highlights <= 0
    ):
        raise ValueError("--max-highlights muss eine positive Ganzzahl sein")

    logger.info("Starte Summarizer...")
    s_cmd = [
        sys.executable,
        args.summarizer_script,
        "--srt",
        str(srt_file),
        "--out_dir",
        str(summ_dir),
        "--export-sermon-srt",
        str(predigt_srt),
    ]
    if args.fix_spelling:
        s_cmd.append("--fix-spelling")
    if args.auto_sermon:
        s_cmd += [
            "--auto-sermon",
            "--min-sermon-minutes",
            str(args.min_sermon_minutes),
        ]
    if args.llm_provider:
        s_cmd += ["--llm-provider", args.llm_provider]
    sub_env = _build_llm_subprocess_env(args)
    if getattr(args, "config", None):
        s_cmd += ["--config", str(args.config)]

    provider = (args.llm_provider or settings.llm_provider).lower()
    if provider in ("gemini", "gemini-api") and args.gemini_model:
        s_cmd += ["--model", args.gemini_model]
    elif args.llm_model:
        s_cmd += ["--model", args.llm_model]

    if args.sermon_start:
        s_cmd += ["--sermon-start", args.sermon_start]
    if args.sermon_end:
        s_cmd += ["--sermon-end", args.sermon_end]

    s_cmd += ["--max-highlights", str(args.max_highlights)]
    if args.strict_snap_tol:
        s_cmd += ["--strict-snap-tol", str(args.strict_snap_tol)]

    if "summarizer_preset" in defaults:
        s_cmd += ["--preset", defaults["summarizer_preset"]]
    summarizer_timeout = getattr(args, "summarizer_timeout", None)
    if summarizer_timeout:
        s_cmd += ["--timeout", str(summarizer_timeout)]
    if getattr(args, "force", False):
        s_cmd.append("--force")
    run(s_cmd, env=sub_env, dry_run=args.dry_run, timeout=summarizer_timeout)


def execute_span_builder(
    hl_md,
    predigt_srt,
    spans_md,
    spans_json,
    args,
    transcription_json=None,
    captions_out=None,
    preview_out=None,
):
    logger.info("Berechne Spans & Titel...")
    b_cmd = [
        sys.executable,
        args.spans_script,
        "--highlights",
        str(hl_md),
        "--srt",
        str(predigt_srt),
        "--out-md",
        str(spans_md),
        "--out-json",
        str(spans_json),
        "--target-count",
        str(args.target_count),
        "--target-min",
        str(args.span_min),
        "--target-max",
        str(args.span_max),
        "--title-min",
        str(args.title_min),
        "--title-max",
        str(args.title_max),
    ]
    if captions_out is not None:
        b_cmd += ["--captions-out", str(captions_out)]
    if preview_out is not None:
        b_cmd += ["--preview-out", str(preview_out)]
    if getattr(args, "min_gap_sec", None) is not None:
        b_cmd += ["--min-gap-sec", str(args.min_gap_sec)]
    if getattr(args, "span_target_min", None) is not None:
        b_cmd += ["--span-target-min", str(args.span_target_min)]
    if getattr(args, "span_target_max", None) is not None:
        b_cmd += ["--span-target-max", str(args.span_target_max)]
    if getattr(args, "spelling_mode", None) is not None:
        b_cmd += ["--spelling-mode", str(args.spelling_mode)]
    if getattr(args, "llm_provider", None):
        b_cmd += ["--llm-provider", args.llm_provider]
    if getattr(args, "llm_model", None):
        b_cmd += ["--llm-model", args.llm_model]
    if getattr(args, "gemini_model", None):
        b_cmd += ["--gemini-model", args.gemini_model]
    sub_env = _build_llm_subprocess_env(args)
    if getattr(args, "config", None):
        b_cmd += ["--config", str(args.config)]
    for step_flag, attr in (
        ("--title-model", "title_model"),
        ("--scoring-model", "scoring_model"),
        ("--cutting-model", "cutting_model"),
        ("--caption-model", "caption_model"),
    ):
        val = getattr(args, attr, None)
        if val:
            b_cmd += [step_flag, str(val)]
    if transcription_json and Path(transcription_json).exists():
        b_cmd += ["--transcription-json", str(transcription_json)]
    if args.llm_titles:
        b_cmd.append("--llm-titles")
    else:
        b_cmd.append("--no-llm")
    if args.church_yaml:
        b_cmd += ["--church-yaml", str(args.church_yaml)]
    if getattr(args, "force", False):
        b_cmd.append("--force")
    run(b_cmd, env=sub_env, dry_run=args.dry_run)


def execute_render_orchestration(
    vid,
    stem,
    summ_dir,
    json_file,
    predigt_srt,
    spans_json,
    out_reels,
    args,
    workspace=None,
):
    corrected_json = summ_dir / "transcription_corrected.json"
    if corrected_json.exists():
        logger.info(f"✍️  Nutze korrigierte Wort-JSON für Karaoke: {corrected_json.name}")
        json_file = corrected_json

    try:
        spans_content = parse_spans_json(spans_json)
    except SpanValidationError as e:
        logger.error(f"❌ Spans-JSON ungültig: {e}")
        return

    reels_out = workspace.deliverables_dir if workspace is not None else (out_reels / stem)
    reels_out.mkdir(parents=True, exist_ok=True)

    render_queue = []
    all_subs = load_srt_file(predigt_srt)

    try:
        media_duration = probe_media_duration(vid)
    except Exception as e:
        logger.warning(f"⚠️ ffprobe-Dauer nicht ermittelbar: {e}")
        proxy = all_subs[-1].end.total_seconds() if all_subs else None
        if proxy is not None and math.isfinite(proxy) and proxy > 0:
            logger.warning(
                f"⚠️ Nutze SRT-Ende als Mediendauer-Proxy: {proxy:.3f}s"
            )
            media_duration = proxy
        else:
            logger.warning(
                "⚠️ Mediendauer unbekannt; keine Media-Boundary-Prüfung"
            )
            media_duration = None

    for idx, span in enumerate(spans_content, 1):
        try:
            validated = validate_span(
                ClipSpan(
                    start=span["start"],
                    end=span["end"],
                    title=span["title"],
                    finalized=span.get("finalized", True),
                ),
                media_duration=media_duration,
                min_duration=settings.span_min,
                max_duration=settings.max_window,
            )
        except SpanValidationError as e:
            logger.warning(f"⚠️ Clip {idx} verworfen: {e}")
            continue

        c_start = validated.start
        c_end = validated.end
        label = validated.title
        temp_srt_path = summ_dir / f"temp_edit_reel_{idx}.srt"
        temp_json_path = summ_dir / f"temp_edit_reel_{idx}.json"

        if args.confirm_subtitles:
            if json_file:
                mini_json = get_json_slice(json_file, c_start, c_end)
                if mini_json:
                    with open(temp_json_path, "w", encoding="utf-8") as f:
                        json.dump(mini_json, f, indent=2, ensure_ascii=False)
                    slice_subs = json_to_srt(mini_json)
                    temp_srt_path.write_text(srt.compose(slice_subs), encoding="utf-8")
            else:
                slice_subs = get_srt_slice(all_subs, c_start, c_end)
                temp_srt_path.write_text(srt.compose(slice_subs), encoding="utf-8")

        render_queue.append({
            "idx": idx,
            "label": label,
            "start": c_start,
            "end": c_end,
            "temp_srt": temp_srt_path,
            "temp_json": temp_json_path,
            "title": label,
            "finalized": validated.finalized,
            "reel_id": span.get("reel_id") or f"reel_{idx:02d}",
            "filename": span.get("filename") or build_reel_filename(idx, label),
        })

    if args.confirm_subtitles:
        if sys.stdin.isatty():
            print(f"\n✋ PAUSE: 'Endkontrolle' für {len(render_queue)} Clips. ENTER zum Rendern...")
            input()
        else:
            logger.warning(
                "Nicht-interaktive Konsole erkannt – überspringe 'confirm_subtitles'-Pause."
            )

    # Final logic for each item before rendering.
    # Finalized spans keep their authoritative boundaries; edited subtitle
    # files may change the subtitle payload, but not the clip boundaries.
    for item in render_queue:
        current_start = item["start"]
        current_end = item["end"]
        final_srt_arg = str(predigt_srt)
        final_json_arg = str(json_file) if json_file else ""

        if args.confirm_subtitles:
            if json_file and item["temp_json"].exists():
                with open(item["temp_json"], "r", encoding="utf-8") as f:
                    edited_json = json.load(f)
                if edited_json and edited_json.get("segments"):
                    if not item["finalized"]:
                        current_start = edited_json["segments"][0]["start"]
                        current_end = edited_json["segments"][-1]["end"]
                    new_subs = json_to_srt(edited_json)
                    item["temp_srt"].write_text(srt.compose(new_subs), encoding="utf-8")
                    final_srt_arg = str(item["temp_srt"])
                    final_json_arg = str(item["temp_json"])
            elif item["temp_srt"].exists():
                edited_subs = load_srt_file(item["temp_srt"])
                if edited_subs:
                    if not item["finalized"]:
                        ns, ne = get_times_from_srt(edited_subs)
                        if ns is not None:
                            current_start, current_end = ns, ne
                    final_srt_arg = str(item["temp_srt"])

        item["start"] = current_start
        item["end"] = current_end
        item["final_srt_arg"] = final_srt_arg
        item["final_json_arg"] = final_json_arg

    # Sync CLI/Namespace render settings once before parallel worker threads start.
    _sync_render_settings_from_args(args)

    logger.info(f"🚀 Starte paralleles Rendering (Max Parallel: {settings.max_parallel_renders})...")

    failed_clips = []
    try:
        if (
            workspace is not None
            and not getattr(args, "dry_run", False)
            and render_clip is _DEFAULT_RENDER_CLIP
        ):
            rendered = render_prepared_clips(
                video_path=Path(vid),
                clip_items=render_queue,
                workspace=workspace,
                music_dir=Path(args.music_dir) if getattr(args, "music_dir", None) else None,
                force_rebuild=bool(getattr(args, "force", False)),
            )
            logger.info(f"🏁 Rendering abgeschlossen: {len(rendered)}/{len(render_queue)} Clips erfolgreich.")
            summ_captions = Path(summ_dir) / "reels_content.md"
            if summ_captions.exists() and not workspace.captions_md_path.exists():
                workspace.sync_social_copy(summ_captions)
        else:
            with ThreadPoolExecutor(max_workers=settings.max_parallel_renders) as executor:
                future_to_idx = {
                    (
                        executor.submit(
                            render_clip, item, vid, reels_out, summ_dir, stem, args, workspace=workspace
                        )
                        if workspace is not None
                        else executor.submit(
                            render_clip, item, vid, reels_out, summ_dir, stem, args
                        )
                    ): item["idx"]
                    for item in render_queue
                }
                for future, clip_idx in future_to_idx.items():
                    try:
                        future.result()
                    except Exception as exc:
                        failed_clips.append((clip_idx, str(exc)))
                        logger.error(f"❌ Clip {clip_idx} endgültig fehlgeschlagen: {exc}")
            succeeded = len(render_queue) - len(failed_clips)
            logger.info(f"🏁 Rendering abgeschlossen: {succeeded}/{len(render_queue)} Clips erfolgreich.")
            if workspace is not None and not getattr(args, "dry_run", False):
                expected_names = [item["filename"] for item in render_queue if item.get("filename")]
                workspace.prune_stale_deliverables(expected_names)
                summ_captions = Path(summ_dir) / "reels_content.md"
                if summ_captions.exists() and not workspace.captions_md_path.exists():
                    workspace.sync_social_copy(summ_captions)
    finally:
        for item in render_queue:
            for temp_key in ("temp_srt", "temp_json"):
                temp_path = item.get(temp_key)
                if temp_path and Path(temp_path).exists():
                    try:
                        Path(temp_path).unlink()
                    except OSError as exc:
                        logger.warning(
                            f"Konnte temporäre Datei {temp_path} nicht löschen: {exc}"
                        )


def main():
    configure_logging()
    register_signal_handlers()
    load_dotenv_into_environ()

    conf_parser = argparse.ArgumentParser(add_help=False)
    conf_parser.add_argument("--config", default="config.yaml")
    known, _ = conf_parser.parse_known_args()

    cfg_path = Path(known.config)
    effective = Settings.from_yaml(cfg_path)

    # Build argparse defaults from effective Settings (env > .env > YAML > defaults)
    # so orchestration flags and subprocess handoffs never revert to raw YAML.
    cli_defaults = {}
    for field_name in Settings.model_fields:
        val = getattr(effective, field_name)
        if isinstance(val, Path):
            val = "" if str(val) in ("", ".") else str(val)
        cli_defaults[field_name] = val
    for yaml_key, field_name in SETTINGS_ALIASES.items():
        if field_name in cli_defaults:
            cli_defaults[yaml_key] = cli_defaults[field_name]

    ap = setup_argparse(cli_defaults)
    args = ap.parse_args()
    warn_deprecated_api_key_flags(args, warn_fn=logger.warning)

    # Precedence: CLI > env > .env > YAML > defaults.
    for field_name in Settings.model_fields:
        setattr(settings, field_name, getattr(effective, field_name))

    explicit = explicit_cli_args(sys.argv[1:])
    args._explicit_keys = set(explicit.keys())
    for key, value in explicit.items():
        target = SETTINGS_ALIASES.get(key, key)
        if hasattr(settings, target) and value not in (None, ""):
            setattr(settings, target, value)

    defaults = {"summarizer_preset": settings.summarizer_preset}

    if args.dry_run:
        preflight = UnifiedLLM.from_settings(settings).preflight_check()
        logger.info(
            f"🤖 LLM Preflight: {preflight['provider']} / {preflight['model']} "
            f"(Endpoint: {preflight['base_url']}, Key: {preflight['api_key_source']})"
        )
        for step_name, step_info in preflight.get("steps", {}).items():
            logger.info(
                f"   ↳ Step '{step_name}': {step_info['provider']} / {step_info['model']} "
                f"(Key: {step_info['api_key_source']})"
            )
        for err in preflight.get("errors", []):
            logger.warning(f"⚠️ LLM Config Hinweis: {err}")

    if not args.input_dir:
        logger.error("❌ Fehler: 'input_dir' fehlt!")
        sys.exit(1)

    inp = Path(args.input_dir).resolve()
    raw_inp = Path(args.raw_dir).resolve()
    out_root = Path(args.out_root).resolve() if args.out_root else Path("output").resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    batch_log_dir = out_root / "_batch_logs"
    batch_log_dir.mkdir(parents=True, exist_ok=True)
    attach_file_log_sink(batch_log_dir / "batch_{time}.log", level="INFO")

    if args.manifest:
        # Preserve manifest pre-cut workflow; clear stale transcription folder on rebuild
        process_pre_cuts(raw_inp, inp, Path(args.manifest), out_root / "_precut_cache", args.force)

    raw_files = sorted([f for f in inp.iterdir() if f.suffix.lower() in VIDEO_EXTS])
    files_by_stem = {}
    for f in raw_files:
        stem_key = slugify_identifier(f.stem, max_len=48)
        existing = files_by_stem.get(stem_key)
        if existing is None or (
            existing.suffix.lower() in AUDIO_ONLY_EXTS
            and f.suffix.lower() in VIDEO_ONLY_EXTS
        ):
            files_by_stem[stem_key] = f
    files = list(files_by_stem.values())
    logger.info(f"Verarbeite {len(files)} Videos -> {out_root}...")

    batch_summary = []
    for vid in files:
        ws = RunWorkspace(
            out_root=out_root,
            video_path=vid,
            force_rebuild=args.force,
            run_tag=getattr(args, "run_tag", None),
        )
        if getattr(args, "run_tag", None):
            base_ws = RunWorkspace(out_root=out_root, video_path=vid)
            ws.link_or_copy_transcription_from(base_ws)

        stem = ws.video_slug
        per_video_sink = attach_file_log_sink(ws.pipeline_log_path, level="INFO")
        video_status = "SUCCESS"
        video_error = None
        try:
            logger.info(f"=== {stem} ({ws.root_dir}) ===")

            json_file = find_whisper_json(ws.transcription_dir, stem, raw_stem=vid.stem)
            srt_file = find_whisper_srt(ws.transcription_dir, stem, raw_stem=vid.stem)

            if args.whisper:
                if not (json_file and srt_file) or args.force:
                    execute_transcription(vid, stem, ws.transcription_dir, args)
                    json_file = find_whisper_json(ws.transcription_dir, stem, raw_stem=vid.stem)
                    srt_file = find_whisper_srt(ws.transcription_dir, stem, raw_stem=vid.stem)
                else:
                    logger.info("✅ Whisper Daten vorhanden.")

            if not srt_file:
                video_status = "SKIPPED_NO_SRT"
                continue

            summ_dir = ws.editorial_dir
            hl_json = ws.highlights_json_path
            predigt_srt = ws.transcription_dir / f"{stem}_predigt.srt"

            if not (hl_json.exists() and predigt_srt.exists()) or args.force:
                execute_summarizer(srt_file, summ_dir, predigt_srt, defaults, args)

            if not predigt_srt.exists() and srt_file.exists():
                logger.info(f"⚠️ ACHTUNG: '{predigt_srt.name}' wurde nicht erstellt. Nutze Fallback.")
                shutil.copy(srt_file, predigt_srt)

            spans_md = ws.spans_md_path
            spans_json = ws.spans_json_path

            if args.build_spans:
                if not spans_json.exists() or args.force:
                    execute_span_builder(
                        hl_json,
                        predigt_srt,
                        spans_md,
                        spans_json,
                        args,
                        transcription_json=json_file,
                        captions_out=ws.captions_md_path,
                        preview_out=ws.preview_html_path,
                    )
                else:
                    logger.info("ℹ️  Spans vorhanden.")

                if args.confirm_spans:
                    if sys.stdin.isatty():
                        input(f"\n✋ PAUSE: Prüfe '{spans_json}'. ENTER weiter...")
                    else:
                        logger.warning(
                            "Nicht-interaktive Konsole erkannt – überspringe 'confirm_spans'-Pause."
                        )

            if args.render and spans_json.exists():
                if vid.suffix.lower() in AUDIO_ONLY_EXTS:
                    logger.warning(
                        f"⚠️ Überspringe Video-Rendering für Audio-only-Datei: {vid.name}"
                    )
                else:
                    execute_render_orchestration(
                        vid,
                        stem,
                        summ_dir,
                        json_file,
                        predigt_srt,
                        spans_json,
                        out_root,
                        args,
                        workspace=ws,
                    )
        except (Exception, SystemExit) as exc:
            video_status = "FAILED"
            video_error = str(exc)
            logger.error(f"❌ Video '{vid.name}' fehlgeschlagen, fahre mit nächstem Video fort: {exc}")
        finally:
            logger.remove(per_video_sink)
            batch_summary.append(
                {
                    "video": vid.name,
                    "slug": stem,
                    "deliverables_dir": str(ws.deliverables_dir),
                    "work_dir": str(ws.work_dir),
                    "status": video_status,
                    "error": video_error,
                }
            )

    if len(files) > 1 or batch_summary:
        batch_log_dir = out_root / "_batch_logs"
        batch_log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        (batch_log_dir / f"batch_{ts}.json").write_text(
            json.dumps(batch_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    logger.info("Fertig.")


if __name__ == "__main__":
    main()

