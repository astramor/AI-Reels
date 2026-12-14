#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import json
import shutil
import tempfile
import time
import random
import math
from pathlib import Path
from typing import List, Optional, Tuple
from loguru import logger

from domains.video.renderer import (
    FFmpegRenderer, 
    RenderJob, 
    run_batch_render
)
from domains.vision.tracker import FaceTracker
from domains.transcription.processor import SubtitleProcessor
from domains.highlights.parser import HighlightParser, Highlight
from domains.highlights.pipeline import generate_reel_spans
from domains.video.hardware import detect_available_nvenc_codecs
from core.config import settings
from core.commands import resolve_venv_binary, run_command
from core.artifacts import ArtifactManager, save_json
from core.span_contract import ClipSpan, SpanValidationError, clamp_end_to_max, validate_span

# ==============================================================================
# 1. HELPERS
# ==============================================================================

def ensure_outdir(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def titleize_label(raw: str, max_chars_line: int = 30, max_lines: int = 3) -> str:
    txt = re.sub(r"\s+", " ", raw.strip())
    txt = re.sub(r"([.,;:!?])([^\s])", r"\1 \2", txt)
    words = txt.split(" ")
    lines, line = [], ""
    for w in words:
        add = w if not line else " " + w
        if len(line) + len(add) <= max_chars_line:
            line += add
        else:
            lines.append(line)
            line = w
            if len(lines) >= max_lines:
                break
    if line and len(lines) < max_lines:
        lines.append(line)
    return "\n".join([l.strip() for l in lines])

def ffprobe_json(path: Path):
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_streams",
        "-show_format",
        "-print_format", "json",
        str(path),
    ]
    result = run_command(cmd)
    return json.loads(result.stdout)

def probe_wh(path: Path) -> Tuple[int, int]:
    info = ffprobe_json(path)
    for st in info.get("streams", []):
        if st.get("codec_type") == "video":
            return int(st["width"]), int(st["height"])
    raise RuntimeError("Konnte Video-Breite/Höhe nicht ermitteln")


def probe_duration(path: Path) -> float:
    """Return the source media duration in seconds via ffprobe."""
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

def get_random_music(music_dir: Path) -> Optional[Path]:
    if not music_dir or not music_dir.exists():
        return None
    songs = (
        list(music_dir.glob("*.mp3"))
        + list(music_dir.glob("*.wav"))
        + list(music_dir.glob("*.m4a"))
    )
    if not songs:
        return None
    return random.choice(songs)

# ==============================================================================
# 2. CORE CLIP PROCESSING
# ==============================================================================

def finalize_highlight(
    h: Highlight,
    words: List[dict],
    srt_items: List,
    transcription_json: Optional[Path],
    sub_processor: SubtitleProcessor,
    media_duration: Optional[float],
    min_duration: float,
    max_duration: float,
) -> Optional[Highlight]:
    """Finalize a candidate highlight once, then validate it against the contract."""
    if h.finalized:
        try:
            validate_span(
                ClipSpan(start=h.start, end=h.end, title=h.label, finalized=True),
                media_duration=media_duration,
                min_duration=min_duration,
                max_duration=max_duration,
            )
        except SpanValidationError as e:
            logger.warning(f"⚠️ Clip '{h.label}' verworfen: {e}")
            return None
        return h

    approx_start = max(0.0, h.start - settings.preroll)
    start_abs = sub_processor.snap_start_to_json_word(
        transcription_json, approx_start, window=0.3
    )

    needs_snap = h.end is None
    if not needs_snap and words:
        needs_snap = not any(
            abs(float(w.get("end", 0.0)) - h.end) <= 0.3 for w in words
        )

    if needs_snap:
        if words:
            logger.info(f"📍 Clip '{h.label}' Endzeit wird prosodisch bestimmt...")
            end_abs = sub_processor.find_prosodic_smart_end(
                words, start_abs, min_dur=18.0, max_dur=max_duration
            )
        elif srt_items:
            logger.info(f"📍 Clip '{h.label}' hat keine Endzeit. Suche Smart Cut...")
            end_abs = sub_processor.find_smart_end(
                srt_items, start_abs, min_dur=18.0, max_dur=max_duration
            )
        else:
            end_abs = start_abs + max_duration
    else:
        end_abs = h.end + settings.postroll

    end_abs = clamp_end_to_max(
        start_abs, end_abs, max_duration, media_duration
    )
    try:
        span = validate_span(
            ClipSpan(start=start_abs, end=end_abs, title=h.label, finalized=True),
            media_duration=media_duration,
            min_duration=min_duration,
            max_duration=max_duration,
        )
    except SpanValidationError as e:
        logger.warning(f"⚠️ Clip '{h.label}' verworfen: {e}")
        return None

    h.start = span.start
    h.end = span.end
    h.finalized = True
    return h


def prepare_render_job(
    idx: int,
    h: Highlight,
    video_path: Path,
    out_dir: Path,
    json_path: Optional[Path],
    temp_dir_path: Path,
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int,
    renderer: FFmpegRenderer,
    tracker: FaceTracker,
    sub_processor: SubtitleProcessor,
    music_file: Optional[Path],
    subtitles_path: Optional[Path],
    prefix: Optional[str] = None,
    skip_existing: bool = False,
) -> RenderJob:
    """
    Bereitet einen einzelnen Render-Job vor: Timing, Tracking, Karaoke.
    """
    # 1. Timing: finalized spans are authoritative; no preroll/postroll,
    # no start snap, no end recomputation, and no max_window truncation.
    if not h.finalized:
        raise ValueError(f"Clip '{h.label}' ist nicht finalisiert")
    if h.end is None:
        raise ValueError(f"Clip '{h.label}' hat keine finalisierte Endzeit")

    start_abs = h.start
    dur = h.end - h.start
    if dur <= 0:
        raise ValueError(f"Clip '{h.label}' hat keine positive Dauer")
    if dur > settings.max_window + 1e-6:
        raise ValueError(
            f"Clip '{h.label}' Dauer {dur:.3f}s überschreitet max_window {settings.max_window:.3f}s"
        )

    # 2. Dateinamen & Titel (24 Zeichen/Zeile hält linke/rechte 9:16-Safe-Zones frei)
    title_text = titleize_label(h.label, 24, 3) if settings.overlay_title else None
    safe_title = re.sub(r"[^a-zA-Z0-9äöüÄÖÜß]+", "_", h.label).strip("_")[:60]
    out_file = out_dir / f"{prefix or settings.prefix}{idx:02d}_{safe_title}.mp4"

    # Crash-Resume: bereits vollständig gerenderte Clips ohne Tracking/Karaoke überspringen
    if skip_existing and out_file.exists() and out_file.stat().st_size > 0:
        logger.info(f"⏭️ Clip {idx} existiert bereits, überspringe Vorbereitung: {out_file.name}")
        return RenderJob(
            input_video=video_path,
            start_ts=start_abs,
            duration=dur,
            out_file=out_file,
            job_id=str(idx),
            kwargs={},
            skip_existing=True,
        )

    # 3. Karaoke-Generierung (oder clip-relatives SRT-Rebasing als Fallback)
    ass_file = None
    effective_subtitles = subtitles_path
    if json_path and json_path.exists():
        ass_file = temp_dir_path / f"temp_subs_{idx}.ass"
        logger.info(f"Generiere Karaoke für Clip {idx} ({start_abs:.2f}s - {start_abs + dur:.2f}s)...")
        m_v = 480 if settings.blur_bg else 440
        sub_processor.generate_karaoke_ass(json_path, start_abs, dur, ass_file, margin_v=m_v)
        if not ass_file.exists():
            ass_file = None

    if ass_file is None and subtitles_path and subtitles_path.exists():
        clipped_srt = sub_processor.write_clipped_srt(
            subtitles_path,
            start_abs=start_abs,
            duration=dur,
            out_srt=temp_dir_path / f"temp_subs_{idx}.srt",
        )
        effective_subtitles = clipped_srt

    # 4. Bildausschnitt & Tracking (nur wenn kein Blur-BG)
    cover_override = None
    if not settings.blur_bg:
        start_center = None
        if settings.face_detect_on_start:
            start_center = tracker.robust_start_center(
                video_path,
                start_abs,
                settings.face_first_range,
                settings.face_first_steps,
                settings.face_first_grid,
                settings.face_first_sample_rate,
                settings.face_min_conf,
                settings.face_use_pose_fallback,
                None,
            )
            if (start_center is None) and (settings.fallback_third != "none"):
                thirds = {
                    "left": (0.33 * src_w, 0.45 * src_h),
                    "center": (0.50 * src_w, 0.45 * src_h),
                    "right": (0.67 * src_w, 0.45 * src_h),
                }
                start_center = thirds.get(settings.fallback_third, (src_w / 2, src_h / 2))

        track = []
        if (settings.face_track or settings.face_center) and src_w:
            track = tracker.compute_face_centers(
                video_path,
                start_abs,
                start_abs + dur,
                sample_fps=settings.face_sample_rate,
                min_conf=settings.face_min_conf,
            )
            if (not track) and settings.face_use_pose_fallback:
                track = tracker.compute_pose_head_centers(
                    video_path,
                    start_abs,
                    start_abs + dur,
                    sample_fps=12.0,
                )

            if settings.face_track and track and len([p for p in track if p[0] > 0]) < 4:
                track = []

        if track and settings.face_track:
            # 2. Shot-aware Glättung mit FPS-normierter face_smooth_sec-Anbindung
            track = tracker.smooth_track(
                track,
                window_length=51,
                polyorder=2,
                deadzone_px=80.0,
                smooth_sec=settings.face_smooth_sec,
            )

            # 2.5 Shot-erhaltende Interpolation (bewahrt 10ms-Kameraschnitt-Stufen)
            track = tracker.interpolate_track_to_fps(track, target_fps=5.0)

            # 2.6 Shot-erhaltende Keyframe-Reduktion für kompakte FFmpeg-Filtergraphen
            if settings.face_keys > 0:
                track = tracker.reduce_keyframes(track, max_keys=settings.face_keys)

        # Filter-Generierung
        if start_center:
            if settings.face_track and track:
                keys = [(0.0, start_center[0], start_center[1])] + [(t, x, y) for (t, x, y) in track if t > 0.0]
                cover_override = renderer.cover_scale_crop_filter_with_track(src_w, src_h, target_w, target_h, keys)
            else:
                cover_override = renderer.cover_scale_crop_filter_with_center(src_w, src_h, target_w, target_h, start_center[0], start_center[1])
        elif track and settings.face_track:
            cover_override = renderer.cover_scale_crop_filter_with_track(src_w, src_h, target_w, target_h, track)
        elif settings.face_center and track:
            cx = tracker._median([p[1] for p in track])
            cy = tracker._median([p[2] for p in track])
            cover_override = renderer.cover_scale_crop_filter_with_center(src_w, src_h, target_w, target_h, cx, cy)
        else:
            cx, cy = src_w / 2, src_h / 2
            cover_override = renderer.cover_scale_crop_filter_with_center(src_w, src_h, target_w, target_h, cx, cy)

    # 5. FFmpeg Command & Rendering
    kwargs = {
        "ass_file": ass_file,
        "subtitles": effective_subtitles,
        "overlay_title": title_text,
        "reencode": settings.reencode,
        "video_codec": "h264_nvenc" if settings.nvenc else "libx264",
        "target_w": target_w,
        "target_h": target_h,
        "cover_filter_override": cover_override,
        "loudnorm": settings.loudnorm,
        "fade_in": settings.fade_in,
        "fade_in_sec": settings.fade_in_sec,
        "fade_out": settings.fade_out,
        "fade_sec": settings.fade_sec,
        "overlay_margin_top": settings.overlay_margin_top,
        "overlay_fontsize": settings.overlay_fontsize,
        "color_grading": settings.color_grade,
        "music_file": music_file,
        "music_volume": settings.music_volume,
        "blur_bg": settings.blur_bg,
    }

    return RenderJob(
        input_video=video_path,
        start_ts=start_abs,
        duration=dur,
        out_file=out_file,
        job_id=str(idx),
        kwargs=kwargs,
        skip_existing=skip_existing,
    )

# ==============================================================================
# 3. PIPELINE ORCHESTRATION
# ==============================================================================

def run_smart_pipeline(
    video_path: Path,
    spans_json: Optional[Path] = None,
    srt_input: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    transcription_json: Optional[Path] = None,
    music_dir: Optional[Path] = None,
    subtitles: Optional[Path] = None,
    force_rebuild: bool = False,
    prefix: Optional[str] = None,
    clip_index: Optional[int] = None,
):
    """
    Setup der Pipeline: Validierung, Highlight-Generierung, Instanziierung der Domänen.
    """
    video = video_path.resolve()
    base_out_dir = (out_dir or settings.out_dir).resolve()
    ensure_outdir(base_out_dir)

    # --- ARTIFACT MANAGER INITIALISIEREN ---
    # Bei parallelen Einzel-Clip-Aufrufen (clip_index gesetzt) eigenes Work-Unterverzeichnis nutzen,
    # damit keine Race-Conditions auf render_plan.json / metadata.json / pipeline.log entstehen.
    work_root = (
        base_out_dir / "work" / f"clip_{clip_index:02d}"
        if clip_index is not None
        else base_out_dir / "work"
    )
    am = ArtifactManager(base_work_dir=work_root, video_path=video, force_rebuild=force_rebuild)
    am.log_step("Pipeline Initialization", "START", details=f"Video: {video.name}")

    # --- HARDWARE FALLBACK ---
    if settings.nvenc:
        available = detect_available_nvenc_codecs()
        if "h264_nvenc" not in available:
            logger.warning("NVENC 'h264_nvenc' nicht verfügbar. Automatischer Fallback auf CPU (libx264).")
            settings.nvenc = False

    # Schritt 0: Automatische Transkription
    if not srt_input:
        srt_input = am.get_path(f"{am.stem}.srt")
    if not transcription_json:
        transcription_json = am.get_path(f"{am.stem}.json")

    if not srt_input.exists() or force_rebuild:
        logger.info(f"🎙️ Starte WhisperX für {video.name}...")
        t_start = time.time()
        whisper_cmd = [
            resolve_venv_binary("whisperx"), str(video),
            "--model", settings.whisper_model,
            "--output_dir", str(am.work_dir),
            "--device", settings.whisper_device,
            "--compute_type", settings.whisper_compute_type,
            "--batch_size", str(settings.whisper_batch_size),
            "--vad_onset", str(settings.vad_onset),
            "--vad_offset", str(settings.vad_offset),
        ]
        if settings.whisper_language:
            whisper_cmd.extend(["--language", settings.whisper_language])
        if settings.align_model:
            whisper_cmd.extend(["--align_model", settings.align_model])
        if settings.diarization_enabled:
            whisper_cmd.append("--diarize")
            if settings.min_speakers:
                whisper_cmd.extend(["--min_speakers", str(settings.min_speakers)])
            if settings.max_speakers:
                whisper_cmd.extend(["--max_speakers", str(settings.max_speakers)])
        
        whisper_env = os.environ.copy()
        if settings.no_cudnn:
            whisper_env["CT2_USE_CUDNN"] = "0"
        run_command(whisper_cmd, env=whisper_env)
        am.log_step("Transcription", "SUCCESS", duration_sec=time.time() - t_start)
    else:
        am.log_step("Transcription", "SKIPPED", details="Artifacts already exist")

    # Schritt 1: Highlights generieren (LLM)
    if spans_json is None:
        final_spans_json = am.get_path(f"{am.stem}_highlights.json")
    else:
        final_spans_json = Path(spans_json)
    if not final_spans_json.exists() or force_rebuild:
        logger.info(f"✨ Generiere Highlights, Spans & Captions aus {srt_input.name}...")
        t_start = time.time()
        res = generate_reel_spans(
            srt_input=srt_input,
            work_dir=am.work_dir,
            settings_obj=settings,
            transcription_json=transcription_json,
            force_rebuild=force_rebuild,
        )

        gen_spans = res.get("spans_json")
        if gen_spans and gen_spans.exists() and gen_spans.resolve() != final_spans_json.resolve():
            shutil.copy(gen_spans, final_spans_json)

        # Begleit-Artefakte (Captions & Review-Preview) direkt in den Ausgabeordner spiegeln
        for key in ("captions_md", "preview_html"):
            art = res.get(key)
            if art and art.exists():
                dst = base_out_dir / art.name
                if art.resolve() != dst.resolve():
                    shutil.copy(art, dst)

        if res.get("corrected_json") and res["corrected_json"].exists():
            transcription_json = res["corrected_json"]
            logger.info(f"✍️ Nutze korrigierte Wort-JSON für Karaoke: {transcription_json.name}")

        if res.get("sermon_srt") and res["sermon_srt"].exists():
            srt_input = res["sermon_srt"]

        am.log_step("LLM Highlights", "SUCCESS", duration_sec=time.time() - t_start)
    else:
        am.log_step("LLM Highlights", "SKIPPED", details="Artifact already exists")

    # 2. Parser & Daten laden
    hl_parser = HighlightParser()
    marks = hl_parser.load_highlights_from_json(final_spans_json)
    src_w, src_h = probe_wh(video)
    try:
        media_duration = probe_duration(video)
    except Exception as e:
        logger.warning(f"⚠️ ffprobe-Dauer nicht ermittelbar: {e}")
        media_duration = None
    target_w, target_h = 1080, 1920

    # 3. Musik-Setup (CLI overrides settings.music_dir if provided)
    effective_music_dir = music_dir or settings.music_dir
    music_file = get_random_music(effective_music_dir) if effective_music_dir else None
    if music_file:
        logger.info(f"🎵 Nutze Hintergrundmusik: {music_file.name}")

    # 4. Domänen-Instanzen
    renderer = FFmpegRenderer()
    tracker = FaceTracker()
    sub_processor = SubtitleProcessor()

    # --- Smart Cut / prosodic fallback ---
    srt_items = sub_processor.load_srt_file(srt_input) if srt_input.exists() else []
    words = (
        sub_processor.load_words_from_json(transcription_json)
        if transcription_json and transcription_json.exists()
        else []
    )

    if media_duration is None:
        proxy = srt_items[-1].end.total_seconds() if srt_items else None
        if proxy is not None and math.isfinite(proxy) and proxy > 0:
            logger.warning(
                f"⚠️ Nutze SRT-Ende als Mediendauer-Proxy: {proxy:.3f}s"
            )
            media_duration = proxy
        else:
            logger.warning(
                "⚠️ Mediendauer unbekannt; keine Media-Boundary-Prüfung"
            )

    finalized_marks = []
    for h in marks:
        finalized = finalize_highlight(
            h,
            words,
            srt_items,
            transcription_json,
            sub_processor,
            media_duration,
            settings.span_min,
            settings.max_window,
        )
        if finalized is not None:
            finalized_marks.append(finalized)
    marks = finalized_marks
    # -------------------------------
    
    # --- ARTIFACT MANAGER: Render Plan speichern ---
    render_plan = {
        "video": str(video),
        "target_resolution": f"{target_w}x{target_h}",
        "music": str(music_file) if music_file else None,
        "clips": [
            {"id": i, "start": h.start, "end": h.end, "title": h.label, "finalized": True} for i, h in enumerate(marks, 1)
        ]
    }
    save_json(am.get_path("render_plan.json"), render_plan)
    am.save_metadata({"pipeline_version": "2.2", "model": settings.whisper_model})

    # 5. Iterative Vorbereitung & Batch Rendering
    t_start_render = time.time()
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir_path = Path(temp_dir)
        render_jobs = []
        
        # Phase 1: Vorbereitung (Tracking etc.) - Sequentiell, da Tracking auch GPU nutzt
        logger.info("🎬 Bereite Render-Jobs vor (Tracking & Analyse)...")
        for local_idx, h in enumerate(marks, start=1):
            job_idx = clip_index if (clip_index is not None and len(marks) == 1) else local_idx
            job = prepare_render_job(
                idx=job_idx,
                h=h,
                video_path=video,
                out_dir=base_out_dir,
                json_path=transcription_json,
                temp_dir_path=temp_dir_path,
                src_w=src_w,
                src_h=src_h,
                target_w=target_w,
                target_h=target_h,
                renderer=renderer,
                tracker=tracker,
                sub_processor=sub_processor,
                music_file=music_file,
                subtitles_path=subtitles,
                prefix=prefix,
                skip_existing=not force_rebuild,
            )
            render_jobs.append(job)
            
        # Phase 2: Batch Rendering - Parallel mit GPU-Semaphore
        logger.info(f"⚡ Starte paralleles Batch-Rendering für {len(render_jobs)} Clips...")
        rendered_files = run_batch_render(render_jobs)
        if render_jobs and len(rendered_files) < len(render_jobs):
            am.log_step(
                "Video Rendering",
                "FAILED",
                duration_sec=time.time() - t_start_render,
                details=f"{len(rendered_files)}/{len(render_jobs)} clips rendered",
            )
            raise RuntimeError(
                f"Rendering fehlgeschlagen: nur {len(rendered_files)}/{len(render_jobs)} Clips erfolgreich gerendert."
            )

    am.log_step("Video Rendering", "SUCCESS", duration_sec=time.time() - t_start_render, details=f"{len(rendered_files)} clips rendered")

if __name__ == "__main__":
    # Fallback-Aufruf für Kompatibilität
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--spans_json")
    p.add_argument("--spans_md")
    p.add_argument("--srt_input")
    p.add_argument("--out_dir")
    p.add_argument("--transcription_json")
    p.add_argument("--music_dir")
    p.add_argument("--subtitles")
    p.add_argument("--prefix")
    p.add_argument("--config", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--nvenc", action="store_true")
    p.add_argument("--blur-bg", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--face-track", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--face-sample-rate", type=float)
    p.add_argument("--face-min-conf", type=float)
    p.add_argument("--face-smooth-sec", type=float)
    p.add_argument("--face-keys", type=int)
    p.add_argument("--face-first-range", type=float)
    p.add_argument("--face-first-grid", type=float)
    p.add_argument("--face-first-steps", type=int)
    p.add_argument("--face-first-sample-rate", type=float)
    args = p.parse_args()

    if args.config:
        from core.config import load_yaml_defaults

        cfg_path = Path(args.config)
        if cfg_path.exists():
            for k, v in load_yaml_defaults(cfg_path).items():
                if hasattr(settings, k) and v not in (None, ""):
                    setattr(settings, k, v)

    v_path = Path(args.video)
    o_dir = Path(args.out_dir) if args.out_dir else settings.out_dir

    if args.nvenc:
        settings.nvenc = True
    if args.prefix:
        settings.prefix = args.prefix
    if args.blur_bg is not None:
        settings.blur_bg = args.blur_bg
    if args.face_track is not None:
        settings.face_track = args.face_track

    face_overrides = {
        "face_sample_rate": args.face_sample_rate,
        "face_min_conf": args.face_min_conf,
        "face_smooth_sec": args.face_smooth_sec,
        "face_keys": args.face_keys,
        "face_first_range": args.face_first_range,
        "face_first_grid": args.face_first_grid,
        "face_first_steps": args.face_first_steps,
        "face_first_sample_rate": args.face_first_sample_rate,
    }
    for key, value in face_overrides.items():
        if value is not None:
            setattr(settings, key, value)

    if args.spans_json:
        s_json = Path(args.spans_json)
    elif args.spans_md:
        md_path = Path(args.spans_md)
        s_json = md_path.with_suffix(".json")
        if md_path.exists():
            parser = HighlightParser()
            marks = parser.load_highlights_from_md(md_path)
            payload = {
                "highlights": [
                    {
                        "title": h.label,
                        "start": h.start,
                        "end": h.end if h.end is not None else h.start + 60.0,
                        "reason": "Markdown highlight",
                        "finalized": h.finalized,
                    }
                    for h in marks
                ]
            }
            if payload["highlights"]:
                save_json(s_json, payload)
    else:
        s_json = o_dir / f"{v_path.stem}_highlights.json"

    run_smart_pipeline(
        v_path,
        s_json,
        srt_input=Path(args.srt_input) if args.srt_input else None,
        out_dir=o_dir,
        transcription_json=Path(args.transcription_json) if args.transcription_json else None,
        music_dir=Path(args.music_dir) if args.music_dir else None,
        subtitles=Path(args.subtitles) if args.subtitles else None,
        force_rebuild=args.force,
        prefix=args.prefix,
    )
