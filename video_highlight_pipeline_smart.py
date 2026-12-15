#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from loguru import logger

from core.artifacts import RunWorkspace, build_reel_filename, save_json
from core.commands import run_command
from core.config import settings
from core.span_contract import ClipSpan, SpanValidationError, clamp_end_to_max, validate_span
from domains.highlights.parser import Highlight, HighlightParser
from domains.highlights.pipeline import generate_reel_spans
from domains.transcription.processor import SubtitleProcessor
from domains.transcription.whisperx_runner import build_whisperx_cmd, build_whisperx_env
from domains.video.hardware import detect_available_nvenc_codecs
from domains.video.media import (
    ffprobe_json,
    get_random_music,
    probe_duration as _probe_duration,
    probe_wh as _probe_wh,
)
from domains.video.renderer import FFmpegRenderer, RenderJob, run_batch_render
from domains.vision.tracker import FaceTracker

# ==============================================================================
# 1. HELPERS
# ==============================================================================

def ensure_outdir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def probe_wh(path: Path) -> Tuple[int, int]:
    return _probe_wh(path, probe_fn=ffprobe_json)


def probe_duration(path: Path) -> float:
    return _probe_duration(path, probe_fn=ffprobe_json)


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
    return "\n".join([item_line.strip() for item_line in lines])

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
    staging_dir: Optional[Path] = None,
    settings_obj: Optional[Any] = None,
    cancel_token: Optional[Any] = None,
    on_progress: Optional[Callable[[float], None]] = None,
    on_log: Optional[Callable[[str], None]] = None,
) -> RenderJob:
    """
    Bereitet einen einzelnen Render-Job vor: Timing, Tracking, Karaoke.
    """
    active_settings = settings_obj if settings_obj is not None else settings
    if cancel_token is not None:
        cancel_token.raise_if_cancelled(f"prepare clip {idx}")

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
    if dur > active_settings.max_window + 1e-6:
        raise ValueError(
            f"Clip '{h.label}' Dauer {dur:.3f}s überschreitet max_window {active_settings.max_window:.3f}s"
        )

    # 2. Dateinamen & Titel (24 Zeichen/Zeile hält linke/rechte 9:16-Safe-Zones frei)
    title_text = titleize_label(h.label, 24, 3) if active_settings.overlay_title else None
    if h.filename:
        out_file = out_dir / h.filename
    elif prefix:
        safe_title = re.sub(r"[^a-zA-Z0-9äöüÄÖÜß]+", "_", h.label).strip("_")[:60]
        out_file = out_dir / f"{prefix}{idx:02d}_{safe_title}.mp4"
    else:
        out_file = out_dir / build_reel_filename(idx, h.label)

    # Crash-Resume: bereits vollständig gerenderte Clips ohne Tracking/Karaoke überspringen
    if skip_existing and out_file.exists() and out_file.stat().st_size > 0:
        logger.info(f"⏭️ Clip {idx} existiert bereits, überspringe Vorbereitung: {out_file.name}")
        return RenderJob(
            input_video=video_path,
            start_ts=start_abs,
            duration=dur,
            out_file=out_file,
            job_id=h.reel_id or str(idx),
            kwargs={},
            skip_existing=True,
            staging_dir=staging_dir,
            cancel_token=cancel_token,
            on_progress=on_progress,
            on_log=on_log,
            settings_obj=active_settings,
        )

    # 3. Karaoke-Generierung (oder clip-relatives SRT-Rebasing als Fallback)
    ass_file = None
    effective_subtitles = subtitles_path
    if json_path and json_path.exists():
        ass_file = temp_dir_path / f"reel_{idx:02d}.ass"
        logger.info(f"Generiere Karaoke für Clip {idx} ({start_abs:.2f}s - {start_abs + dur:.2f}s)...")
        m_v = 480 if active_settings.blur_bg else 440
        sub_processor.generate_karaoke_ass(json_path, start_abs, dur, ass_file, margin_v=m_v)
        if not ass_file.exists():
            ass_file = None

    if ass_file is None and subtitles_path and subtitles_path.exists():
        clipped_srt = sub_processor.write_clipped_srt(
            subtitles_path,
            start_abs=start_abs,
            duration=dur,
            out_srt=temp_dir_path / f"reel_{idx:02d}.srt",
        )
        effective_subtitles = clipped_srt

    # 4. Bildausschnitt & Tracking (nur wenn kein Blur-BG)
    cover_override = None
    if not active_settings.blur_bg:
        start_center = None
        if active_settings.face_detect_on_start:
            start_center = tracker.robust_start_center(
                video_path,
                start_abs,
                active_settings.face_first_range,
                active_settings.face_first_steps,
                active_settings.face_first_grid,
                active_settings.face_first_sample_rate,
                active_settings.face_min_conf,
                active_settings.face_use_pose_fallback,
                None,
            )
            if (start_center is None) and (active_settings.fallback_third != "none"):
                thirds = {
                    "left": (0.33 * src_w, 0.45 * src_h),
                    "center": (0.50 * src_w, 0.45 * src_h),
                    "right": (0.67 * src_w, 0.45 * src_h),
                }
                start_center = thirds.get(active_settings.fallback_third, (src_w / 2, src_h / 2))

        track = []
        if (active_settings.face_track or active_settings.face_center) and src_w:
            track = tracker.compute_face_centers(
                video_path,
                start_abs,
                start_abs + dur,
                sample_fps=active_settings.face_sample_rate,
                min_conf=active_settings.face_min_conf,
                cancel_token=cancel_token,
            )
            if (not track) and active_settings.face_use_pose_fallback:
                track = tracker.compute_pose_head_centers(
                    video_path,
                    start_abs,
                    start_abs + dur,
                    sample_fps=12.0,
                    cancel_token=cancel_token,
                )

            if active_settings.face_track and track and len([p for p in track if p[0] > 0]) < 4:
                track = []

        if track and active_settings.face_track:
            track = tracker.smooth_track(
                track,
                window_length=51,
                polyorder=2,
                deadzone_px=80.0,
                smooth_sec=active_settings.face_smooth_sec,
            )
            track = tracker.interpolate_track_to_fps(track, target_fps=5.0)
            if active_settings.face_keys > 0:
                track = tracker.reduce_keyframes(track, max_keys=active_settings.face_keys)

        # Filter-Generierung
        if start_center:
            if active_settings.face_track and track:
                keys = [(0.0, start_center[0], start_center[1])] + [(t, x, y) for (t, x, y) in track if t > 0.0]
                cover_override = renderer.cover_scale_crop_filter_with_track(src_w, src_h, target_w, target_h, keys)
            else:
                cover_override = renderer.cover_scale_crop_filter_with_center(src_w, src_h, target_w, target_h, start_center[0], start_center[1])
        elif track and active_settings.face_track:
            cover_override = renderer.cover_scale_crop_filter_with_track(src_w, src_h, target_w, target_h, track)
        elif active_settings.face_center and track:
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
        "reencode": active_settings.reencode,
        "video_codec": "h264_nvenc" if active_settings.nvenc else "libx264",
        "target_w": target_w,
        "target_h": target_h,
        "cover_filter_override": cover_override,
        "loudnorm": active_settings.loudnorm,
        "fade_in": active_settings.fade_in,
        "fade_in_sec": active_settings.fade_in_sec,
        "fade_out": active_settings.fade_out,
        "fade_sec": active_settings.fade_sec,
        "overlay_margin_top": active_settings.overlay_margin_top,
        "overlay_fontsize": active_settings.overlay_fontsize,
        "color_grading": active_settings.color_grade,
        "music_file": music_file,
        "music_volume": active_settings.music_volume,
        "blur_bg": active_settings.blur_bg,
    }

    return RenderJob(
        input_video=video_path,
        start_ts=start_abs,
        duration=dur,
        out_file=out_file,
        job_id=h.reel_id or str(idx),
        kwargs=kwargs,
        skip_existing=skip_existing,
        staging_dir=staging_dir,
        cancel_token=cancel_token,
        on_progress=on_progress,
        on_log=on_log,
        settings_obj=active_settings,
    )

# ==============================================================================
# 3. PIPELINE ORCHESTRATION
# ==============================================================================

def _find_transcription_file(directory: Path, stem_candidates: Tuple[str, ...], suffix: str) -> Path:
    for cand in stem_candidates:
        path = directory / f"{cand}{suffix}"
        if path.exists():
            return path
    return directory / f"{stem_candidates[0]}{suffix}"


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
    run_tag: Optional[str] = None,
    workspace: Optional[RunWorkspace] = None,
):
    """
    Setup der Pipeline: Validierung, Highlight-Generierung, Instanziierung der Domänen.
    Nutzt RunWorkspace zur strikten Trennung von deliverables/ und work/.
    """
    video = video_path.resolve()
    base_out_dir = (out_dir or settings.out_root or settings.out_dir).resolve()

    if workspace is not None:
        ws = workspace
    else:
        ws = RunWorkspace(
            out_root=base_out_dir,
            video_path=video,
            force_rebuild=force_rebuild,
            run_tag=run_tag,
        )
        if run_tag:
            base_ws = RunWorkspace(out_root=base_out_dir, video_path=video)
            ws.link_or_copy_transcription_from(base_ws)

    ws.log_step("Pipeline Initialization", "START", details=f"Video: {video.name}")

    # --- HARDWARE FALLBACK ---
    if settings.nvenc:
        available = detect_available_nvenc_codecs()
        if "h264_nvenc" not in available:
            logger.warning("NVENC 'h264_nvenc' nicht verfügbar. Automatischer Fallback auf CPU (libx264).")
            settings.nvenc = False

    # Schritt 0: Automatische Transkription
    stem_candidates = (video.stem, ws.video_slug)
    if not srt_input:
        srt_input = _find_transcription_file(ws.transcription_dir, stem_candidates, ".srt")
    if not transcription_json:
        transcription_json = _find_transcription_file(ws.transcription_dir, stem_candidates, ".json")

    transcription_hash = ws.compute_stage_hash(
        {
            "whisper_model": settings.whisper_model,
            "whisper_language": settings.whisper_language,
            "align_model": settings.align_model,
            "diarization_enabled": settings.diarization_enabled,
        }
    )

    if not srt_input.exists() or force_rebuild:
        logger.info(f"🎙️ Starte WhisperX für {video.name}...")
        t_start = time.time()
        whisper_cmd = build_whisperx_cmd(video, ws.transcription_dir, settings)
        whisper_env = build_whisperx_env(no_cudnn=bool(settings.no_cudnn))
        run_command(whisper_cmd, env=whisper_env)
        srt_input = _find_transcription_file(ws.transcription_dir, stem_candidates, ".srt")
        transcription_json = _find_transcription_file(ws.transcription_dir, stem_candidates, ".json")
        ws.mark_stage_complete(
            "transcription",
            transcription_hash,
            outputs={"srt": srt_input.name, "json": transcription_json.name},
        )
        ws.log_step("Transcription", "SUCCESS", duration_sec=time.time() - t_start)
    else:
        ws.log_step("Transcription", "SKIPPED", details="Artifacts already exist")

    # Schritt 1: Highlights generieren (LLM)
    using_default_spans = spans_json is None
    final_spans_json = ws.spans_json_path if using_default_spans else Path(spans_json)
    editorial_hash = ws.compute_stage_hash(
        {
            "llm_provider": settings.llm_provider,
            "target_count": settings.target_count,
            "max_highlights": settings.max_highlights,
            "span_min": settings.span_min,
            "span_max": settings.span_max,
            "span_target_min": settings.span_target_min,
            "span_target_max": settings.span_target_max,
            "title_min": settings.title_min,
            "title_max": settings.title_max,
            "spelling_mode": settings.spelling_mode,
            "llm_titles": settings.llm_titles,
        }
    )

    needs_editorial = (
        force_rebuild
        or not final_spans_json.exists()
        or (
            using_default_spans
            and ws.manifest_path.exists()
            and not ws.is_stage_fresh("editorial", editorial_hash, [final_spans_json])
        )
    )
    if needs_editorial:
        logger.info(f"✨ Generiere Highlights, Spans & Captions aus {srt_input.name}...")
        t_start = time.time()
        res = generate_reel_spans(
            srt_input=srt_input,
            work_dir=ws.editorial_dir,
            settings_obj=settings,
            transcription_json=transcription_json,
            force_rebuild=force_rebuild or needs_editorial,
            captions_out=ws.captions_md_path,
            preview_out=ws.preview_html_path,
        )

        gen_spans = res.get("spans_json")
        if gen_spans and gen_spans.exists() and gen_spans.resolve() != final_spans_json.resolve():
            final_spans_json.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(gen_spans, final_spans_json)

        captions_art = res.get("captions_md")
        if captions_art and captions_art.exists():
            ws.sync_social_copy(captions_art)

        preview_art = res.get("preview_html")
        if preview_art and preview_art.exists() and preview_art.resolve() != ws.preview_html_path.resolve():
            ws.review_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(preview_art, ws.preview_html_path)

        if res.get("corrected_json") and res["corrected_json"].exists():
            transcription_json = res["corrected_json"]
            logger.info(f"✍️ Nutze korrigierte Wort-JSON für Karaoke: {transcription_json.name}")

        if res.get("sermon_srt") and res["sermon_srt"].exists():
            srt_input = res["sermon_srt"]

        ws.mark_stage_complete(
            "editorial",
            editorial_hash,
            outputs={
                "spans_json": final_spans_json.name,
                "captions_md": ws.captions_md_path.name if ws.captions_md_path.exists() else None,
            },
        )
        ws.log_step("LLM Highlights", "SUCCESS", duration_sec=time.time() - t_start)
    else:
        ws.log_step("LLM Highlights", "SKIPPED", details="Artifact already exists")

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

    render_hash = ws.compute_stage_hash(
        {
            "overlay_title": settings.overlay_title,
            "overlay_fontsize": settings.overlay_fontsize,
            "overlay_margin_top": settings.overlay_margin_top,
            "blur_bg": settings.blur_bg,
            "face_track": settings.face_track,
            "color_grade": settings.color_grade,
            "loudnorm": settings.loudnorm,
            "ffmpeg_crf": settings.ffmpeg_crf,
            "ffmpeg_preset": settings.ffmpeg_preset,
            "music_volume": settings.music_volume,
        }
    )

    # --- ARTIFACT MANAGER: Render Plan speichern ---
    render_plan = {
        "video": str(video),
        "target_resolution": f"{target_w}x{target_h}",
        "music": str(music_file) if music_file else None,
        "clips": [
            {
                "id": i,
                "reel_id": h.reel_id or f"reel_{i:02d}",
                "filename": h.filename or build_reel_filename(i, h.label),
                "start": h.start,
                "end": h.end,
                "title": h.label,
                "finalized": True,
            }
            for i, h in enumerate(marks, 1)
        ],
    }
    plan_path = (
        ws.render_dir / f"render_plan_clip_{clip_index:02d}.json"
        if clip_index is not None
        else ws.render_plan_path
    )
    save_json(plan_path, render_plan)
    if clip_index is None:
        ws.update_manifest({"pipeline_version": "2.5", "whisper_model": settings.whisper_model})

    # 5. Iterative Vorbereitung & Batch Rendering (persistiert .ass/.srt & .part.mp4 in work/03_render/)
    t_start_render = time.time()
    render_jobs = []
    skip_existing = not force_rebuild
    if clip_index is None and ws.manifest_path.exists():
        manifest_render = (ws.load_manifest().get("stages") or {}).get("render") or {}
        if manifest_render.get("config_hash") and manifest_render.get("config_hash") != render_hash:
            skip_existing = False

    # Phase 1: Vorbereitung (Tracking etc.) - Sequentiell, da Tracking auch GPU nutzt
    logger.info("🎬 Bereite Render-Jobs vor (Tracking & Analyse)...")
    for local_idx, h in enumerate(marks, start=1):
        job_idx = clip_index if (clip_index is not None and len(marks) == 1) else local_idx
        job = prepare_render_job(
            idx=job_idx,
            h=h,
            video_path=video,
            out_dir=ws.deliverables_dir,
            json_path=transcription_json,
            temp_dir_path=ws.render_dir,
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
            skip_existing=skip_existing,
            staging_dir=ws.render_dir,
        )
        render_jobs.append(job)

    # Phase 2: Batch Rendering - Parallel mit GPU-Semaphore
    logger.info(f"⚡ Starte paralleles Batch-Rendering für {len(render_jobs)} Clips...")
    rendered_files = run_batch_render(render_jobs)
    if render_jobs and len(rendered_files) < len(render_jobs):
        ws.log_step(
            "Video Rendering",
            "FAILED",
            duration_sec=time.time() - t_start_render,
            details=f"{len(rendered_files)}/{len(render_jobs)} clips rendered",
        )
        raise RuntimeError(
            f"Rendering fehlgeschlagen: nur {len(rendered_files)}/{len(render_jobs)} Clips erfolgreich gerendert."
        )

    if clip_index is None:
        ws.prune_stale_deliverables([job.out_file.name for job in render_jobs])
        ws.mark_stage_complete(
            "render",
            render_hash,
            outputs={"clips": [job.out_file.name for job in render_jobs]},
        )

    ws.log_step(
        "Video Rendering",
        "SUCCESS",
        duration_sec=time.time() - t_start_render,
        details=f"{len(rendered_files)} clips rendered",
    )
    return ws


def render_prepared_clips(
    *,
    video_path: Path,
    clip_items: Sequence[Dict[str, Any]],
    workspace: RunWorkspace,
    music_dir: Optional[Path] = None,
    force_rebuild: bool = False,
) -> List[Path]:
    """Render all pre-validated clips of a video in a single in-process batch pass.

    Probes source video geometry once, instantiates FaceTracker/FFmpegRenderer/
    SubtitleProcessor once, prepares all RenderJobs into ``workspace.render_dir``,
    and dispatches a single ``run_batch_render(jobs)`` call (zero nested pools).
    """
    video = Path(video_path).resolve()
    if settings.nvenc:
        available = detect_available_nvenc_codecs()
        if "h264_nvenc" not in available:
            logger.warning(
                "NVENC 'h264_nvenc' nicht verfügbar. Automatischer Fallback auf CPU (libx264)."
            )
            settings.nvenc = False

    src_w, src_h = probe_wh(video)
    target_w, target_h = 1080, 1920

    effective_music_dir = music_dir or settings.music_dir
    music_file = get_random_music(effective_music_dir) if effective_music_dir else None
    if music_file:
        logger.info(f"🎵 Nutze Hintergrundmusik: {music_file.name}")

    renderer = FFmpegRenderer()
    tracker = FaceTracker()
    sub_processor = SubtitleProcessor()

    render_hash = workspace.compute_stage_hash(
        {
            "overlay_title": settings.overlay_title,
            "overlay_fontsize": settings.overlay_fontsize,
            "overlay_margin_top": settings.overlay_margin_top,
            "blur_bg": settings.blur_bg,
            "face_track": settings.face_track,
            "color_grade": settings.color_grade,
            "loudnorm": settings.loudnorm,
            "ffmpeg_crf": settings.ffmpeg_crf,
            "ffmpeg_preset": settings.ffmpeg_preset,
            "music_volume": settings.music_volume,
        }
    )

    skip_existing = not force_rebuild
    if workspace.manifest_path.exists():
        manifest_render = (workspace.load_manifest().get("stages") or {}).get("render") or {}
        if manifest_render.get("config_hash") and manifest_render.get("config_hash") != render_hash:
            skip_existing = False

    render_plan = {
        "video": str(video),
        "target_resolution": f"{target_w}x{target_h}",
        "music": str(music_file) if music_file else None,
        "clips": [
            {
                "id": item["idx"],
                "reel_id": item.get("reel_id") or f"reel_{item['idx']:02d}",
                "filename": item.get("filename")
                or build_reel_filename(item["idx"], item["title"]),
                "start": item["start"],
                "end": item["end"],
                "title": item["title"],
                "finalized": True,
            }
            for item in clip_items
        ],
    }
    save_json(workspace.render_plan_path, render_plan)
    workspace.update_manifest({"pipeline_version": "2.5", "whisper_model": settings.whisper_model})

    t_start = time.time()
    render_jobs: List[RenderJob] = []
    for item in clip_items:
        idx = int(item["idx"])
        highlight = Highlight(
            start=float(item["start"]),
            end=float(item["end"]),
            label=str(item["title"]),
            finalized=bool(item.get("finalized", True)),
            reel_id=item.get("reel_id") or f"reel_{idx:02d}",
            filename=item.get("filename") or build_reel_filename(idx, str(item["title"])),
        )
        srt_arg = item.get("final_srt_arg")
        json_arg = item.get("final_json_arg")
        job = prepare_render_job(
            idx=idx,
            h=highlight,
            video_path=video,
            out_dir=workspace.deliverables_dir,
            json_path=Path(json_arg) if json_arg else None,
            temp_dir_path=workspace.render_dir,
            src_w=src_w,
            src_h=src_h,
            target_w=target_w,
            target_h=target_h,
            renderer=renderer,
            tracker=tracker,
            sub_processor=sub_processor,
            music_file=music_file,
            subtitles_path=Path(srt_arg) if srt_arg else None,
            skip_existing=skip_existing,
            staging_dir=workspace.render_dir,
        )
        render_jobs.append(job)

    logger.info(f"⚡ Starte paralleles Batch-Rendering für {len(render_jobs)} Clips...")
    rendered_files = run_batch_render(render_jobs)
    workspace.prune_stale_deliverables([job.out_file.name for job in render_jobs])
    workspace.mark_stage_complete(
        "render",
        render_hash,
        outputs={"clips": [p.name for p in rendered_files]},
    )
    workspace.log_step(
        "Video Rendering",
        "SUCCESS" if len(rendered_files) == len(render_jobs) else "PARTIAL",
        duration_sec=time.time() - t_start,
        details=f"{len(rendered_files)}/{len(render_jobs)} clips rendered",
    )
    return rendered_files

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
