#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Headless PipelineService exposing stage-granular execution, live events, and cancellation."""

import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from loguru import logger

from core.artifacts import (
    RunWorkspace,
    build_reel_filename,
    generate_review_preview_html,
    load_json,
    save_json,
    save_text,
)
from core.commands import CancelledError, CancelToken, run_command_streaming
from core.config import Settings, settings as default_settings
from core.llm_client import UnifiedLLM
from core.span_contract import ClipSpan, ensure_no_finalized_overlap, validate_span
from core.time_utils import parse_time_to_seconds, seconds_to_hms_ms
from domains.highlights.parser import Highlight
from domains.highlights.pipeline import generate_reel_spans
from domains.social.captions import format_reel_markdown_block
from domains.transcription.processor import SubtitleProcessor
from domains.transcription.whisperx_runner import build_whisperx_cmd, build_whisperx_env
from domains.video.hardware import detect_available_nvenc_codecs, probe_hardware_preflight
from domains.video.media import get_random_music, probe_wh
from domains.video.renderer import FFmpegRenderer, RenderJob, run_batch_render
from domains.vision.tracker import FaceTracker
from video_highlight_pipeline_smart import prepare_render_job


@dataclass
class PipelineEvent:
    """Structured event emitted by PipelineService for CLI/Web/TUI consumers."""

    stage: str
    status: str
    message: str = ""
    pct: Optional[float] = None
    reel_id: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "status": self.status,
            "message": self.message,
            "pct": self.pct,
            "reel_id": self.reel_id,
            "timestamp": self.timestamp,
            "data": self.data,
        }


EventCallback = Callable[[PipelineEvent], None]


class PipelineService:
    """Headless, thread-safe service facade for running and editing reel workflows.

    - Owns a deep copy of ``Settings`` (never mutates ``core.config.settings``).
    - Emits typed ``PipelineEvent`` callbacks for live progress & log streaming.
    - Supports cooperative, run-scoped cancellation via ``CancelToken``.
    - Splits execution into explicit stages suitable for GUI human-in-the-loop QA.
    """

    def __init__(
        self,
        *,
        settings_obj: Optional[Settings] = None,
        event_callback: Optional[EventCallback] = None,
        cancel_token: Optional[CancelToken] = None,
    ):
        source = settings_obj if settings_obj is not None else default_settings
        self.settings: Settings = source.model_copy(deep=True)
        self.event_callback = event_callback
        self.cancel_token = cancel_token or CancelToken()

    def _emit(
        self,
        stage: str,
        status: str,
        message: str = "",
        *,
        pct: Optional[float] = None,
        reel_id: Optional[str] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self.event_callback is None:
            return
        event = PipelineEvent(
            stage=stage,
            status=status,
            message=message,
            pct=pct,
            reel_id=reel_id,
            data=data or {},
        )
        try:
            self.event_callback(event)
        except Exception as exc:
            logger.debug(f"PipelineService event callback error ignored: {exc}")

    def cancel(self) -> None:
        """Cancel this run and terminate only subprocesses belonging to this run_id."""
        self.cancel_token.cancel()
        self._emit("pipeline", "cancelled", f"Run '{self.cancel_token.run_id}' cancelled.")

    def preflight(self) -> Dict[str, Any]:
        """Validate LLM provider/model/key wiring and local hardware without network calls."""
        report = UnifiedLLM.from_settings(self.settings).preflight_check()
        report["hardware"] = probe_hardware_preflight(
            require_cuda=str(self.settings.whisper_device).lower() == "cuda",
            require_nvenc=bool(self.settings.nvenc),
        )
        return report

    def open_workspace(
        self,
        video_path: Path,
        out_root: Optional[Path] = None,
        *,
        force_rebuild: bool = False,
        run_tag: Optional[str] = None,
    ) -> RunWorkspace:
        root = Path(out_root) if out_root is not None else Path(self.settings.out_root)
        ws = RunWorkspace(
            out_root=root.resolve(),
            video_path=Path(video_path).resolve(),
            force_rebuild=force_rebuild,
            run_tag=run_tag,
        )
        if run_tag:
            base_ws = RunWorkspace(out_root=root.resolve(), video_path=Path(video_path).resolve())
            ws.link_or_copy_transcription_from(base_ws)
        return ws

    def _find_transcription(self, ws: RunWorkspace, video: Path) -> Dict[str, Optional[Path]]:
        srt_path = None
        json_path = None
        for stem in (video.stem, ws.video_slug):
            cand_srt = ws.transcription_dir / f"{stem}.srt"
            cand_json = ws.transcription_dir / f"{stem}.json"
            if srt_path is None and cand_srt.exists():
                srt_path = cand_srt
            if json_path is None and cand_json.exists():
                json_path = cand_json
        return {"srt": srt_path, "json": json_path}

    def _transcription_hash(self, workspace: RunWorkspace) -> str:
        return workspace.compute_stage_hash(
            {
                "whisper_model": self.settings.whisper_model,
                "whisper_language": self.settings.whisper_language,
                "align_model": self.settings.align_model,
                "diarization_enabled": self.settings.diarization_enabled,
            }
        )

    def _editorial_hash(self, workspace: RunWorkspace) -> str:
        return workspace.compute_stage_hash(
            {
                "llm_provider": self.settings.llm_provider,
                "target_count": self.settings.target_count,
                "max_highlights": self.settings.max_highlights,
                "span_min": self.settings.span_min,
                "span_max": self.settings.span_max,
                "title_min": self.settings.title_min,
                "title_max": self.settings.title_max,
                "spelling_mode": self.settings.spelling_mode,
            }
        )

    def transcribe(
        self,
        video_path: Path,
        workspace: RunWorkspace,
        *,
        force: bool = False,
    ) -> Dict[str, Optional[Path]]:
        """Run WhisperX with live log streaming and cooperative cancellation."""
        self.cancel_token.raise_if_cancelled("before transcription")
        video = Path(video_path).resolve()
        found = self._find_transcription(workspace, video)
        t_hash = self._transcription_hash(workspace)
        if (
            not (force or workspace.force_rebuild)
            and found["srt"]
            and found["json"]
            and workspace.is_stage_fresh("transcription", t_hash, [found["srt"], found["json"]])
        ):
            self._emit("transcription", "done", "Vorhandene Transkription wiederverwendet.", pct=100.0)
            workspace.log_step("Transcription", "SKIPPED", details="Stage hash matches")
            return found

        self._emit("transcription", "start", f"Starte WhisperX für {video.name}...", pct=0.0)
        t_start = time.time()
        cmd = build_whisperx_cmd(video, workspace.transcription_dir, self.settings)
        env = build_whisperx_env(no_cudnn=bool(self.settings.no_cudnn))

        try:
            run_command_streaming(
                cmd,
                env=env,
                on_stdout_line=lambda line: self._emit("transcription", "log", line),
                on_stderr_line=lambda line: self._emit("transcription", "log", line),
                cancel_token=self.cancel_token,
            )
        except CancelledError:
            workspace.log_step("Transcription", "CANCELLED", duration_sec=time.time() - t_start)
            self._emit("transcription", "cancelled", "Transkription abgebrochen.")
            raise

        found = self._find_transcription(workspace, video)
        workspace.mark_stage_complete(
            "transcription",
            t_hash,
            outputs={
                "srt": found["srt"].name if found["srt"] else None,
                "json": found["json"].name if found["json"] else None,
            },
        )
        workspace.log_step("Transcription", "SUCCESS", duration_sec=time.time() - t_start)
        self._emit("transcription", "done", "Transkription abgeschlossen.", pct=100.0)
        return found

    def curate_and_cut(
        self,
        workspace: RunWorkspace,
        *,
        srt_input: Path,
        transcription_json: Optional[Path] = None,
        auto_sermon: bool = False,
        church_yaml: Optional[Path] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Run highlight summarization, bidirectional cutting, titles, and captions."""
        self.cancel_token.raise_if_cancelled("before editorial")
        editorial_hash = self._editorial_hash(workspace)
        force_effective = bool(force or workspace.force_rebuild)

        if not force_effective:
            manifest = workspace.load_manifest()
            editorial_stage = (manifest.get("stages") or {}).get("editorial") or {}
            editorial_outputs = (
                editorial_stage.get("outputs") if isinstance(editorial_stage, dict) else {}
            ) or {}
            if editorial_outputs.get("manual_edit") and workspace.spans_json_path.exists():
                spans = self.load_spans(workspace)
                self._emit(
                    "editorial",
                    "warning",
                    "Manuell bearbeitete Spans bleiben erhalten (force=True zum Überschreiben).",
                    pct=100.0,
                    data={"spans": spans},
                )
                workspace.log_step("LLM Highlights", "SKIPPED", details="Manual edits preserved")
                return {"spans": spans, "artifacts": {"spans_json": workspace.spans_json_path}}

            if workspace.is_stage_fresh(
                "editorial",
                editorial_hash,
                [workspace.spans_json_path, workspace.highlights_json_path],
            ):
                spans = self.load_spans(workspace)
                self._emit(
                    "editorial",
                    "done",
                    "Vorhandene Editorial-Ergebnisse wiederverwendet.",
                    pct=100.0,
                    data={"spans": spans},
                )
                workspace.log_step("LLM Highlights", "SKIPPED", details="Stage hash matches")
                return {"spans": spans, "artifacts": {"spans_json": workspace.spans_json_path}}

        self._emit("editorial", "start", f"Analysiere Highlights & Spans aus {Path(srt_input).name}...", pct=0.0)
        t_start = time.time()
        had_existing = workspace.spans_json_path.exists() or workspace.highlights_json_path.exists()
        res = generate_reel_spans(
            srt_input=Path(srt_input),
            work_dir=workspace.editorial_dir,
            settings_obj=self.settings,
            transcription_json=Path(transcription_json) if transcription_json else None,
            force_rebuild=force_effective or had_existing,
            church_yaml=church_yaml,
            captions_out=workspace.captions_md_path,
            preview_out=workspace.preview_html_path,
            auto_sermon=auto_sermon,
        )
        self.cancel_token.raise_if_cancelled("after editorial")

        if res.get("captions_md") and Path(res["captions_md"]).exists():
            workspace.sync_social_copy(Path(res["captions_md"]))

        spans = self.load_spans(workspace)
        workspace.mark_stage_complete(
            "editorial",
            editorial_hash,
            outputs={"spans_count": len(spans)},
        )
        workspace.log_step("LLM Highlights", "SUCCESS", duration_sec=time.time() - t_start)
        self._emit("editorial", "done", f"{len(spans)} Reels vorbereitet.", pct=100.0, data={"spans": spans})
        return {"spans": spans, "artifacts": res}

    def load_spans(self, workspace: RunWorkspace) -> List[Dict[str, Any]]:
        if not workspace.spans_json_path.exists():
            return []
        raw = load_json(workspace.spans_json_path)
        if isinstance(raw, dict):
            items = raw.get("highlights", [])
        elif isinstance(raw, list):
            items = raw
        else:
            return []
        return [item for item in items if isinstance(item, dict)]

    def save_edited_spans(
        self,
        workspace: RunWorkspace,
        spans: Sequence[Dict[str, Any]],
        *,
        media_duration: Optional[float] = None,
    ) -> Dict[str, Path]:
        """Validate edited spans and atomically sync reel_spans.json, reels_content.md, and preview.html."""
        normalized: List[Dict[str, Any]] = []
        validated_spans: List[ClipSpan] = []
        md_blocks: List[str] = []

        for idx, raw in enumerate(spans, start=1):
            start_sec = parse_time_to_seconds(raw.get("start", 0.0))
            end_sec = parse_time_to_seconds(raw.get("end", 0.0))
            title = str(raw.get("title", f"Reel {idx}")).strip() or f"Reel {idx}"

            validated = validate_span(
                ClipSpan(start=start_sec, end=end_sec, title=title, finalized=True),
                media_duration=media_duration,
                min_duration=self.settings.span_min,
                max_duration=self.settings.max_window,
            )
            validated_spans.append(validated)

            reel_id = str(raw.get("reel_id") or f"reel_{idx:02d}").strip()
            filename = build_reel_filename(idx, title)
            monday = raw.get("monday") or {"headline": title, "body": ""}
            friday = raw.get("friday") or {"headline": title, "body": ""}
            monday_clean = {
                "headline": str(monday.get("headline", title)),
                "body": str(monday.get("body", "")),
            }
            friday_clean = {
                "headline": str(friday.get("headline", title)),
                "body": str(friday.get("body", "")),
            }

            record = {
                "reel_id": reel_id,
                "filename": filename,
                "start": seconds_to_hms_ms(validated.start),
                "end": seconds_to_hms_ms(validated.end),
                "title": title,
                "monday": monday_clean,
                "friday": friday_clean,
                "finalized": True,
            }
            normalized.append(record)
            md_blocks.append(
                format_reel_markdown_block(
                    reel_index=idx,
                    title=title,
                    filename=filename,
                    start_sec=validated.start,
                    end_sec=validated.end,
                    monday=monday_clean,
                    friday=friday_clean,
                )
            )

        ensure_no_finalized_overlap(validated_spans)

        save_json(workspace.spans_json_path, normalized, overwrite=True)
        save_text(workspace.captions_md_path, "\n".join(md_blocks), overwrite=True)
        generate_review_preview_html(normalized, workspace.preview_html_path)
        workspace.mark_stage_complete(
            "editorial",
            self._editorial_hash(workspace),
            outputs={"spans_count": len(normalized), "manual_edit": True},
        )
        self._emit("editorial", "done", f"{len(normalized)} Spans & Captions gespeichert.")

        return {
            "spans_json": workspace.spans_json_path,
            "captions_md": workspace.captions_md_path,
            "preview_html": workspace.preview_html_path,
        }

    def render_reels(
        self,
        video_path: Path,
        workspace: RunWorkspace,
        *,
        reel_ids: Optional[Sequence[str]] = None,
        srt_input: Optional[Path] = None,
        transcription_json: Optional[Path] = None,
        music_dir: Optional[Path] = None,
        force: bool = False,
    ) -> List[Path]:
        """Render all reels or a selected subset (``reel_ids``) with live progress & cancellation."""
        self.cancel_token.raise_if_cancelled("before render")
        video = Path(video_path).resolve()
        all_spans = self.load_spans(workspace)
        if not all_spans:
            raise ValueError(f"Keine Spans in {workspace.spans_json_path} gefunden.")

        selective_ids = set(reel_ids) if reel_ids else None
        selected: List[tuple[int, Dict[str, Any]]] = []
        for idx, span in enumerate(all_spans, start=1):
            rid = str(span.get("reel_id") or f"reel_{idx:02d}")
            if selective_ids is None or rid in selective_ids:
                selected.append((idx, span))

        if not selected:
            raise ValueError(f"Keine passenden Reels für Filter {reel_ids!r} gefunden.")

        if self.settings.nvenc:
            available = detect_available_nvenc_codecs()
            if "h264_nvenc" not in available:
                self.settings.nvenc = False

        src_w, src_h = probe_wh(video)
        target_w, target_h = 1080, 1920

        effective_music_dir = music_dir or self.settings.music_dir
        music_file = get_random_music(effective_music_dir) if effective_music_dir else None

        found_trans = self._find_transcription(workspace, video)
        corrected_json = workspace.editorial_dir / "transcription_corrected.json"
        eff_json = (
            Path(transcription_json)
            if transcription_json is not None
            else (corrected_json if corrected_json.exists() else found_trans["json"])
        )
        eff_srt = Path(srt_input) if srt_input is not None else found_trans["srt"]

        renderer = FFmpegRenderer(settings_obj=self.settings)
        tracker = FaceTracker()
        sub_processor = SubtitleProcessor()

        skip_existing = (not force) and (not workspace.force_rebuild) and (selective_ids is None)
        t_start = time.time()
        self._emit("render", "start", f"Starte Rendering für {len(selected)} Reel(s)...", pct=0.0)

        jobs: List[RenderJob] = []
        for idx, span in selected:
            self.cancel_token.raise_if_cancelled(f"prepare reel {idx}")
            rid = str(span.get("reel_id") or f"reel_{idx:02d}")
            title = str(span.get("title", f"Reel {idx}"))
            filename = str(span.get("filename") or build_reel_filename(idx, title))
            start_s = parse_time_to_seconds(span.get("start", 0.0))
            end_s = parse_time_to_seconds(span.get("end", 0.0))

            highlight = Highlight(
                start=start_s,
                end=end_s,
                label=title,
                finalized=True,
                reel_id=rid,
                filename=filename,
            )

            def _make_progress_cb(target_rid: str) -> Callable[[float], None]:
                return lambda pct: self._emit(
                    "render",
                    "progress",
                    f"{target_rid}: {pct:.0f}%",
                    pct=pct,
                    reel_id=target_rid,
                )

            def _make_log_cb(target_rid: str) -> Callable[[str], None]:
                return lambda line: self._emit(
                    "render", "log", line, reel_id=target_rid
                )

            job = prepare_render_job(
                idx=idx,
                h=highlight,
                video_path=video,
                out_dir=workspace.deliverables_dir,
                json_path=eff_json,
                temp_dir_path=workspace.render_dir,
                src_w=src_w,
                src_h=src_h,
                target_w=target_w,
                target_h=target_h,
                renderer=renderer,
                tracker=tracker,
                sub_processor=sub_processor,
                music_file=music_file,
                subtitles_path=eff_srt,
                skip_existing=skip_existing,
                staging_dir=workspace.render_dir,
                settings_obj=self.settings,
                cancel_token=self.cancel_token,
                on_progress=_make_progress_cb(rid),
                on_log=_make_log_cb(rid),
            )
            jobs.append(job)

        try:
            rendered = run_batch_render(
                jobs,
                max_parallel=self.settings.max_parallel_renders,
                cancel_token=self.cancel_token,
            )
        except CancelledError:
            workspace.log_step("Video Rendering", "CANCELLED", duration_sec=time.time() - t_start)
            self._emit("render", "cancelled", "Rendering abgebrochen.")
            raise

        if selective_ids is None:
            expected = [
                str(s.get("filename") or build_reel_filename(i, str(s.get("title", ""))))
                for i, s in enumerate(all_spans, start=1)
            ]
            workspace.prune_stale_deliverables(expected)

        render_hash = workspace.compute_stage_hash(
            {
                "overlay_title": self.settings.overlay_title,
                "blur_bg": self.settings.blur_bg,
                "face_track": self.settings.face_track,
                "color_grade": self.settings.color_grade,
                "loudnorm": self.settings.loudnorm,
                "ffmpeg_crf": self.settings.ffmpeg_crf,
                "ffmpeg_preset": self.settings.ffmpeg_preset,
            }
        )
        workspace.mark_stage_complete(
            "render",
            render_hash,
            outputs={"clips": [p.name for p in rendered]},
        )
        workspace.log_step(
            "Video Rendering",
            "SUCCESS",
            duration_sec=time.time() - t_start,
            details=f"{len(rendered)}/{len(jobs)} clips rendered",
        )
        self._emit(
            "render",
            "done",
            f"{len(rendered)}/{len(jobs)} Reels gerendert.",
            pct=100.0,
            data={"files": [str(p) for p in rendered]},
        )
        return rendered

    def run_full_pipeline(
        self,
        video_path: Path,
        out_root: Optional[Path] = None,
        *,
        srt_input: Optional[Path] = None,
        transcription_json: Optional[Path] = None,
        force: bool = False,
        run_tag: Optional[str] = None,
        auto_sermon: bool = False,
        church_yaml: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Run transcription -> curation/cutting -> rendering end-to-end without console prompts."""
        ws = self.open_workspace(video_path, out_root=out_root, force_rebuild=force, run_tag=run_tag)
        if srt_input is None:
            trans = self.transcribe(video_path, ws, force=force)
            eff_srt = trans["srt"]
            eff_json = transcription_json or trans["json"]
        else:
            eff_srt = Path(srt_input)
            eff_json = Path(transcription_json) if transcription_json else None

        if eff_srt is None:
            raise RuntimeError("Transkription hat keine SRT-Datei erzeugt.")

        editorial = self.curate_and_cut(
            ws,
            srt_input=eff_srt,
            transcription_json=eff_json,
            auto_sermon=auto_sermon,
            church_yaml=church_yaml,
            force=force,
        )
        rendered = self.render_reels(
            video_path,
            ws,
            srt_input=editorial["artifacts"].get("sermon_srt") or eff_srt,
            transcription_json=editorial["artifacts"].get("corrected_json") or eff_json,
            force=force,
        )
        return {
            "workspace": ws,
            "spans": editorial["spans"],
            "rendered_files": rendered,
            "captions_md": ws.captions_md_path,
            "preview_html": ws.preview_html_path,
        }
