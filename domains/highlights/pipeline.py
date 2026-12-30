#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
domains/highlights/pipeline.py
------------------------------
Einheitliche Highlight- und Span-Pipeline für Einzelvideo (`main.py`, `run_reel.sh`,
`video_highlight_pipeline_smart.py`) und Batch-Orchestrierung (`batch_reels.py`).

Nutzt typisierte Request-Dataclasses (`SummarizerRequest`, `SpanBuilderRequest`)
statt ad-hoc `SimpleNamespace`-Objekten.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from loguru import logger


@dataclass
class SummarizerRequest:
    """Typed parameter object for ``srt_summarizer_local.run``."""

    srt: str
    out_dir: str
    export_sermon_srt: Optional[str] = None
    max_highlights: int = 10
    config: str = "config.yaml"
    model: Optional[str] = None
    llm_provider: Optional[str] = None
    provider_explicit: bool = False
    model_explicit: bool = False
    allow_cloud_fallback: Optional[bool] = None
    gemini_api_key: Optional[str] = None
    openrouter_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    sermon_start: Optional[str] = None
    sermon_end: Optional[str] = None
    strict_snap_tol: int = 8
    fix_spelling: bool = False
    auto_sermon: bool = False
    verify_sermon_bounds: bool = True
    min_sermon_minutes: int = 10
    preset: str = "reel"
    min_gap_sec: int = 75
    timeout: int = 900
    force: bool = False


@dataclass
class SpanBuilderRequest:
    """Typed parameter object for ``build_highlight_spans.run_span_builder``."""

    highlights: str
    srt: str
    out_md: str
    out_json: Optional[str] = None
    captions_out: Optional[str] = None
    preview_out: Optional[str] = None
    transcription_json: Optional[str] = None
    target_count: int = 6
    target_min: int = 15
    target_max: int = 32
    span_target_min: Optional[int] = 20
    span_target_max: Optional[int] = 28
    min_gap_sec: int = 75
    spelling_mode: Optional[str] = "clips"
    llm_titles: bool = True
    no_llm: bool = False
    config: str = "config.yaml"
    llm_model: Optional[str] = None
    llm_provider: Optional[str] = None
    provider_explicit: bool = False
    model_explicit: bool = False
    allow_cloud_fallback: Optional[bool] = None
    gemini_api_key: Optional[str] = None
    openrouter_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    gemini_model: Optional[str] = None
    title_min: Optional[int] = 3
    title_max: Optional[int] = 6
    church_yaml: Optional[str] = None
    end_boundary: Optional[str] = "end"
    end_forward_tol: Optional[int] = 2
    title_model: Optional[str] = None
    scoring_model: Optional[str] = None
    cutting_model: Optional[str] = None
    caption_model: Optional[str] = None
    force: bool = False


def _active_model_for_settings(settings_obj: Any) -> Optional[str]:
    provider = str(getattr(settings_obj, "llm_provider", "ollama") or "ollama").lower()
    if provider in ("gemini", "gemini-api"):
        return getattr(settings_obj, "gemini_model", None)
    if provider == "openrouter":
        return getattr(settings_obj, "openrouter_model", None)
    if provider == "openai":
        return getattr(settings_obj, "openai_model", None) or getattr(
            settings_obj, "llm_model", None
        )
    if provider == "ollama":
        return getattr(settings_obj, "ollama_model", None) or getattr(
            settings_obj, "llm_model", None
        )
    if provider == "llama-server":
        return getattr(settings_obj, "llama_server_model", None) or getattr(
            settings_obj, "llm_model", None
        )
    return getattr(settings_obj, "llm_model", None)


def generate_reel_spans(
    *,
    srt_input: Path,
    work_dir: Path,
    settings_obj: Any,
    transcription_json: Optional[Path] = None,
    force_rebuild: bool = False,
    config_path: str = "config.yaml",
    church_yaml: Optional[Path] = None,
    captions_out: Optional[Path] = None,
    preview_out: Optional[Path] = None,
    auto_sermon: bool = False,
) -> Dict[str, Optional[Path]]:
    """Run the unified Summarizer + Span-Builder pipeline in-process."""
    import build_highlight_spans as spans_mod
    import srt_summarizer_local as summ_mod

    srt_path = Path(srt_input)
    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = srt_path.stem
    sermon_srt = out_dir / f"{stem}_predigt.srt"
    highlights_json = out_dir / "highlights.json"
    spans_md = out_dir / "highlight_spans.md"
    spans_json = out_dir / "reel_spans.json"
    captions_md = (
        Path(captions_out) if captions_out is not None else (out_dir / "reels_content.md")
    )
    preview_html = (
        Path(preview_out) if preview_out is not None else (out_dir / "preview.html")
    )
    corrected_json = out_dir / "transcription_corrected.json"
    summary_md = out_dir / "summary.md"

    provider = str(getattr(settings_obj, "llm_provider", "ollama") or "ollama")
    active_model = _active_model_for_settings(settings_obj)
    provider_explicit = bool(getattr(settings_obj, "llm_provider_explicit", False))
    model_explicit = bool(getattr(settings_obj, "model_explicit", False))
    allow_cloud_fallback = getattr(settings_obj, "allow_cloud_fallback", None)

    if not (highlights_json.exists() and sermon_srt.exists()) or force_rebuild:
        logger.info(f"✨ Einheitlicher Summarizer startet für {srt_path.name}...")
        summ_req = SummarizerRequest(
            srt=str(srt_path),
            out_dir=str(out_dir),
            export_sermon_srt=str(sermon_srt),
            max_highlights=int(getattr(settings_obj, "max_highlights", 10)),
            config=str(config_path),
            model=active_model,
            llm_provider=provider,
            provider_explicit=provider_explicit,
            model_explicit=model_explicit,
            allow_cloud_fallback=allow_cloud_fallback,
            strict_snap_tol=int(getattr(settings_obj, "strict_snap_tol", 8)),
            fix_spelling=bool(getattr(settings_obj, "fix_spelling", False)),
            auto_sermon=bool(auto_sermon),
            verify_sermon_bounds=bool(getattr(settings_obj, "verify_sermon_bounds", True)),
            preset=str(getattr(settings_obj, "summarizer_preset", "reel")),
            min_gap_sec=int(getattr(settings_obj, "min_gap_sec", 75)),
            timeout=int(getattr(settings_obj, "summarizer_timeout", 900)),
            force=bool(force_rebuild),
        )
        summ_mod.run(summ_req)

    effective_srt = sermon_srt if sermon_srt.exists() else srt_path

    if not spans_json.exists() or force_rebuild:
        logger.info(
            f"✂️ Einheitlicher Span- & Caption-Builder startet für {highlights_json.name}..."
        )
        default_church = Path("besuchen.md")
        resolved_church = (
            church_yaml
            if church_yaml is not None
            else (default_church if default_church.exists() else None)
        )
        span_req = SpanBuilderRequest(
            highlights=str(highlights_json),
            srt=str(effective_srt),
            out_md=str(spans_md),
            out_json=str(spans_json),
            captions_out=str(captions_md),
            preview_out=str(preview_html),
            transcription_json=(
                str(transcription_json)
                if transcription_json and Path(transcription_json).exists()
                else None
            ),
            target_count=int(getattr(settings_obj, "target_count", 6)),
            target_min=int(getattr(settings_obj, "span_min", 15)),
            target_max=int(getattr(settings_obj, "span_max", 32)),
            span_target_min=getattr(settings_obj, "span_target_min", 20),
            span_target_max=getattr(settings_obj, "span_target_max", 28),
            min_gap_sec=int(getattr(settings_obj, "min_gap_sec", 75)),
            spelling_mode=getattr(settings_obj, "spelling_mode", "clips"),
            llm_titles=bool(getattr(settings_obj, "llm_titles", True)),
            config=str(config_path),
            llm_model=active_model,
            llm_provider=provider,
            provider_explicit=provider_explicit,
            model_explicit=model_explicit,
            allow_cloud_fallback=allow_cloud_fallback,
            gemini_model=getattr(settings_obj, "gemini_model", None),
            title_min=getattr(settings_obj, "title_min", 3),
            title_max=getattr(settings_obj, "title_max", 6),
            church_yaml=str(resolved_church) if resolved_church else None,
            end_boundary=getattr(settings_obj, "end_boundary", "end"),
            end_forward_tol=getattr(settings_obj, "end_forward_tol", 2),
            force=bool(force_rebuild),
        )
        spans_mod.run_span_builder(span_req)

    return {
        "spans_json": spans_json if spans_json.exists() else highlights_json,
        "spans_md": spans_md if spans_md.exists() else None,
        "captions_md": captions_md if captions_md.exists() else None,
        "preview_html": preview_html if preview_html.exists() else None,
        "corrected_json": corrected_json if corrected_json.exists() else None,
        "sermon_srt": effective_srt,
        "summary_md": summary_md if summary_md.exists() else None,
    }
