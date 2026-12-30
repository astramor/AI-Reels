#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
build_highlight_spans.py
------------------------
Thin CLI and span-orchestration entry point delegating domain logic to:
- ``domains/highlights/scoring.py`` (candidate scoring & timeline balancing)
- ``domains/highlights/cutter.py`` (bidirectional LLM + prosodic cutting)
- ``domains/social/church_schedule.py`` (parish schedule parsing)
- ``domains/social/captions.py`` (title, hashtag & Monday/Friday copywriting)
"""

import argparse
import json
import math
import os
import pathlib
from typing import Optional

import yaml
from loguru import logger

from core.artifacts import build_reel_filename, generate_review_preview_html, save_json
from core.commands import warn_deprecated_api_key_flags
from core.config import load_dotenv_into_environ
from core.llm_client import UnifiedLLM, set_step_llm_override
from core.prompts import (  # noqa: F401
    BATCH_CONTENT_SYSTEM_PROMPT,
    BATCH_CONTENT_USER_PROMPT,
    BATCH_CUTTER_SYSTEM_PROMPT,
    BATCH_CUTTER_USER_PROMPT,
    CUTTER_SYSTEM_PROMPT,
    CUTTER_USER_PROMPT,
    DEFAULT_REEL_HASHTAGS,
    GEMINI_BATCH_SYSTEM_PROMPT,
    GEMINI_BATCH_USER_TEMPLATE,
    GEMINI_PROMPT_CAPTION_FRIDAY,
    GEMINI_PROMPT_CAPTION_MONDAY,
    OLLAMA_PROMPT_CAPTION_FRIDAY,
    OLLAMA_PROMPT_CAPTION_MONDAY,
    OLLAMA_PROMPT_PICK_END,
    OLLAMA_PROMPT_RETRY_LAZY,
    OLLAMA_PROMPT_TABLOID_TRANSFORM,
    SCORE_SYSTEM_PROMPT,
    SCORE_USER_PROMPT,
)
from core.span_contract import (
    ClipSpan,
    SpanValidationError,
    ensure_no_finalized_overlap,
)
from core.time_utils import parse_time_to_seconds, seconds_to_hms, seconds_to_hms_ms
from domains.highlights.cutter import (  # noqa: F401
    PROMPT_PICK_END,
    _ends_with_real_sentence,
    _validate_cue_boundary,
    collect_context_timed,
    cut_clip_bidirectionally,
    cut_clips_batch,
    extract_clip_transcript,
    extract_timestamp_from_llm_response,
    finalize_clip_span,
    load_srt,
    parse_highlights_json,
    parse_longlist,
    resolve_prosodic_end_under_max,
)
from domains.highlights.scoring import (  # noqa: F401
    _fallback_balance,
    _position_label,
    _step_llm,
    balance_highlights_from_data,
    score_candidates_with_llm,
)
from domains.social.captions import (  # noqa: F401
    PROMPT_RETRY_LAZY,
    PROMPT_TABLOID_TRANSFORM,
    build_friday_info_block,
    clean_title_final,
    ensure_friday_info_block,
    ensure_standard_hashtags,
    format_reel_markdown_block,
    llm_generate_batch_reel_content,
    llm_generate_posts,
    llm_transform_title,
    parse_llm_response,
    resolve_standard_hashtags,
)
from domains.social.church_schedule import (  # noqa: F401
    CHURCH_LOCATION,
    _next_sunday_date_str,
    get_next_sunday_info,
)
from domains.transcription.processor import SubtitleProcessor


def _set_model_for_provider(config, provider, model):
    """Write an explicit model into the active provider's field."""
    provider = str(provider).lower()
    if provider == "gemini-api":
        provider = "gemini"
    if provider == "openrouter":
        nested = config.get("openrouter")
        if isinstance(nested, dict):
            nested["model"] = model
        else:
            config["openrouter_model"] = model
    elif provider == "gemini":
        config["gemini_model"] = model
    elif provider == "ollama":
        config["ollama_model"] = model
    elif provider == "openai":
        config["openai_model"] = model
    elif provider == "llama-server":
        config["llama_server_model"] = model
    config["llm_model"] = model


def apply_cli_model_overrides(config, args):
    """Apply only explicitly supplied CLI provider/model/key overrides."""
    warn_deprecated_api_key_flags(args, warn_fn=logger.warning)
    llm_provider = getattr(args, "llm_provider", None)
    if llm_provider:
        config["llm_provider"] = llm_provider
        config["llm_provider_explicit"] = bool(getattr(args, "provider_explicit", True))

    provider = str(llm_provider or config.get("llm_provider") or "ollama").lower()
    if provider == "gemini-api":
        provider = "gemini"

    allow_cloud_fb = getattr(args, "allow_cloud_fallback", None)
    if allow_cloud_fb is not None:
        config["allow_cloud_fallback"] = bool(allow_cloud_fb)

    if getattr(args, "gemini_api_key", None):
        config["gemini_api_key"] = args.gemini_api_key
        config["gemini_api_key_explicit"] = True
    if getattr(args, "openrouter_api_key", None):
        config["openrouter_api_key"] = args.openrouter_api_key
        config["openrouter_api_key_explicit"] = True
    if getattr(args, "llm_model", None):
        _set_model_for_provider(config, provider, args.llm_model)
        config["model_explicit"] = bool(getattr(args, "model_explicit", True))
    if getattr(args, "gemini_model", None):
        config["gemini_model"] = args.gemini_model
        config["gemini_model_explicit"] = True
        if provider == "gemini":
            config["model_explicit"] = bool(getattr(args, "model_explicit", True))
    if getattr(args, "openai_api_key", None):
        config["openai_api_key"] = args.openai_api_key
        config["openai_api_key_explicit"] = True

    step_flag_map = (
        ("titles", "title_model"),
        ("scoring", "scoring_model"),
        ("cutting", "cutting_model"),
        ("captions", "caption_model"),
    )
    for step_name, attr in step_flag_map:
        step_model = getattr(args, attr, None)
        if step_model:
            set_step_llm_override(config, step_name, model=step_model, explicit=True)

    return config


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--highlights", required=True)
    ap.add_argument("--srt", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json")
    ap.add_argument("--captions-out", default=None)
    ap.add_argument("--preview-out", default=None)
    ap.add_argument("--transcription-json")
    ap.add_argument("--target-count", type=int, default=6)
    ap.add_argument("--target-min", type=int, default=15)
    ap.add_argument("--target-max", type=int, default=32)
    ap.add_argument("--span-target-min", type=int, default=None)
    ap.add_argument("--span-target-max", type=int, default=None)
    ap.add_argument("--min-gap-sec", type=int, default=75)
    ap.add_argument("--spelling-mode", choices=("off", "clips", "sermon"), default=None)
    ap.add_argument("--llm-titles", action="store_true")
    ap.add_argument("--no-llm", action="store_true")

    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--llm-provider", default=None)
    ap.add_argument("--gemini-api-key", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--openrouter-api-key", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--openai-api-key", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--gemini-model", default=None)

    ap.add_argument("--title-min")
    ap.add_argument("--title-max")
    ap.add_argument("--church-yaml")
    ap.add_argument("--end-boundary")
    ap.add_argument("--end-forward-tol")
    ap.add_argument("--title-model", default=None)
    ap.add_argument("--scoring-model", default=None)
    ap.add_argument("--cutting-model", default=None)
    ap.add_argument("--caption-model", default=None)
    ap.add_argument("--force", action="store_true")

    args = ap.parse_args(argv)
    return run_span_builder(args)


def run_span_builder(args):
    load_dotenv_into_environ()

    config = {}
    config_file = pathlib.Path(args.config)
    if config_file.exists():
        config = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}

    config = apply_cli_model_overrides(config, args)
    if "llm_provider" not in config:
        config["llm_provider"] = os.getenv("LLM_PROVIDER", "ollama")

    if getattr(args, "allow_cloud_fallback", None) is None:
        env_cloud_fb = os.getenv("ALLOW_CLOUD_FALLBACK", "").strip().lower()
        if env_cloud_fb:
            config["allow_cloud_fallback"] = env_cloud_fb in ("1", "true", "yes", "on")

    env_timeout_raw = os.getenv("LLM_TIMEOUT", "").strip()
    if env_timeout_raw:
        config["llm_timeout"] = float(env_timeout_raw)
    elif "llm_timeout" in config and config.get("llm_timeout") is None:
        config["llm_timeout"] = 120.0

    use_llm = not args.no_llm
    llm = None
    if use_llm:
        llm = UnifiedLLM(config)
        logger.info(f"LLM: {llm.provider} / {llm.model}")
    else:
        logger.warning("⚠️  WARNUNG: LLM Modus ist DEAKTIVIERT. Erstelle Placeholder-Titel.")

    subs = load_srt(args.srt)
    total_duration = 0.0
    media_duration: Optional[float] = None
    if subs:
        raw_duration = subs[-1].end.total_seconds()
        if math.isfinite(raw_duration) and raw_duration > 0:
            total_duration = raw_duration
            media_duration = raw_duration
            logger.info(f"ℹ️ Mediendauer-Proxy aus SRT-Ende: {raw_duration:.3f}s")
        else:
            logger.warning(
                f"⚠️ SRT-Ende als Mediendauer-Proxy ungültig: {raw_duration!r}; "
                "Media-Boundary unbekannt"
            )
    else:
        logger.warning("⚠️ Keine SRT-Daten; Mediendauer unbekannt")

    processor = SubtitleProcessor()
    transcription_json = (
        pathlib.Path(args.transcription_json) if args.transcription_json else None
    )
    words = (
        processor.load_words_from_json(transcription_json)
        if transcription_json and transcription_json.exists()
        else []
    )

    hl_path = pathlib.Path(args.highlights)
    longlist_path = hl_path.parent / "highlights_longlist.md"

    if hl_path.suffix.lower() == ".json":
        logger.info(f"✅ Nutze JSON Highlights: {hl_path.name}")
        entries = parse_highlights_json(hl_path)
    elif longlist_path.exists():
        logger.info(f"✅ Nutze Longlist-Beschreibungen: {longlist_path.name}")
        entries = parse_longlist(longlist_path)
    else:
        logger.warning("⚠️ Keine Longlist gefunden. Nutze Fallback.")
        entries = parse_longlist(hl_path)

    if not entries:
        logger.error("❌ Keine Highlights gefunden. Abbruch.")
        return

    summary_path = hl_path.parent / "summary.md"
    summary_text = (
        summary_path.read_text(encoding="utf-8").strip()
        if summary_path.exists()
        else ""
    )

    logger.info(f"Wähle {args.target_count} beste Clips aus {len(entries)} Kandidaten...")
    selected_entries = balance_highlights_from_data(
        entries,
        total_duration,
        args.target_count,
        llm=llm,
        min_gap_sec=args.min_gap_sec,
        summary=summary_text,
    )

    next_sunday = get_next_sunday_info(
        pathlib.Path(args.church_yaml) if args.church_yaml else None,
        default_location=config.get("church_location"),
    )
    if args.church_yaml and next_sunday.get("has_real_data"):
        logger.info(
            f"ℹ️  Infos für Sonntag geladen: {next_sunday['date']} (Thema: '{next_sunday['thema']}')"
        )

    lines, spans, captions_output = [], [], []
    accepted_spans: list[ClipSpan] = []

    out_md_path = pathlib.Path(args.out_md)
    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_md_path.parent / "reel_spans.checkpoint.json"
    checkpoint_clips: dict = {}
    if not getattr(args, "force", False) and checkpoint_path.exists():
        try:
            loaded_cp = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if isinstance(loaded_cp, dict):
                checkpoint_clips = loaded_cp
                logger.info(f"♻️  Span-Checkpoint geladen ({len(checkpoint_clips)} Clips).")
        except Exception:
            checkpoint_clips = {}

    title_llm = _step_llm(llm, "titles")
    cutting_llm = _step_llm(llm, "cutting")
    title_min = (
        int(args.title_min)
        if args.title_min is not None
        else int(config.get("title_min", 3))
    )
    title_max = (
        int(args.title_max)
        if args.title_max is not None
        else int(config.get("title_max", 6))
    )
    standard_tags = resolve_standard_hashtags(config)

    # Step 1: Determine and validate all cut boundaries before titling/captions
    ideal_min_s = int(
        args.span_target_min
        if args.span_target_min is not None
        else config.get("span_target_min", max(args.target_min, min(20, args.target_max - 4)))
    )
    ideal_max_s = int(
        args.span_target_max
        if args.span_target_max is not None
        else config.get("span_target_max", min(args.target_max, max(ideal_min_s + 2, 28)))
    )

    uncached_for_batch_cut = [
        {"id": i, "sec": item["sec"], "text": item["text"]}
        for i, item in enumerate(selected_entries, 1)
        if f"{item['sec']:.3f}" not in checkpoint_clips
    ]
    batch_cuts: dict[int, tuple[float, float]] = {}
    if (
        cutting_llm
        and len(uncached_for_batch_cut) >= 2
        and getattr(cutting_llm, "is_cloud_llm", False)
    ):
        logger.info(
            f"✂️  Sende gebündelten Multi-Clip-Cut-Request ({len(uncached_for_batch_cut)} Clips) "
            f"an {cutting_llm.provider}..."
        )
        batch_cuts = cut_clips_batch(
            subs,
            uncached_for_batch_cut,
            cutting_llm,
            min_s=args.target_min,
            max_s=args.target_max,
            ideal_min_s=ideal_min_s,
            ideal_max_s=ideal_max_s,
        )

    prepared_clips: list[dict] = []
    for i, item in enumerate(selected_entries, 1):
        start_s = item["sec"]
        description = item["text"]
        cp_key = f"{start_s:.3f}"

        cached_clip = checkpoint_clips.get(cp_key)
        if isinstance(cached_clip, dict) and cached_clip.get("end") is not None:
            try:
                c_start = parse_time_to_seconds(cached_clip["start"])
                c_end = parse_time_to_seconds(cached_clip["end"])
                c_title = str(cached_clip.get("title", "Clip Highlight"))
                final_span = finalize_clip_span(
                    c_start,
                    c_end,
                    c_title,
                    media_duration,
                    args.target_min,
                    args.target_max,
                )
                ensure_no_finalized_overlap(accepted_spans + [final_span])
                accepted_spans.append(final_span)
                prepared_clips.append(
                    {
                        "id": i,
                        "cp_key": cp_key,
                        "start": final_span.start,
                        "end": final_span.end,
                        "description": description,
                        "cached": cached_clip,
                    }
                )
                continue
            except SpanValidationError:
                pass

        min_allowed_start = max(
            (sp.end + 0.5 for sp in accepted_spans if sp.end <= start_s + 2.0),
            default=0.0,
        )
        start_s, end_s = cut_clip_bidirectionally(
            subs,
            words,
            processor,
            anchor_s=start_s,
            description=description,
            cutting_llm=cutting_llm,
            min_s=args.target_min,
            max_s=args.target_max,
            ideal_min_s=ideal_min_s,
            ideal_max_s=ideal_max_s,
            media_duration=media_duration,
            min_allowed_start=min_allowed_start,
            precomputed_cut=batch_cuts.get(i),
        )

        try:
            final_span = finalize_clip_span(
                start_s,
                end_s,
                "",
                media_duration,
                args.target_min,
                args.target_max,
            )
            ensure_no_finalized_overlap(accepted_spans + [final_span])
        except SpanValidationError as exc:
            logger.warning(f"⚠️ Clip {i} verworfen: {exc}")
            continue
        accepted_spans.append(final_span)
        prepared_clips.append(
            {
                "id": i,
                "cp_key": cp_key,
                "start": final_span.start,
                "end": final_span.end,
                "description": description,
                "cached": None,
            }
        )

    for reel_num, clip in enumerate(prepared_clips, 1):
        clip["id"] = reel_num
        clip["reel_id"] = f"reel_{reel_num:02d}"

    # Step 1.5: Token-safe ASR spelling correction on finalized clips
    effective_spelling_mode = (
        args.spelling_mode
        or config.get("spelling_mode")
        or ("sermon" if config.get("fix_spelling") else "clips")
    )
    spelling_llm = _step_llm(llm, "spelling") if llm else None
    if (
        effective_spelling_mode in ("clips", "sermon")
        and transcription_json
        and transcription_json.exists()
        and prepared_clips
        and spelling_llm
        and getattr(spelling_llm, "is_cloud_llm", False)
    ):
        clip_windows = [(c["start"], c["end"]) for c in prepared_clips]
        corrected_json_path = out_md_path.parent / "transcription_corrected.json"
        logger.info(
            f"✍️  Prüfe Wort-Tokens auf ASR-Fehler ({effective_spelling_mode}, "
            f"{len(clip_windows)} Clip-Fenster)..."
        )
        words, saved_corrected = processor.correct_clip_windows_in_json(
            transcription_json,
            clip_windows,
            spelling_llm,
            corrected_json_path,
            summary=summary_text,
        )
        if saved_corrected:
            logger.info(f"✅ Korrigierte Wort-JSON für Karaoke gespeichert: {saved_corrected.name}")

    uncached_clips = []
    for clip in prepared_clips:
        clip["transcript"] = extract_clip_transcript(subs, words, clip["start"], clip["end"])
        if clip["cached"] is None:
            uncached_clips.append(clip)

    # Step 2: Single batch content call for titles + captions on cloud LLMs
    batch_content: dict[int, dict] = {}
    if llm and uncached_clips and getattr(llm, "is_cloud_llm", False) and args.llm_titles:
        logger.info(
            f"🚀 Sende Single-Batch-Request für Titel & Captions ({len(uncached_clips)} Clips) "
            f"an {llm.provider}..."
        )
        batch_content = llm_generate_batch_reel_content(
            llm,
            uncached_clips,
            summary_text,
            next_sunday,
            title_min=title_min,
            title_max=title_max,
            standard_tags=standard_tags,
        )

    # Step 3: Output & local-LLM fallback
    for clip in prepared_clips:
        i = clip["id"]
        reel_id = clip["reel_id"]
        start_s = clip["start"]
        end_s = clip["end"]
        cp_key = clip["cp_key"]
        description = clip["description"]
        clip_transcript = clip["transcript"] or description

        if clip["cached"] is not None:
            cached_clip = dict(clip["cached"])
            c_title = str(cached_clip.get("title", "Clip Highlight"))
            c_filename = build_reel_filename(i, c_title)
            cached_monday = cached_clip.get("monday") or {"headline": c_title, "body": ""}
            cached_friday = cached_clip.get("friday") or {"headline": c_title, "body": ""}
            posts = {
                "monday": {
                    "headline": str(cached_monday.get("headline", c_title)),
                    "body": ensure_standard_hashtags(
                        str(cached_monday.get("body", "")), standard_tags=standard_tags
                    ),
                },
                "friday": {
                    "headline": str(cached_friday.get("headline", c_title)),
                    "body": ensure_friday_info_block(
                        str(cached_friday.get("body", "")),
                        next_sunday_info=next_sunday,
                        standard_tags=standard_tags,
                    ),
                },
            }
            cached_clip["reel_id"] = reel_id
            cached_clip["filename"] = c_filename
            cached_clip["monday"] = posts["monday"]
            cached_clip["friday"] = posts["friday"]
            lines.append(
                f"- [{seconds_to_hms_ms(start_s)} -> {seconds_to_hms_ms(end_s)}] {c_title}"
            )
            spans.append(cached_clip)
            captions_output.append(
                format_reel_markdown_block(
                    reel_index=i,
                    title=c_title,
                    filename=c_filename,
                    start_sec=start_s,
                    end_sec=end_s,
                    monday=posts["monday"],
                    friday=posts["friday"],
                )
            )
            logger.info(f"   ♻️  Clip {i} aus Checkpoint übernommen: {c_title}")
            continue

        if i in batch_content:
            bc = batch_content[i]
            title = bc["title"]
            posts = {"monday": bc["monday"], "friday": bc["friday"]}
        else:
            if title_llm and args.llm_titles:
                title = llm_transform_title(title_llm, clip_transcript)
            else:
                title = " ".join(clip_transcript.split()[:title_max]) + "."
            posts = {
                "monday": {
                    "headline": title,
                    "body": ensure_standard_hashtags("", standard_tags=standard_tags),
                },
                "friday": {
                    "headline": title,
                    "body": ensure_friday_info_block(
                        "",
                        next_sunday_info=next_sunday,
                        standard_tags=standard_tags,
                    ),
                },
            }
            if llm:
                logger.info(f"   -> Generiere Social Media Posts für Clip {i}...")
                posts = llm_generate_posts(
                    llm,
                    title,
                    clip_transcript,
                    next_sunday,
                    standard_tags=standard_tags,
                )

        filename = build_reel_filename(i, title)
        lines.append(
            f"- [{seconds_to_hms_ms(start_s)} -> {seconds_to_hms_ms(end_s)}] {title}"
        )
        span_record = {
            "reel_id": reel_id,
            "filename": filename,
            "start": seconds_to_hms_ms(start_s),
            "end": seconds_to_hms_ms(end_s),
            "title": title,
            "monday": posts["monday"],
            "friday": posts["friday"],
            "finalized": True,
        }
        spans.append(span_record)
        checkpoint_clips[cp_key] = span_record
        save_json(checkpoint_path, checkpoint_clips)

        captions_output.append(
            format_reel_markdown_block(
                reel_index=i,
                title=title,
                filename=filename,
                start_sec=start_s,
                end_sec=end_s,
                monday=posts["monday"],
                friday=posts["friday"],
            )
        )
        logger.info(
            f"   Clip {i} ({seconds_to_hms(start_s)} -> {seconds_to_hms(end_s)}, {end_s - start_s:.1f}s): {title}"
        )

    out_md_path.write_text("\n".join(lines), encoding="utf-8")

    raw_captions_out = getattr(args, "captions_out", None)
    captions_file = (
        pathlib.Path(raw_captions_out)
        if raw_captions_out
        else (out_md_path.parent / "reels_content.md")
    )
    captions_file.parent.mkdir(parents=True, exist_ok=True)
    captions_file.write_text("\n".join(captions_output), encoding="utf-8")
    logger.info(f"📄 Captions gespeichert in: {captions_file}")

    if args.out_json:
        out_json_path = pathlib.Path(args.out_json)
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(
            json.dumps(spans, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    raw_preview_out = getattr(args, "preview_out", None)
    preview_file = (
        pathlib.Path(raw_preview_out)
        if raw_preview_out
        else (out_md_path.parent / "preview.html")
    )
    generate_review_preview_html(spans, preview_file)
    logger.info(f"🖼️  Review-Preview gespeichert in: {preview_file}")

    if llm is not None and hasattr(llm, "get_usage_summary"):
        telemetry = llm.get_usage_summary()
        save_json(out_md_path.parent / "llm_telemetry.json", telemetry)
        logger.info(
            f"📊 LLM-Telemetrie: {telemetry['calls']} Calls | "
            f"{telemetry['total_tokens']} Tokens | {telemetry['total_latency_sec']:.2f}s"
        )
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    logger.success("Span-Erstellung abgeschlossen.")


if __name__ == "__main__":
    main()
