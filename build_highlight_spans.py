#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
build_highlight_spans.py (ULTIMATE HYBRID EDITION)
--------------------------------------------------
- WEICHE: Ollama (Tabloid Style) / Gemini (Batch Mode)
- PROMPTS: Vollständig isolierte Prompts für Ollama und Gemini!
"""

import argparse, os, pathlib, re, json, yaml, difflib, math
from datetime import datetime
from typing import Optional, Sequence
import srt
from core.time_utils import parse_time_to_seconds, seconds_to_hms, seconds_to_hms_ms, hms_to_seconds
from core.config import load_dotenv_into_environ
from core.llm_client import UnifiedLLM, clean_thinking, set_step_llm_override
from core.artifacts import generate_review_preview_html, save_json
from core.prompts import (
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
from core.schemas import (
    BatchClipCutResult,
    BatchReelContent,
    CandidateScoreList,
    ClipCutResult,
    invoke_structured_json,
)
from core.span_contract import (
    ClipSpan,
    SpanValidationError,
    clamp_end_to_max,
    ensure_no_finalized_overlap,
    validate_span,
)
from domains.transcription.processor import SubtitleProcessor

# ====================== CONFIG ======================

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
    # Keep the legacy generic field populated for compatibility; provider-specific
    # fields still win in UnifiedLLM.
    config["llm_model"] = model


def apply_cli_model_overrides(config, args):
    """Apply only explicitly supplied CLI provider/model/key overrides."""
    llm_provider = getattr(args, "llm_provider", None)
    if llm_provider:
        config["llm_provider"] = llm_provider
        config["llm_provider_explicit"] = True

    provider = str(llm_provider or config.get("llm_provider") or "ollama").lower()
    if provider == "gemini-api":
        provider = "gemini"

    if getattr(args, "gemini_api_key", None):
        config["gemini_api_key"] = args.gemini_api_key
        config["gemini_api_key_explicit"] = True
    if getattr(args, "openrouter_api_key", None):
        config["openrouter_api_key"] = args.openrouter_api_key
        config["openrouter_api_key_explicit"] = True
    if getattr(args, "llm_model", None):
        _set_model_for_provider(config, provider, args.llm_model)
        config["model_explicit"] = True
    if getattr(args, "gemini_model", None):
        config["gemini_model"] = args.gemini_model
        config["gemini_model_explicit"] = True
        if provider == "gemini":
            config["model_explicit"] = True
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

# ====================== PROMPTS (zentral aus core/prompts.py) ======================

# Provider-neutral aliases: these prompts are not Ollama-specific.
PROMPT_TABLOID_TRANSFORM = OLLAMA_PROMPT_TABLOID_TRANSFORM
PROMPT_RETRY_LAZY = OLLAMA_PROMPT_RETRY_LAZY
PROMPT_PICK_END = OLLAMA_PROMPT_PICK_END


# ====================== LLM Wrapper ======================

# UnifiedLLM and clean_thinking are imported from core.llm_client.


# ====================== Helper Functions ======================


_LLM_TIMESTAMP_RE = re.compile(
    r"(\d{1,2}:\d{2}:\d{2}(?:\.\d+)?|\d{1,2}:\d{2}(?:\.\d+)?)"
)
_ABBREV_OR_ORDINAL_RE = re.compile(
    r"(?:\b(?:z\.B|ca|Dr|St|Nr|vgl|bzw|u\.a|usw|d\.h|evtl|ggf|inkl|zzgl|Prof|Mio|Mrd)|\b\d+)\.\s*$",
    re.IGNORECASE,
)


def extract_timestamp_from_llm_response(raw_text: str) -> Optional[float]:
    """Extract HH:MM:SS(.mmm) or MM:SS(.mmm) even when wrapped in brackets or prose."""
    if not raw_text:
        return None
    match = _LLM_TIMESTAMP_RE.search(str(raw_text))
    if not match:
        return None
    parsed = parse_time_to_seconds(match.group(1))
    if not math.isfinite(parsed) or parsed <= 0.0:
        return None
    return parsed


def _ends_with_real_sentence(text: str) -> bool:
    """Return True only when text terminates with genuine sentence-ending punctuation."""
    stripped = str(text or "").strip().rstrip("\"'»«)]")
    if not stripped or stripped[-1] not in ".!?":
        return False
    if stripped[-1] == "." and _ABBREV_OR_ORDINAL_RE.search(stripped):
        return False
    return True


def load_srt(path):
    return list(srt.parse(pathlib.Path(path).read_text(encoding="utf-8")))


def _format_rel_sec(delta: float) -> str:
    sec = int(round(delta))
    return f"+{sec}s" if sec >= 0 else f"{sec}s"


def collect_context_timed(
    subs,
    start_s,
    duration=60,
    *,
    pre_sec: float = 0.0,
    show_relative: bool = False,
):
    """Collect timed subtitle cues around ``start_s``.

    When ``pre_sec > 0`` or ``show_relative=True``, includes cues before and after
    ``start_s`` with signed relative second offsets and marks the anchor cue so
    LLMs can cut bidirectionally without subtracting clock timestamps.
    """
    buf = []
    window_start = max(0.0, float(start_s) - max(0.0, float(pre_sec)))
    window_end = float(start_s) + float(duration)
    anchor_marked = False

    for s in subs:
        cue_start = s.start.total_seconds()
        cue_end = s.end.total_seconds()
        if cue_end < window_start:
            continue
        if cue_start > window_end:
            break
        text = re.sub(r"\s+", " ", s.content.replace("\n", " ").strip())
        if not text:
            continue
        if show_relative or pre_sec > 0.0:
            rel_s = _format_rel_sec(cue_start - start_s)
            rel_e = _format_rel_sec(cue_end - start_s)
            is_anchor = (not anchor_marked) and (cue_start - 0.5 <= start_s <= cue_end + 0.5)
            marker = "<<< ANKER >>> " if is_anchor else ""
            if is_anchor:
                anchor_marked = True
            buf.append(
                f"[{seconds_to_hms_ms(cue_start)} -> {seconds_to_hms_ms(cue_end)} | {rel_s}..{rel_e}] "
                f"{marker}{text}"
            )
        else:
            buf.append(f"[{seconds_to_hms(cue_end)}] {text}")
    return "\n".join(buf)


def _validate_cue_boundary(
    subs,
    target_sec: float,
    *,
    is_end: bool,
    tol: float = 1.5,
) -> Optional[float]:
    """Validate an LLM-chosen timestamp against real SRT cue boundaries.

    Returns the exact or nearest real cue start/end within ``tol`` seconds, or
    ``None`` when the LLM fabricated a timestamp outside any real cue boundary.
    """
    if not subs:
        return target_sec
    best_val: Optional[float] = None
    best_diff = float("inf")
    for s in subs:
        boundary = s.end.total_seconds() if is_end else s.start.total_seconds()
        diff = abs(boundary - target_sec)
        if diff < best_diff:
            best_diff = diff
            best_val = boundary
    if best_val is not None and best_diff <= tol:
        return best_val
    return None


def resolve_prosodic_end_under_max(
    subs,
    words,
    processor: SubtitleProcessor,
    start_s: float,
    *,
    min_dur: float,
    max_dur: float,
    ideal_dur: Optional[float] = None,
) -> float:
    """Find the best natural sentence ending strictly within [min_dur, max_dur]."""
    target_center = float(ideal_dur) if ideal_dur is not None else (min_dur + max_dur) / 2.0
    if words:
        return processor.find_prosodic_smart_end(
            words,
            start_s,
            min_dur=min_dur,
            max_dur=max_dur,
            ideal_dur=target_center,
        )

    best_end = None
    best_dist = float("inf")
    for s in subs:
        s_end = s.end.total_seconds()
        dur = s_end - start_s
        if dur < min_dur:
            continue
        if dur > max_dur:
            break
        if _ends_with_real_sentence(s.content):
            dist = abs(dur - target_center)
            if dist < best_dist:
                best_dist = dist
                best_end = s_end
    if best_end is not None:
        return best_end
    return start_s + min(max_dur, max(min_dur, target_center))


def cut_clips_batch(
    subs,
    candidates: list[dict],
    cutting_llm,
    *,
    min_s: float,
    max_s: float,
    ideal_min_s: float,
    ideal_max_s: float,
    pre_sec: float = 18.0,
) -> dict[int, tuple[float, float]]:
    """Cut multiple uncached clip candidates in ONE structured cloud LLM call.

    Returns a mapping ``{clip_id: (start_s, end_s)}`` containing only validated
    SRT cue boundaries; missing or invalid items fall back to per-clip cutting.
    """
    if (
        not cutting_llm
        or len(candidates) < 2
        or not getattr(cutting_llm, "is_cloud_llm", False)
        or not hasattr(cutting_llm, "chat_json")
    ):
        return {}

    clips_payload = []
    anchor_by_id: dict[int, float] = {}
    for cand in candidates:
        cid = int(cand["id"])
        anchor_s = float(cand["sec"])
        anchor_by_id[cid] = anchor_s
        ctx_bidir = collect_context_timed(
            subs,
            anchor_s,
            max_s + 8.0,
            pre_sec=min(float(pre_sec), anchor_s),
            show_relative=True,
        )
        clips_payload.append(
            {
                "id": cid,
                "anchor": seconds_to_hms_ms(anchor_s),
                "description": cand["text"],
                "context": ctx_bidir,
            }
        )

    sys_p = BATCH_CUTTER_SYSTEM_PROMPT.format(
        clip_count=len(clips_payload),
        min_s=int(min_s),
        max_s=int(max_s),
        ideal_min_s=int(ideal_min_s),
        ideal_max_s=int(ideal_max_s),
    )
    user_p = BATCH_CUTTER_USER_PROMPT.format(
        clip_count=len(clips_payload),
        min_s=int(min_s),
        max_s=int(max_s),
        ideal_min_s=int(ideal_min_s),
        ideal_max_s=int(ideal_max_s),
        clips_json=json.dumps(clips_payload, ensure_ascii=False, indent=2),
    )
    try:
        batch_res = invoke_structured_json(
            cutting_llm,
            sys_p,
            user_p,
            BatchClipCutResult,
            temp=0.1,
            max_tokens=2048,
            step_name="cutting",
        )
    except Exception as exc:
        print(f"⚠️ Batch-Cutting fehlgeschlagen, nutze Einzel-Fallback: {exc}")
        return {}

    if not batch_res or not batch_res.cuts:
        return {}

    validated: dict[int, tuple[float, float]] = {}
    for item in batch_res.cuts:
        if item.id not in anchor_by_id:
            continue
        anchor_s = anchor_by_id[item.id]
        cand_start = extract_timestamp_from_llm_response(item.start)
        cand_end = extract_timestamp_from_llm_response(item.end)
        if cand_start is not None:
            cand_start = _validate_cue_boundary(subs, cand_start, is_end=False)
        if cand_end is not None:
            cand_end = _validate_cue_boundary(subs, cand_end, is_end=True)
        if (
            cand_start is not None
            and cand_end is not None
            and cand_end > cand_start
            and cand_start >= max(0.0, anchor_s - float(pre_sec) - 2.0)
            and cand_start <= anchor_s + 5.0
        ):
            validated[item.id] = (cand_start, cand_end)
    return validated


def cut_clip_bidirectionally(
    subs,
    words,
    processor: SubtitleProcessor,
    anchor_s: float,
    description: str,
    cutting_llm,
    *,
    min_s: float,
    max_s: float,
    ideal_min_s: float,
    ideal_max_s: float,
    media_duration: Optional[float] = None,
    min_allowed_start: float = 0.0,
    pre_sec: float = 18.0,
    precomputed_cut: Optional[tuple[float, float]] = None,
) -> tuple[float, float]:
    """Determine (start_s, end_s) around ``anchor_s`` with bidirectional LLM cutting
    and prosodic fallback under ``max_s`` instead of hard mid-sentence clamping.
    """
    start_s = max(float(min_allowed_start), float(anchor_s))
    end_s: Optional[float] = None
    ideal_dur = (float(ideal_min_s) + float(ideal_max_s)) / 2.0
    effective_pre = max(0.0, min(float(pre_sec), start_s - float(min_allowed_start)))

    if precomputed_cut is not None:
        pc_start, pc_end = precomputed_cut
        if pc_start >= float(min_allowed_start) and pc_end > pc_start:
            start_s = pc_start
            end_s = pc_end

    if end_s is None and cutting_llm:
        use_structured = bool(
            getattr(cutting_llm, "is_cloud_llm", False) and hasattr(cutting_llm, "chat_json")
        )
        if use_structured:
            ctx_bidir = collect_context_timed(
                subs,
                anchor_s,
                max_s + 8.0,
                pre_sec=effective_pre,
                show_relative=True,
            )
            sys_p = CUTTER_SYSTEM_PROMPT.format(
                min_s=int(min_s),
                max_s=int(max_s),
                ideal_min_s=int(ideal_min_s),
                ideal_max_s=int(ideal_max_s),
            )
            user_p = CUTTER_USER_PROMPT.format(
                min_s=int(min_s),
                max_s=int(max_s),
                ideal_min_s=int(ideal_min_s),
                ideal_max_s=int(ideal_max_s),
                description=description,
                context=ctx_bidir,
            )
            try:
                cut_res = invoke_structured_json(
                    cutting_llm,
                    sys_p,
                    user_p,
                    ClipCutResult,
                    temp=0.1,
                    max_tokens=512,
                    step_name="cutting",
                )
            except Exception as exc:
                print(f"⚠️ Strukturiertes Cutting fehlgeschlagen, nutze Fallback: {exc}")
                cut_res = None

            if cut_res is not None:
                cand_start = extract_timestamp_from_llm_response(cut_res.start)
                cand_end = extract_timestamp_from_llm_response(cut_res.end)
                if cand_start is not None:
                    cand_start = _validate_cue_boundary(subs, cand_start, is_end=False)
                if cand_end is not None:
                    cand_end = _validate_cue_boundary(subs, cand_end, is_end=True)
                if (
                    cand_start is not None
                    and cand_end is not None
                    and cand_end > cand_start
                    and cand_start >= max(float(min_allowed_start), anchor_s - effective_pre - 2.0)
                    and cand_start <= anchor_s + 5.0
                ):
                    start_s = cand_start
                    end_s = cand_end

        if end_s is None and hasattr(cutting_llm, "chat"):
            ctx_timed = collect_context_timed(
                subs,
                start_s,
                max_s + 8.0,
                pre_sec=0.0,
                show_relative=True,
            )
            end_resp = cutting_llm.chat(
                "Cutter",
                PROMPT_PICK_END.format(
                    min_s=int(min_s), max_s=int(max_s), context=ctx_timed
                ),
                temp=0.1,
                max_tokens=128,
            )
            parsed_end = extract_timestamp_from_llm_response(end_resp)
            if parsed_end is not None:
                parsed_end = _validate_cue_boundary(subs, parsed_end, is_end=True)
            if parsed_end is not None and parsed_end > start_s:
                end_s = parsed_end

    # Acoustic start snap & filler trimming (bounded by min_allowed_start)
    if words:
        snapped_start = processor.snap_start_to_sentence_begin(words, start_s)
        snapped_start = processor.trim_leading_fillers(words, snapped_start)
        if snapped_start >= float(min_allowed_start):
            start_s = snapped_start

    effective_max_dur = (
        min(float(max_s), float(media_duration) - start_s)
        if media_duration is not None
        else float(max_s)
    )

    # Prosodic fallback whenever end is missing, over max_s, or under min_s
    if (
        end_s is None
        or (end_s - start_s) > effective_max_dur + 1e-6
        or (end_s - start_s) < float(min_s) - 1e-6
    ):
        if effective_max_dur >= float(min_s):
            end_s = resolve_prosodic_end_under_max(
                subs,
                words,
                processor,
                start_s,
                min_dur=float(min_s),
                max_dur=effective_max_dur,
                ideal_dur=ideal_dur,
            )
        else:
            end_s = start_s + max(0.5, effective_max_dur)

    # Pause snap within [min_s, effective_max_dur] + final safety rail
    if words and effective_max_dur >= float(min_s):
        end_s = processor.snap_end_to_speech_pause(
            words,
            chosen_end=end_s,
            start_sec=start_s,
            min_duration=float(min_s),
            max_duration=effective_max_dur,
        )
    end_s = clamp_end_to_max(start_s, end_s, float(max_s), media_duration)
    return start_s, end_s


def get_next_sunday_info(yaml_path):
    defaults = {
        "date": "diesen Sonntag, 10:00 Uhr",
        "prediger": "",
        "thema": "",
        "specials": "",
        "has_real_data": False,
    }
    if not yaml_path:
        print("⚠️ Hinweis: Kein --church-yaml angegeben – Friday-Captions nutzen neutrale Einladung ohne Platzhalter-Fakten.")
        return defaults
    if not yaml_path.exists():
        print(f"⚠️ Hinweis: Church-YAML nicht gefunden ({yaml_path}) – Friday-Captions nutzen neutrale Einladung ohne Platzhalter-Fakten.")
        return defaults

    try:
        content = yaml_path.read_text(encoding="utf-8")
        parts = content.split("---")
        yaml_content = parts[1] if len(parts) >= 3 else content

        data = yaml.safe_load(yaml_content)
        now = datetime.now()

        for t in data.get("termine", []):
            raw_date = str(t.get("date", "")).strip().strip(".")
            if not raw_date:
                continue
            try:
                d_day, d_month = map(int, raw_date.split("."))
                y = now.year if not (now.month == 12 and d_month == 1) else now.year + 1
                srv_date = datetime(y, d_month, d_day, 10, 0)

                if srv_date.date() >= now.date():
                    info = defaults.copy()
                    info["has_real_data"] = True
                    info["date"] = f"Sonntag, {raw_date}., {t.get('time', '10:00')} Uhr"
                    if t.get("prediger"):
                        info["prediger"] = t["prediger"]
                    if t.get("thema"):
                        info["thema"] = str(t["thema"]).strip()

                    specs = []
                    if t.get("icon1"):
                        specs.append("Kindergottesdienst 🦊")
                    if t.get("icon2"):
                        specs.append("Abendmahl 🍞")
                    if specs:
                        info["specials"] = " + ".join(specs)
                    return info
            except Exception:
                continue
    except Exception as e:
        print(f"⚠️ Fehler beim Lesen von {yaml_path}: {e}")
    return defaults


def extract_clip_transcript(subs, words, start_s: float, end_s: float) -> str:
    """Extract the full spoken text for a finalized clip interval [start_s, end_s]."""
    if words:
        clip_words = [
            str(w.get("word", "")).strip()
            for w in words
            if w.get("end", 0.0) > start_s and w.get("start", 0.0) < end_s
        ]
        joined = " ".join(tok for tok in clip_words if tok).strip()
        if joined:
            return joined
    cue_texts = []
    for s in subs:
        if s.end.total_seconds() <= start_s or s.start.total_seconds() >= end_s:
            continue
        cleaned = re.sub(r"\s+", " ", s.content.replace("\n", " ").strip())
        if cleaned:
            cue_texts.append(cleaned)
    return " ".join(cue_texts).strip()


def llm_generate_batch_reel_content(
    llm,
    cut_clips: list[dict],
    summary: str,
    next_sunday_info: dict,
    *,
    title_min: int = 3,
    title_max: int = 6,
    standard_tags: Sequence[str] = DEFAULT_REEL_HASHTAGS,
) -> dict[int, dict]:
    """Generate titles, Monday captions, and Friday captions for ALL finalized clips
    in a single structured cloud batch call using each clip's full spoken transcript.
    """
    content_llm = _step_llm(llm, "captions")
    if (
        not content_llm
        or not cut_clips
        or not getattr(content_llm, "is_cloud_llm", False)
        or not hasattr(content_llm, "chat_json")
    ):
        return {}

    t_min = max(2, int(title_min))
    t_max = max(t_min, int(title_max))
    clips_payload = [
        {
            "id": clip["id"],
            "start": seconds_to_hms_ms(clip["start"]),
            "end": seconds_to_hms_ms(clip["end"]),
            "duration_sec": round(clip["end"] - clip["start"], 1),
            "transcript": clip["transcript"] or clip["description"],
        }
        for clip in cut_clips
    ]
    sys_p = BATCH_CONTENT_SYSTEM_PROMPT.format(
        title_min=t_min,
        title_max=t_max,
        clip_count=len(clips_payload),
    )
    user_p = BATCH_CONTENT_USER_PROMPT.format(
        clip_count=len(clips_payload),
        summary=(summary.strip() or "(keine Zusammenfassung verfügbar)"),
        sunday_info_json=json.dumps(next_sunday_info, ensure_ascii=False, indent=2),
        clips_json=json.dumps(clips_payload, ensure_ascii=False, indent=2),
    )
    try:
        batch = invoke_structured_json(
            content_llm,
            sys_p,
            user_p,
            BatchReelContent,
            temp=0.4,
            max_tokens=8192,
            step_name="captions",
        )
    except Exception as exc:
        print(f"⚠️ Batch-Content-Request fehlgeschlagen, nutze Einzel-Fallback: {exc}")
        return {}

    if not batch or not batch.reels:
        return {}

    results: dict[int, dict] = {}
    for reel in batch.reels:
        cleaned_title = clean_title_final(reel.title)
        if cleaned_title and cleaned_title[-1] not in ".!":
            cleaned_title = cleaned_title.rstrip("?") + "!"
        results[reel.id] = {
            "title": cleaned_title or "Clip Highlight.",
            "hook": reel.hook,
            "topic": reel.topic,
            "reason": reel.reason,
            "monday": {
                "headline": reel.monday_caption.headline.strip(),
                "body": ensure_standard_hashtags(
                    reel.monday_caption.body, standard_tags=standard_tags
                ),
            },
            "friday": {
                "headline": reel.friday_caption.headline.strip(),
                "body": ensure_standard_hashtags(
                    reel.friday_caption.body, standard_tags=standard_tags
                ),
            },
        }
    return results


# --- LONGLIST PARSER ---
def parse_longlist(path):
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    entries = []
    pattern = re.compile(
        r"\[(\d+):(\d+):(\d+(?:\.\d+)?)\]\s*(?:\*\*(.*?)\*\*:?)?\s*\"?(.*?)\"?\s*$",
        re.MULTILINE,
    )
    for line in text.splitlines():
        m = pattern.search(line)
        if m:
            sec = hms_to_seconds(m.group(1), m.group(2), m.group(3))
            desc = m.group(5).strip()
            category = m.group(4)
            if category and len(desc.split()) < 3:
                desc = f"{category}: {desc}"

            entries.append({"sec": sec, "text": desc})
    return entries


def parse_highlights_json(path):
    """Parse the strict highlights.json payload into longlist-style entries."""
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("highlights", data) if isinstance(data, dict) else data
    entries = []
    for item in items:
        if not isinstance(item, dict):
            continue
        start = parse_time_to_seconds(item.get("start", 0.0))
        title = str(item.get("title", "")).strip()
        reason = str(item.get("reason", "")).strip()
        if reason and reason.lower() != title.lower():
            text = f"{title}: {reason}" if title else reason
        else:
            text = title or reason
        entry = {"sec": start, "text": text}
        for meta_key in ("category", "topic", "confidence"):
            if item.get(meta_key) is not None:
                entry[meta_key] = item[meta_key]
        entries.append(entry)
    return entries


def finalize_clip_span(
    start_s: float,
    end_s: float,
    title: str,
    media_duration: Optional[float],
    min_duration: float,
    max_duration: float,
) -> ClipSpan:
    """Clamp an over-long end and validate the final clip span."""
    end_s = clamp_end_to_max(start_s, end_s, max_duration, media_duration)
    return validate_span(
        ClipSpan(start=start_s, end=end_s, title=title, finalized=True),
        media_duration=media_duration,
        min_duration=min_duration,
        max_duration=max_duration,
    )


def _position_label(sec, total_duration):
    if total_duration <= 0:
        return "unknown"
    ratio = sec / total_duration
    if ratio < 1 / 3:
        return "Anfang"
    if ratio < 2 / 3:
        return "Hauptteil"
    return "Schluss"


def _step_llm(llm, step_name: str):
    if llm is None:
        return None
    if hasattr(llm, "for_step"):
        return llm.for_step(step_name)
    return llm


def score_candidates_with_llm(entries, total_duration, llm, summary: str = ""):
    """Score all candidates in one structured JSON batch request."""
    scoring_llm = _step_llm(llm, "scoring")
    if not scoring_llm or not entries:
        return None

    clips = []
    for i, entry in enumerate(entries, 1):
        clips.append({
            "id": i,
            "start": seconds_to_hms_ms(entry["sec"]),
            "position": _position_label(entry["sec"], total_duration),
            "text": entry["text"],
        })

    prompt = SCORE_USER_PROMPT.format(
        summary=(summary.strip() or "(keine Zusammenfassung verfügbar)"),
        clips_json=json.dumps(clips, ensure_ascii=False, indent=2),
    )

    try:
        parsed = invoke_structured_json(
            scoring_llm,
            SCORE_SYSTEM_PROMPT,
            prompt,
            CandidateScoreList,
            temp=0.2,
            max_tokens=1024,
            step_name="scoring",
        )
        if parsed is None:
            return None

        scores = {}
        for item in parsed.scores:
            total = item.hook_strength + item.standalone_clarity + item.emotional_or_practical_value
            if item.duplicate_of_id is not None and item.duplicate_of_id != item.id:
                total = max(1, total - 12)
            scores[item.id] = total

        return scores or None
    except Exception as e:
        print(f"⚠️ LLM-Scoring fehlgeschlagen: {e}")
        return None


def _fallback_balance(entries, total_duration, target_count, min_gap_sec=30):
    if not entries or target_count <= 0:
        return []
    entries.sort(key=lambda x: x["sec"])
    selected = []
    selected_secs = []
    sector_size = total_duration / target_count if total_duration > 0 else 0.0
    used_indices = set()

    for i in range(target_count):
        sector_start = i * sector_size
        sector_end = (i + 1) * sector_size
        candidates = []
        for idx, e in enumerate(entries):
            if idx in used_indices:
                continue
            if sector_start <= e["sec"] < sector_end:
                candidates.append((idx, e))

        chosen = None
        for idx, e in candidates:
            if all(abs(e["sec"] - s) >= min_gap_sec for s in selected_secs):
                chosen = (idx, e)
                break

        if chosen is None:
            remaining = [
                (idx, e)
                for idx, e in enumerate(entries)
                if idx not in used_indices
            ]
            remaining.sort(key=lambda x: abs(x[1]["sec"] - sector_start))
            for idx, e in remaining:
                if all(abs(e["sec"] - s) >= min_gap_sec for s in selected_secs):
                    chosen = (idx, e)
                    break

        if chosen is not None:
            idx, best = chosen
            selected.append(best)
            used_indices.add(idx)
            selected_secs.append(best["sec"])

    return sorted(selected, key=lambda x: x["sec"])


def balance_highlights_from_data(
    entries,
    total_duration,
    target_count,
    llm=None,
    min_gap_sec=30,
    summary: str = "",
):
    if not entries or target_count <= 0:
        return []

    entries.sort(key=lambda x: x["sec"])
    scores = score_candidates_with_llm(entries, total_duration, llm, summary=summary)
    if not scores:
        return _fallback_balance(
            entries, total_duration, target_count, min_gap_sec=min_gap_sec
        )

    selected = []
    selected_secs = []
    used_indices = set()
    covered_sectors = set()
    sector_size = (total_duration / target_count) if total_duration > 0 else 0.0
    diversity_bonus = 2.0

    def _sector_of(sec: float) -> int:
        if sector_size <= 0:
            return 0
        return min(target_count - 1, max(0, int(sec // sector_size)))

    for _ in range(target_count):
        eligible = []
        for idx, e in enumerate(entries):
            if idx in used_indices:
                continue
            if not all(abs(e["sec"] - s) >= min_gap_sec for s in selected_secs):
                continue
            base_score = float(scores.get(idx + 1, 0))
            sec_id = _sector_of(e["sec"])
            eff_score = base_score + (diversity_bonus if sec_id not in covered_sectors else 0.0)
            eligible.append((eff_score, base_score, -e["sec"], idx, e, sec_id))

        if not eligible:
            break

        # Highest effective score first, then raw LLM score, then earlier timestamp.
        eligible.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        _, _, _, best_idx, best_entry, best_sector = eligible[0]
        selected.append(best_entry)
        used_indices.add(best_idx)
        selected_secs.append(best_entry["sec"])
        covered_sectors.add(best_sector)

    return sorted(selected, key=lambda x: x["sec"])


# --- TITLE CLEANING & SOCIAL MEDIA LOGIC ---


def clean_title_final(text):
    if not text:
        return ""
    text = re.sub(
        r"^(Headline|Titel|Schlagzeile|Antwort)[:\s]*", "", text, flags=re.IGNORECASE
    )
    text = text.replace("...", "").replace("..", "").replace("…", "")
    text = text.replace('"', "").replace("'", "").replace("*", "").replace("_", "")

    lower = text.lower()
    bad_starts = [
        "und ",
        "aber ",
        "wo ",
        "denn ",
        "weil ",
        "als ",
        "dass ",
        "ein ",
        "eine ",
        "der ",
        "die ",
        "das ",
    ]
    for bad in bad_starts:
        if lower.startswith(bad):
            text = text[len(bad) :]
            lower = text.lower()

    text = text.strip(" ,;:-")
    if len(text) > 0:
        text = text[0].upper() + text[1:]

    if ":" in text:
        parts = text.split(":")
        if len(parts[0].split()) < 2:
            text = parts[1].strip()

    return text


def llm_transform_title(llm, description):
    try:
        # Wir geben Qwen den Text und lassen ihn den besten Titel daraus formen
        prompt = PROMPT_TABLOID_TRANSFORM.format(description=description)
        raw = llm.chat("Du bist Redakteur.", prompt, temp=0.7, max_tokens=60)
        title = clean_title_final(raw)

        # Nur noch ein Sicherheitsnetz, falls Qwen komplett versagt oder zu viel faselt
        if len(title.split()) < 2 or len(title.split()) > 10:
            retry_prompt = PROMPT_RETRY_LAZY.format(description=description)
            raw = llm.chat("Du bist Redakteur.", retry_prompt, temp=0.9, max_tokens=60)
            title = clean_title_final(raw)

        if len(title.split()) < 2:
            return "Highlight ansehen."

        # Sicherstellen, dass das geforderte Satzzeichen da ist
        if not title[-1] in ".!?":
            title += "!"

        return title
    except Exception as e:
        return "Highlight."


def parse_llm_response(raw_text, default_headline):
    headline = ""
    body = ""
    curr = None
    for line in raw_text.splitlines():
        if re.match(r"^\**HEADLINE:?\**", line, re.IGNORECASE):
            headline = (
                re.sub(r"^\**HEADLINE:?\**\s*", "", line, flags=re.IGNORECASE)
                .strip()
                .strip('"')
            )
            curr = "h"
        elif re.match(r"^\**BODY:?\**", line, re.IGNORECASE):
            b_start = re.sub(r"^\**BODY:?\**\s*", "", line, flags=re.IGNORECASE).strip()
            if b_start:
                body = b_start
            curr = "b"
        else:
            if curr == "b":
                body += "\n" + line
            elif curr == "h" and not body and line.strip():
                headline += " " + line

    if not headline:
        headline = default_headline
    if not body:
        body = raw_text
    return headline, body.strip()


_HASHTAG_TOKEN_RE = re.compile(r"^#[^\s#]+$")


def _normalize_hashtags(tags: Sequence[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        for part in str(raw or "").split():
            tag = part.strip()
            if not tag:
                continue
            if not tag.startswith("#"):
                tag = f"#{tag}"
            key = tag.casefold()
            if key not in seen:
                seen.add(key)
                normalized.append(tag)
    return normalized


def resolve_standard_hashtags(config: Optional[dict] = None) -> tuple[str, ...]:
    """Return configured standard reel hashtags or fall back to DEFAULT_REEL_HASHTAGS."""
    if isinstance(config, dict):
        raw = config.get("default_hashtags")
        if isinstance(raw, str):
            parsed = _normalize_hashtags([raw])
            if parsed:
                return tuple(parsed)
        elif isinstance(raw, (list, tuple)):
            parsed = _normalize_hashtags(raw)
            if parsed:
                return tuple(parsed)
    return DEFAULT_REEL_HASHTAGS


def ensure_standard_hashtags(
    body: str,
    standard_tags: Sequence[str] = DEFAULT_REEL_HASHTAGS,
) -> str:
    """Ensure all standard hashtags appear cleanly once at the end of a caption body."""
    canonical_standard = _normalize_hashtags(standard_tags)
    if not canonical_standard:
        return (body or "").strip()

    raw_lines = (body or "").strip().splitlines()
    trailing_tags: list[str] = []

    idx = len(raw_lines) - 1
    while idx >= 0:
        stripped = raw_lines[idx].strip()
        if not stripped:
            idx -= 1
            continue
        tokens = stripped.split()
        if tokens and all(_HASHTAG_TOKEN_RE.match(tok) for tok in tokens):
            trailing_tags = tokens + trailing_tags
            idx -= 1
            continue
        break

    main_text = "\n".join(raw_lines[: idx + 1]).rstrip()

    merged_tags: list[str] = []
    seen: set[str] = set()
    for tag in canonical_standard + trailing_tags:
        clean_tag = tag.strip()
        if not clean_tag:
            continue
        key = clean_tag.casefold()
        if key not in seen:
            seen.add(key)
            merged_tags.append(clean_tag)

    tag_line = " ".join(merged_tags)
    if not main_text:
        return tag_line
    return f"{main_text}\n\n{tag_line}"


def llm_generate_posts(
    llm,
    title,
    context,
    next_sunday_info,
    standard_tags: Sequence[str] = DEFAULT_REEL_HASHTAGS,
):
    caption_llm = _step_llm(llm, "captions")
    res = {
        "monday": {
            "headline": title,
            "body": ensure_standard_hashtags("Link in Bio.", standard_tags=standard_tags),
        },
        "friday": {
            "headline": title,
            "body": ensure_standard_hashtags(
                "Wir sehen uns Sonntag!", standard_tags=standard_tags
            ),
        },
    }

    # 1. WEICHE: Den richtigen Prompt anhand des Modells wählen
    prompt_monday = (
        GEMINI_PROMPT_CAPTION_MONDAY if caption_llm.is_cloud_llm else OLLAMA_PROMPT_CAPTION_MONDAY
    )
    prompt_friday = (
        GEMINI_PROMPT_CAPTION_FRIDAY if caption_llm.is_cloud_llm else OLLAMA_PROMPT_CAPTION_FRIDAY
    )

    sys_role_m = (
        "Du bist ein eleganter Copywriter."
        if caption_llm.is_cloud_llm
        else "Du bist Social Media Manager."
    )
    sys_role_f = (
        "Du bist ein eleganter Copywriter."
        if caption_llm.is_cloud_llm
        else "Du bist Community Manager."
    )

    # Monday
    try:
        m_prompt = prompt_monday.format(title=title, context=context)
        m_raw = caption_llm.chat(sys_role_m, m_prompt, temp=0.4)
        h, b = parse_llm_response(m_raw, title)
        res["monday"] = {
            "headline": h,
            "body": ensure_standard_hashtags(b, standard_tags=standard_tags),
        }
    except Exception as e:
        print(f"Fehler Monday Gen: {e}")

    # Friday
    try:
        f_prompt = prompt_friday.format(
            context=context,
            next_date=next_sunday_info["date"],
            next_preacher=next_sunday_info["prediger"],
            next_topic=next_sunday_info["thema"],
            next_specials=next_sunday_info["specials"],
        )
        f_raw = caption_llm.chat(sys_role_f, f_prompt, temp=0.3)
        h, b = parse_llm_response(f_raw, title)
        res["friday"] = {
            "headline": h,
            "body": ensure_standard_hashtags(b, standard_tags=standard_tags),
        }
    except Exception as e:
        print(f"Fehler Friday Gen: {e}")

    return res


# ====================== MAIN ======================


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--highlights", required=True)
    ap.add_argument("--srt", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json")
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
    ap.add_argument("--gemini-api-key", default=None)
    ap.add_argument("--openrouter-api-key", default=None)
    ap.add_argument("--openai-api-key", default=None)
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

    # 1. Config aus der Datei laden
    config = {}
    config_file = pathlib.Path(args.config)
    if config_file.exists():
        config = (
            yaml.safe_load(config_file.read_text(encoding="utf-8"))
            or {}
        )

    # 2. Nur explizit gesetzte Argumente als Override zulassen
    config = apply_cli_model_overrides(config, args)

    if "llm_provider" not in config:
        config["llm_provider"] = os.getenv("LLM_PROVIDER", "ollama")

    use_llm = not args.no_llm

    llm = None
    if use_llm:
        print("\n" + "=" * 40)
        llm = UnifiedLLM(config)
        print(f"LLM: {llm.provider} / {llm.model}")
        print("=" * 40 + "\n")
    else:
        print("\n⚠️  WARNUNG: LLM Modus ist DEAKTIVIERT. Erstelle Placeholder-Titel.\n")

    subs = load_srt(args.srt)
    total_duration = 0.0
    media_duration: Optional[float] = None
    if subs:
        raw_duration = subs[-1].end.total_seconds()
        if math.isfinite(raw_duration) and raw_duration > 0:
            total_duration = raw_duration
            media_duration = raw_duration
            print(f"ℹ️ Mediendauer-Proxy aus SRT-Ende: {raw_duration:.3f}s")
        else:
            print(
                f"⚠️ SRT-Ende als Mediendauer-Proxy ungültig: {raw_duration!r}; "
                "Media-Boundary unbekannt"
            )
    else:
        print("⚠️ Keine SRT-Daten; Mediendauer unbekannt")

    processor = SubtitleProcessor()
    transcription_json = (
        pathlib.Path(args.transcription_json)
        if args.transcription_json
        else None
    )
    words = (
        processor.load_words_from_json(transcription_json)
        if transcription_json and transcription_json.exists()
        else []
    )

    hl_path = pathlib.Path(args.highlights)
    longlist_path = hl_path.parent / "highlights_longlist.md"

    if hl_path.suffix.lower() == ".json":
        print(f"✅ Nutze JSON Highlights: {hl_path.name}")
        entries = parse_highlights_json(hl_path)
    elif longlist_path.exists():
        print(f"✅ Nutze Longlist-Beschreibungen: {longlist_path.name}")
        entries = parse_longlist(longlist_path)
    else:
        print(f"⚠️ Keine Longlist gefunden. Nutze Fallback.")
        entries = parse_longlist(hl_path)

    if not entries:
        print("❌ Keine Highlights gefunden. Abbruch.")
        return

    summary_path = hl_path.parent / "summary.md"
    summary_text = (
        summary_path.read_text(encoding="utf-8").strip()
        if summary_path.exists()
        else ""
    )

    print(f"Wähle {args.target_count} beste Clips aus {len(entries)} Kandidaten...")
    selected_entries = balance_highlights_from_data(
        entries,
        total_duration,
        args.target_count,
        llm=llm,
        min_gap_sec=args.min_gap_sec,
        summary=summary_text,
    )

    # Sunday Info laden
    next_sunday = get_next_sunday_info(
        pathlib.Path(args.church_yaml) if args.church_yaml else None
    )
    if args.church_yaml and next_sunday.get("has_real_data"):
        print(
            f"ℹ️  Infos für Sonntag geladen: {next_sunday['date']} (Thema: '{next_sunday['thema']}')"
        )

    lines, spans, captions_output = [], [], []
    accepted_spans: list[ClipSpan] = []

    out_md_path = pathlib.Path(args.out_md)
    checkpoint_path = out_md_path.parent / "reel_spans.checkpoint.json"
    checkpoint_clips: dict = {}
    if not getattr(args, "force", False) and checkpoint_path.exists():
        try:
            loaded_cp = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if isinstance(loaded_cp, dict):
                checkpoint_clips = loaded_cp
                print(
                    f"♻️  Span-Checkpoint geladen ({len(checkpoint_clips)} Clips)."
                )
        except Exception:
            checkpoint_clips = {}

    title_llm = _step_llm(llm, "titles")
    cutting_llm = _step_llm(llm, "cutting")
    title_min = int(args.title_min) if args.title_min is not None else int(config.get("title_min", 3))
    title_max = int(args.title_max) if args.title_max is not None else int(config.get("title_max", 6))
    standard_tags = resolve_standard_hashtags(config)

    # --- SCHRITT 1: ERST ALLE FINALEN SCHNITTFENSTER BESTIMMEN (kein blindes Titeling) ---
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
    if cutting_llm and len(uncached_for_batch_cut) >= 2 and getattr(cutting_llm, "is_cloud_llm", False):
        print(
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

        min_allowed_start = (
            max((sp.end + 0.5 for sp in accepted_spans if sp.end <= start_s + 2.0), default=0.0)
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
        except SpanValidationError as e:
            print(f"⚠️ Clip {i} verworfen: {e}")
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

    # --- SCHRITT 1.5: TOKEN-SICHERE SPELLING-KORREKTUR FÜR FINALE CLIPS (Phase 4) ---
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
        print(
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
            print(f"✅ Korrigierte Wort-JSON für Karaoke gespeichert: {saved_corrected.name}")

    # Vollständige Clip-Transkripte extrahieren (Basis für Titel & Captions)
    uncached_clips = []
    for clip in prepared_clips:
        clip["transcript"] = extract_clip_transcript(subs, words, clip["start"], clip["end"])
        if clip["cached"] is None:
            uncached_clips.append(clip)

    # --- SCHRITT 2: SINGLE BATCH-CALL FÜR TITEL + CAPTIONS (Cloud: Gemini & DeepSeek/OpenRouter) ---
    batch_content: dict[int, dict] = {}
    if llm and uncached_clips and getattr(llm, "is_cloud_llm", False) and args.llm_titles:
        print(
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

    # --- SCHRITT 3: AUSGABE & FALLBACK (Ollama / lokale Modelle) ---
    for clip in prepared_clips:
        i = clip["id"]
        start_s = clip["start"]
        end_s = clip["end"]
        cp_key = clip["cp_key"]
        description = clip["description"]
        clip_transcript = clip["transcript"] or description

        if clip["cached"] is not None:
            cached_clip = dict(clip["cached"])
            c_title = str(cached_clip.get("title", "Clip Highlight"))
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
                    "body": ensure_standard_hashtags(
                        str(cached_friday.get("body", "")), standard_tags=standard_tags
                    ),
                },
            }
            cached_clip["monday"] = posts["monday"]
            cached_clip["friday"] = posts["friday"]
            lines.append(
                f"- [{seconds_to_hms_ms(start_s)} -> {seconds_to_hms_ms(end_s)}] {c_title}"
            )
            spans.append(cached_clip)
            md_block = (
                f"### Reel {i}: {c_title}\n"
                f"**Clip:** {seconds_to_hms_ms(start_s)} - {seconds_to_hms_ms(end_s)}\n\n"
                f"#### 🗓️ MONDAY\n"
                f"**Headline:** {posts['monday']['headline']}\n\n"
                f"{posts['monday']['body']}\n\n"
                f"#### ⛪ FRIDAY\n"
                f"**Headline:** {posts['friday']['headline']}\n\n"
                f"{posts['friday']['body']}\n\n"
                f"---\n"
            )
            captions_output.append(md_block)
            print(f"   ♻️  Clip {i} aus Checkpoint übernommen: {c_title}")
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
                    "body": ensure_standard_hashtags("", standard_tags=standard_tags),
                },
            }
            if llm:
                print(f"   -> Generiere Social Media Posts für Clip {i}...")
                posts = llm_generate_posts(
                    llm,
                    title,
                    clip_transcript,
                    next_sunday,
                    standard_tags=standard_tags,
                )

        lines.append(f"- [{seconds_to_hms_ms(start_s)} -> {seconds_to_hms_ms(end_s)}] {title}")
        span_record = {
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

        md_block = (
            f"### Reel {i}: {title}\n"
            f"**Clip:** {seconds_to_hms_ms(start_s)} - {seconds_to_hms_ms(end_s)}\n\n"
            f"#### 🗓️ MONDAY\n"
            f"**Headline:** {posts['monday']['headline']}\n\n"
            f"{posts['monday']['body']}\n\n"
            f"#### ⛪ FRIDAY\n"
            f"**Headline:** {posts['friday']['headline']}\n\n"
            f"{posts['friday']['body']}\n\n"
            f"---\n"
        )
        captions_output.append(md_block)
        print(f"   Clip {i} ({seconds_to_hms(start_s)} -> {seconds_to_hms(end_s)}, {end_s - start_s:.1f}s): {title}")

    # Output
    out_md_path.write_text("\n".join(lines), encoding="utf-8")

    captions_file = out_md_path.parent / "reels_content.md"
    captions_file.write_text("\n".join(captions_output), encoding="utf-8")
    print(f"📄 Captions gespeichert in: {captions_file.name}")

    if args.out_json:
        pathlib.Path(args.out_json).write_text(
            json.dumps(spans, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    preview_file = out_md_path.parent / "preview.html"
    generate_review_preview_html(spans, preview_file)
    print(f"🖼️  Review-Preview gespeichert in: {preview_file.name}")
    if llm is not None and hasattr(llm, "get_usage_summary"):
        telemetry = llm.get_usage_summary()
        save_json(out_md_path.parent / "llm_telemetry.json", telemetry)
        print(
            f"📊 LLM-Telemetrie: {telemetry['calls']} Calls | "
            f"{telemetry['total_tokens']} Tokens | {telemetry['total_latency_sec']:.2f}s"
        )
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    print("Fertig.")


if __name__ == "__main__":
    main()
