#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Title cleaning, hashtag normalization, and Monday/Friday social media copywriting."""

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from loguru import logger

from core.prompts import (
    BATCH_CONTENT_SYSTEM_PROMPT,
    BATCH_CONTENT_USER_PROMPT,
    DEFAULT_REEL_HASHTAGS,
    GEMINI_PROMPT_CAPTION_FRIDAY,
    GEMINI_PROMPT_CAPTION_MONDAY,
    OLLAMA_PROMPT_CAPTION_FRIDAY,
    OLLAMA_PROMPT_CAPTION_MONDAY,
    OLLAMA_PROMPT_RETRY_LAZY,
    OLLAMA_PROMPT_TABLOID_TRANSFORM,
)
from core.schemas import BatchReelContent, invoke_structured_json
from core.time_utils import seconds_to_hms_ms
from domains.highlights.scoring import _step_llm
from domains.social.church_schedule import CHURCH_LOCATION, _next_sunday_date_str

PROMPT_TABLOID_TRANSFORM = OLLAMA_PROMPT_TABLOID_TRANSFORM
PROMPT_RETRY_LAZY = OLLAMA_PROMPT_RETRY_LAZY

_HASHTAG_TOKEN_RE = re.compile(r"^#[^\s#]+$")


def clean_title_final(text: str) -> str:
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


def llm_transform_title(llm: Any, description: str) -> str:
    try:
        prompt = PROMPT_TABLOID_TRANSFORM.format(description=description)
        raw = llm.chat("Du bist Redakteur.", prompt, temp=0.7, max_tokens=60)
        title = clean_title_final(raw)

        if len(title.split()) < 2 or len(title.split()) > 10:
            retry_prompt = PROMPT_RETRY_LAZY.format(description=description)
            raw = llm.chat("Du bist Redakteur.", retry_prompt, temp=0.9, max_tokens=60)
            title = clean_title_final(raw)

        if len(title.split()) < 2:
            return "Highlight ansehen."

        if title[-1] not in ".!?":
            title += "!"

        return title
    except Exception:
        return "Highlight."


def parse_llm_response(raw_text: str, default_headline: str) -> Tuple[str, str]:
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


def _normalize_hashtags(tags: Sequence[str]) -> List[str]:
    normalized: List[str] = []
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


def resolve_standard_hashtags(config: Optional[dict] = None) -> Tuple[str, ...]:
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


def _split_body_and_trailing_tags(body: str) -> Tuple[str, List[str]]:
    raw_lines = (body or "").strip().splitlines()
    trailing_tags: List[str] = []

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
    return main_text, trailing_tags


def ensure_standard_hashtags(
    body: str,
    standard_tags: Sequence[str] = DEFAULT_REEL_HASHTAGS,
) -> str:
    """Ensure all standard hashtags appear cleanly once at the end of a caption body."""
    canonical_standard = _normalize_hashtags(standard_tags)
    if not canonical_standard:
        return (body or "").strip()

    main_text, trailing_tags = _split_body_and_trailing_tags(body)

    merged_tags: List[str] = []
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


def build_friday_info_block(next_sunday_info: Optional[dict] = None) -> str:
    """Build the standardized Sunday info block from schedule data."""
    info = next_sunday_info or {}
    date_str = str(info.get("date") or "").strip() or _next_sunday_date_str()
    location = str(info.get("location") or CHURCH_LOCATION).strip() or CHURCH_LOCATION
    thema = str(info.get("thema") or "").strip()
    prediger = str(info.get("prediger") or "").strip()

    has_kigo = bool(info.get("has_kigo"))
    if not has_kigo:
        specials_low = str(info.get("specials") or "").lower()
        if "kindergottesdienst" in specials_low or "kigo" in specials_low:
            has_kigo = True

    fact_lines = [date_str, location]
    if thema:
        fact_lines.append(f"Thema: {thema}")
    if prediger:
        fact_lines.append(f"Predigt: {prediger}")

    footer = (
        "Kindergottesdienst findet parallel statt, im Anschluss gibt es Kaffee im Foyer."
        if has_kigo
        else "Im Anschluss gibt es Kaffee im Foyer."
    )

    return (
        "Am Sonntag feiern wir Gottesdienst im Christustreff Mering:\n\n"
        + "\n".join(fact_lines)
        + f"\n\n{footer}"
    )


def ensure_friday_info_block(
    body: str,
    next_sunday_info: Optional[dict] = None,
    standard_tags: Sequence[str] = DEFAULT_REEL_HASHTAGS,
) -> str:
    """Append the standardized Friday Sunday-info block after the caption and before hashtags."""
    main_text, trailing_tags = _split_body_and_trailing_tags(body)
    location = (
        str((next_sunday_info or {}).get("location") or CHURCH_LOCATION).strip()
        or CHURCH_LOCATION
    )
    if location not in main_text:
        info_block = build_friday_info_block(next_sunday_info)
        main_text = f"{main_text}\n\n{info_block}" if main_text else info_block

    recombined = (
        f"{main_text}\n\n{' '.join(trailing_tags)}" if trailing_tags else main_text
    )
    return ensure_standard_hashtags(recombined, standard_tags=standard_tags)


def llm_generate_batch_reel_content(
    llm: Any,
    cut_clips: List[Dict[str, Any]],
    summary: str,
    next_sunday_info: Dict[str, Any],
    *,
    title_min: int = 3,
    title_max: int = 6,
    standard_tags: Sequence[str] = DEFAULT_REEL_HASHTAGS,
) -> Dict[int, Dict[str, Any]]:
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
        logger.warning(
            f"⚠️ Batch-Content-Request fehlgeschlagen, nutze Einzel-Fallback: {exc}"
        )
        return {}

    if not batch or not batch.reels:
        return {}

    results: Dict[int, Dict[str, Any]] = {}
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
                "body": ensure_friday_info_block(
                    reel.friday_caption.body,
                    next_sunday_info=next_sunday_info,
                    standard_tags=standard_tags,
                ),
            },
        }
    return results


def llm_generate_posts(
    llm: Any,
    title: str,
    context: str,
    next_sunday_info: Dict[str, Any],
    standard_tags: Sequence[str] = DEFAULT_REEL_HASHTAGS,
) -> Dict[str, Dict[str, str]]:
    caption_llm = _step_llm(llm, "captions")
    res = {
        "monday": {
            "headline": title,
            "body": ensure_standard_hashtags("Link in Bio.", standard_tags=standard_tags),
        },
        "friday": {
            "headline": title,
            "body": ensure_friday_info_block(
                "Wir sehen uns Sonntag!",
                next_sunday_info=next_sunday_info,
                standard_tags=standard_tags,
            ),
        },
    }

    prompt_monday = (
        GEMINI_PROMPT_CAPTION_MONDAY
        if caption_llm.is_cloud_llm
        else OLLAMA_PROMPT_CAPTION_MONDAY
    )
    prompt_friday = (
        GEMINI_PROMPT_CAPTION_FRIDAY
        if caption_llm.is_cloud_llm
        else OLLAMA_PROMPT_CAPTION_FRIDAY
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

    try:
        m_prompt = prompt_monday.format(title=title, context=context)
        m_raw = caption_llm.chat(sys_role_m, m_prompt, temp=0.4)
        headline, body = parse_llm_response(m_raw, title)
        res["monday"] = {
            "headline": headline,
            "body": ensure_standard_hashtags(body, standard_tags=standard_tags),
        }
    except Exception as exc:
        logger.warning(f"Fehler Monday Gen: {exc}")

    try:
        f_prompt = prompt_friday.format(
            context=context,
            next_date=next_sunday_info["date"],
            next_preacher=next_sunday_info["prediger"],
            next_topic=next_sunday_info["thema"],
            next_specials=next_sunday_info["specials"],
        )
        f_raw = caption_llm.chat(sys_role_f, f_prompt, temp=0.3)
        headline, body = parse_llm_response(f_raw, title)
        res["friday"] = {
            "headline": headline,
            "body": ensure_friday_info_block(
                body, next_sunday_info=next_sunday_info, standard_tags=standard_tags
            ),
        }
    except Exception as exc:
        logger.warning(f"Fehler Friday Gen: {exc}")

    return res


def format_reel_markdown_block(
    *,
    reel_index: int,
    title: str,
    filename: str,
    start_sec: float,
    end_sec: float,
    monday: Dict[str, str],
    friday: Dict[str, str],
) -> str:
    """Format a single reel's consolidated social media Markdown entry."""
    dur = max(0.0, float(end_sec) - float(start_sec))
    return (
        f"### Reel {reel_index}: {title}\n"
        f"**Video:** `{filename}`\n"
        f"**Clip:** {seconds_to_hms_ms(start_sec)} - {seconds_to_hms_ms(end_sec)} ({dur:.1f}s)\n\n"
        f"#### 🗓️ MONDAY\n"
        f"**Headline:** {monday['headline']}\n\n"
        f"{monday['body']}\n\n"
        f"#### ⛪ FRIDAY\n"
        f"**Headline:** {friday['headline']}\n\n"
        f"{friday['body']}\n\n"
        f"---\n"
    )
