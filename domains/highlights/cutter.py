#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Bidirectional LLM + prosodic highlight cutting and SRT/highlight parsing."""

import json
import math
import pathlib
import re
from typing import Any, Dict, List, Optional, Tuple

import srt
from loguru import logger

from core.prompts import (
    BATCH_CUTTER_SYSTEM_PROMPT,
    BATCH_CUTTER_USER_PROMPT,
    CUTTER_SYSTEM_PROMPT,
    CUTTER_USER_PROMPT,
    OLLAMA_PROMPT_PICK_END,
)
from core.schemas import BatchClipCutResult, ClipCutResult, invoke_structured_json
from core.span_contract import ClipSpan, clamp_end_to_max, validate_span
from core.time_utils import (
    hms_to_seconds,
    parse_time_to_seconds,
    seconds_to_hms,
    seconds_to_hms_ms,
)
from domains.transcription.processor import SubtitleProcessor

PROMPT_PICK_END = OLLAMA_PROMPT_PICK_END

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


def load_srt(path: pathlib.Path | str) -> List[srt.Subtitle]:
    return list(srt.parse(pathlib.Path(path).read_text(encoding="utf-8")))


def _format_rel_sec(delta: float) -> str:
    sec = int(round(delta))
    return f"+{sec}s" if sec >= 0 else f"{sec}s"


def collect_context_timed(
    subs: List[srt.Subtitle],
    start_s: float,
    duration: float = 60,
    *,
    pre_sec: float = 0.0,
    show_relative: bool = False,
) -> str:
    """Collect timed subtitle cues around ``start_s`` with optional relative offsets."""
    buf = []
    window_start = max(0.0, float(start_s) - max(0.0, float(pre_sec)))
    window_end = float(start_s) + float(duration)
    anchor_marked = False

    for sub in subs:
        cue_start = sub.start.total_seconds()
        cue_end = sub.end.total_seconds()
        if cue_end < window_start:
            continue
        if cue_start > window_end:
            break
        text = re.sub(r"\s+", " ", sub.content.replace("\n", " ").strip())
        if not text:
            continue
        if show_relative or pre_sec > 0.0:
            rel_s = _format_rel_sec(cue_start - start_s)
            rel_e = _format_rel_sec(cue_end - start_s)
            is_anchor = (not anchor_marked) and (
                cue_start - 0.5 <= start_s <= cue_end + 0.5
            )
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
    subs: List[srt.Subtitle],
    target_sec: float,
    *,
    is_end: bool,
    tol: float = 1.5,
) -> Optional[float]:
    """Validate an LLM-chosen timestamp against real SRT cue boundaries."""
    if not subs:
        return target_sec
    best_val: Optional[float] = None
    best_diff = float("inf")
    for sub in subs:
        boundary = sub.end.total_seconds() if is_end else sub.start.total_seconds()
        diff = abs(boundary - target_sec)
        if diff < best_diff:
            best_diff = diff
            best_val = boundary
    if best_val is not None and best_diff <= tol:
        return best_val
    return None


def resolve_prosodic_end_under_max(
    subs: List[srt.Subtitle],
    words: List[dict],
    processor: SubtitleProcessor,
    start_s: float,
    *,
    min_dur: float,
    max_dur: float,
    ideal_dur: Optional[float] = None,
) -> float:
    """Find the best natural sentence ending strictly within [min_dur, max_dur]."""
    target_center = (
        float(ideal_dur) if ideal_dur is not None else (min_dur + max_dur) / 2.0
    )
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
    for sub in subs:
        s_end = sub.end.total_seconds()
        dur = s_end - start_s
        if dur < min_dur:
            continue
        if dur > max_dur:
            break
        if _ends_with_real_sentence(sub.content):
            dist = abs(dur - target_center)
            if dist < best_dist:
                best_dist = dist
                best_end = s_end
    if best_end is not None:
        return best_end
    return start_s + min(max_dur, max(min_dur, target_center))


def cut_clips_batch(
    subs: List[srt.Subtitle],
    candidates: List[Dict[str, Any]],
    cutting_llm: Any,
    *,
    min_s: float,
    max_s: float,
    ideal_min_s: float,
    ideal_max_s: float,
    pre_sec: float = 18.0,
) -> Dict[int, Tuple[float, float]]:
    """Cut multiple uncached clip candidates in ONE structured cloud LLM call."""
    if (
        not cutting_llm
        or len(candidates) < 2
        or not getattr(cutting_llm, "is_cloud_llm", False)
        or not hasattr(cutting_llm, "chat_json")
    ):
        return {}

    clips_payload = []
    anchor_by_id: Dict[int, float] = {}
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
        logger.warning(f"⚠️ Batch-Cutting fehlgeschlagen, nutze Einzel-Fallback: {exc}")
        return {}

    if not batch_res or not batch_res.cuts:
        return {}

    validated: Dict[int, Tuple[float, float]] = {}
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
    subs: List[srt.Subtitle],
    words: List[dict],
    processor: SubtitleProcessor,
    anchor_s: float,
    description: str,
    cutting_llm: Any,
    *,
    min_s: float,
    max_s: float,
    ideal_min_s: float,
    ideal_max_s: float,
    media_duration: Optional[float] = None,
    min_allowed_start: float = 0.0,
    pre_sec: float = 18.0,
    precomputed_cut: Optional[Tuple[float, float]] = None,
) -> Tuple[float, float]:
    """Determine (start_s, end_s) around ``anchor_s`` with bidirectional LLM cutting
    and prosodic fallback under ``max_s``.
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
            getattr(cutting_llm, "is_cloud_llm", False)
            and hasattr(cutting_llm, "chat_json")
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
                logger.warning(
                    f"⚠️ Strukturiertes Cutting fehlgeschlagen, nutze Fallback: {exc}"
                )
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
                    and cand_start
                    >= max(float(min_allowed_start), anchor_s - effective_pre - 2.0)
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


def extract_clip_transcript(
    subs: List[srt.Subtitle],
    words: List[dict],
    start_s: float,
    end_s: float,
) -> str:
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
    for sub in subs:
        if sub.end.total_seconds() <= start_s or sub.start.total_seconds() >= end_s:
            continue
        cleaned = re.sub(r"\s+", " ", sub.content.replace("\n", " ").strip())
        if cleaned:
            cue_texts.append(cleaned)
    return " ".join(cue_texts).strip()


def parse_longlist(path: pathlib.Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    entries = []
    pattern = re.compile(
        r"\[(\d+):(\d+):(\d+(?:\.\d+)?)\]\s*(?:\*\*(.*?)\*\*:?)?\s*\"?(.*?)\"?\s*$",
        re.MULTILINE,
    )
    for line in text.splitlines():
        match = pattern.search(line)
        if match:
            sec = hms_to_seconds(match.group(1), match.group(2), match.group(3))
            desc = match.group(5).strip()
            category = match.group(4)
            if category and len(desc.split()) < 3:
                desc = f"{category}: {desc}"
            entries.append({"sec": sec, "text": desc})
    return entries


def parse_highlights_json(path: pathlib.Path) -> List[Dict[str, Any]]:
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
        entry: Dict[str, Any] = {"sec": start, "text": text}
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
