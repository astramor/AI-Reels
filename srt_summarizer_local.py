#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
srt_summarizer_local.py
-----------------------
Zentrale Zusammenfassung und Highlight-Extraktion.

Nutzt UnifiedLLM aus core/llm_client.py. Cloud-Provider (OpenRouter/OpenAI/
DeepSeek/Gemini) erhalten große Chunks und kreative Cloud-Prompts; lokale
Ollama-Provider erhalten kleinere Chunks und strikte Ollama-Prompts.

Ausgaben:
- summary.md
- highlights_longlist.md
- highlights.md
- highlights.json (für build_highlight_spans.py / batch_reels.py)
- optional exportiertes, gefiltertes Predigt-SRT
"""

import argparse
import json
import os
import pathlib
import re
import sys

import srt
import yaml
from loguru import logger

from core.artifacts import save_json
from core.commands import warn_deprecated_api_key_flags
from core.config import load_dotenv_into_environ
from core.llm_client import UnifiedLLM
from core.prompts import (
    OLLAMA_PROMPT_MAP,
    OLLAMA_PROMPT_REDUCE,
    OLLAMA_PROMPT_CHUNK,
    OLLAMA_PROMPT_MERGE,
    GEMINI_PROMPT_MAP,
    GEMINI_PROMPT_REDUCE,
    GEMINI_PROMPT_CHUNK,
    GEMINI_PROMPT_MERGE,
    SUMMARY_CLOUD_SYSTEM_PROMPT,
    SERMON_BOUNDS_SYSTEM_PROMPT,
    SERMON_BOUNDS_USER_PROMPT,
    SCOUT_CLOUD_SYSTEM_PROMPT,
    SCOUT_CLOUD_USER_PROMPT,
    REDUCE_CLOUD_SYSTEM_PROMPT,
    REDUCE_CLOUD_USER_PROMPT,
)
from core.schemas import (
    ReducedSelection,
    ScoutCandidateList,
    SermonBounds,
    invoke_structured_json,
)
from core.time_utils import parse_time_to_seconds, seconds_to_hms_ms
from domains.transcription.processor import (
    chunk_transcript_lines,
    detect_sermon_window,
    filter_sermon_items,
)
from domains.transcription.whisperx_runner import (
    parse_sermon_boundary as _parse_sermon_boundary,
)


def srt_items(path):
    for it in srt.parse(pathlib.Path(path).read_text(encoding="utf-8")):
        yield it, re.sub(r"\s+", " ", it.content.replace("\n", " ").strip())


def build_highlight_candidates(sermon_items):
    return [
        {
            "start": float(it.start.total_seconds()),
            "text": txt[:200],
        }
        for it, txt in sermon_items
        if txt and txt.strip()
    ]


def _normalize_text(text):
    return re.sub(r"\s+", " ", str(text)).strip().strip('"').lower()


def _text_match_kind(candidate_text, output_text):
    candidate = _normalize_text(candidate_text)
    output = _normalize_text(output_text)
    if not candidate or not output:
        return None
    if candidate == output:
        return "exact"
    if output in candidate or candidate in output:
        return "substring"
    return None


def _select_candidate(candidates, txt, context):
    """Select one candidate only when the text match is unambiguous."""
    if len(candidates) == 1:
        return candidates[0]

    exact_matches = [
        r for r in candidates if _text_match_kind(r["text"], txt) == "exact"
    ]
    if len(exact_matches) == 1:
        return exact_matches[0]
    if len(exact_matches) > 1:
        logger.warning(
            f"{context}: mehrdeutiger exakter Texttreffer; Referenz übersprungen."
        )
        return None

    substring_matches = [
        r for r in candidates if _text_match_kind(r["text"], txt) == "substring"
    ]
    if len(substring_matches) == 1:
        return substring_matches[0]
    if len(substring_matches) > 1:
        logger.warning(
            f"{context}: mehrdeutiger Teiltext-Treffer; Referenz übersprungen."
        )
        return None

    logger.warning(f"{context}: kein eindeutiger Texttreffer; Referenz übersprungen.")
    return None


def _find_candidate(sec, txt, records, tol, legacy_whole_second):
    """Map an LLM timestamp back to the original fractional subtitle start.

    Fractional LLM timestamps must match exactly. Legacy whole-second output
    uses the same-second/nearest compatibility window, but only unambiguous
    text matches are accepted when more than one candidate is eligible.
    """
    exact = [r for r in records if abs(r["start"] - sec) < 1e-6]
    if exact:
        return _select_candidate(exact, txt, "exakte Zeitstempel-Referenz")

    if not legacy_whole_second:
        logger.warning(
            f"Exakte Zeitstempel-Referenz {sec:.3f}: kein exakter Kandidat."
        )
        return None

    sec_int = int(round(sec))
    same_second = [
        r
        for r in records
        if int(round(r["start"])) == sec_int or int(r["start"]) == sec_int
    ]
    if same_second:
        return _select_candidate(
            same_second, txt, "legacy whole-second same-second"
        )

    near = [r for r in records if abs(r["start"] - sec) <= tol]
    if near:
        return _select_candidate(near, txt, "legacy whole-second near")

    logger.warning(
        f"Legacy-Zeitstempel {sec:.3f}: kein passender Kandidat."
    )
    return None


def sanitize_highlights(text, items, tol=8):
    records = [
        {"start": float(it.start.total_seconds()), "text": txt}
        for it, txt in items
    ]
    out = []
    used_starts = []
    line_re = re.compile(
        r"\[(\d{1,2})[:.](\d{1,2})(?:[:.](\d{1,2}(?:\.\d+)?))?\]\s*(.*)"
    )

    for line in text.splitlines():
        if "Zitat:" in line:
            line = line.replace("Das Zitat:", "")

        m = line_re.search(line)
        if not m:
            continue

        h = int(m.group(1))
        minute = int(m.group(2))
        second_text = m.group(3) or "0"
        second = float(second_text)
        txt = re.sub(r"^\*\*[^*]+\*\*:?\s*", "", m.group(4).strip()).strip()
        sec = h * 3600 + minute * 60 + second
        legacy_whole_second = "." not in second_text

        candidate = _find_candidate(
            sec, txt, records, tol, legacy_whole_second
        )
        if not candidate:
            continue

        start = candidate["start"]
        if any(abs(start - used) < 15.0 for used in used_starts):
            continue

        clean = re.sub(
            r"^(Und|Aber|Denn)\s+", "", txt, flags=re.IGNORECASE
        ).strip('"').strip()
        if len(clean) > 8:
            out.append({"start": start, "text": clean})
            used_starts.append(start)
        else:
            logger.warning(
                f"Zeitstempel-Referenz {sec:.3f}: Text zu kurz/unsicher; übersprungen."
            )

    return out


def _dedupe_highlights(highlights):
    seen = set()
    out = []
    for highlight in highlights:
        key = (round(float(highlight["start"]), 6), highlight["text"])
        if key in seen:
            continue
        seen.add(key)
        out.append(highlight)
    return out


def _resolve_structured_highlights(entries, items, tol: int = 8, min_sep: float = 15.0):
    """Map structured Pydantic scout/reduce entries back to exact fractional SRT starts."""
    records = [
        {"start": float(it.start.total_seconds()), "text": txt}
        for it, txt in items
    ]
    resolved = []
    used_starts = []
    for entry in entries:
        raw_start = getattr(entry, "start", None)
        quote = str(getattr(entry, "hook_quote", "") or "").strip()
        if not raw_start or not quote:
            continue
        try:
            sec = parse_time_to_seconds(str(raw_start).strip().strip("[]"))
        except Exception:
            continue
        legacy_whole_second = "." not in str(raw_start)
        candidate = _find_candidate(sec, quote, records, tol, legacy_whole_second)
        if not candidate:
            continue
        start = candidate["start"]
        if any(abs(start - used) < min_sep for used in used_starts):
            continue
        clean = re.sub(r"^(Und|Aber|Denn)\s+", "", quote, flags=re.IGNORECASE).strip('"').strip()
        if len(clean) <= 8:
            continue
        raw_end = getattr(entry, "end", None)
        parsed_end = None
        if raw_end:
            try:
                pe = parse_time_to_seconds(str(raw_end).strip().strip("[]"))
                if pe > start:
                    parsed_end = pe
            except Exception:
                parsed_end = None
        resolved.append(
            {
                "start": start,
                "end": parsed_end,
                "text": clean,
                "category": str(getattr(entry, "category", "kernimpuls") or "kernimpuls"),
                "topic": str(getattr(entry, "topic", "") or ""),
                "reason": str(getattr(entry, "reason", "") or clean),
                "confidence": float(getattr(entry, "confidence", 0.85) or 0.85),
            }
        )
        used_starts.append(start)
    return resolved


def verify_sermon_bounds_with_llm(items, llm, min_minutes: float = 10.0):
    """Optionally refine auto-sermon start/end with a structured cloud LLM call."""
    if not items or llm is None or not getattr(llm, "is_cloud_llm", False) or not hasattr(llm, "chat_json"):
        return None
    t0 = float(items[0][0].start.total_seconds())
    t1 = float(items[-1][0].end.total_seconds())
    if (t1 - t0) < max(120.0, min_minutes * 60.0):
        return None

    # Include first 8 minutes and last 6 minutes (or full window if compact)
    lines = [
        f"[{seconds_to_hms_ms(it.start.total_seconds())}] {txt}"
        for it, txt in items
        if (it.start.total_seconds() <= t0 + 480.0) or (it.start.total_seconds() >= t1 - 360.0)
    ]
    if not lines:
        return None
    transcript_excerpt = "\n".join(lines)
    try:
        bounds = invoke_structured_json(
            llm,
            SERMON_BOUNDS_SYSTEM_PROMPT,
            SERMON_BOUNDS_USER_PROMPT.format(transcript=transcript_excerpt),
            SermonBounds,
            temp=0.0,
            max_tokens=512,
            step_name="bounds",
        )
    except Exception as exc:
        logger.warning(f"Sermon-Bounds-Verifikation übersprungen: {exc}")
        return None
    if bounds is None:
        return None

    try:
        new_start = parse_time_to_seconds(bounds.sermon_start.strip().strip("[]"))
        new_end = parse_time_to_seconds(bounds.sermon_end.strip().strip("[]"))
    except Exception:
        return None

    # Validate refined bounds are sane and preserve at least 50% of the sermon
    if not (t0 - 5.0 <= new_start < new_end <= t1 + 5.0):
        return None
    if (new_end - new_start) < max(min_minutes * 60.0 * 0.8, (t1 - t0) * 0.5):
        return None
    return max(t0, new_start), min(t1, new_end), bounds


def _map_model_to_provider_field(conf, provider, model):
    """Write the explicit model into the provider-specific config field."""
    if provider == "openrouter":
        nested = conf.get("openrouter")
        if isinstance(nested, dict):
            nested["model"] = model
        else:
            conf["openrouter_model"] = model
    elif provider == "openai":
        conf["openai_model"] = model
    elif provider == "gemini":
        conf["gemini_model"] = model
    elif provider == "ollama":
        conf["ollama_model"] = model
    elif provider == "llama-server":
        conf["llama_server_model"] = model
    # Keep the legacy generic field populated; provider-specific fields still win.
    conf["llm_model"] = model


def fix_srt_spelling(items, llm, batch_size: int = 30):
    """Apply a 1:1 line-locked LLM spell-correction pass for theological terms."""
    if not items or llm is None:
        return items

    corrected_items = []
    sys_p = (
        "Du bist Lektor für deutsche Predigt-Transkripte. "
        "Korrigiere ausschließlich Transkriptionsfehler (z.B. biblische Namen, Bibelbücher, Eigennamen). "
        "Antworte strikt als JSON-Objekt {\"lines\": [...]} mit EXAKT derselben Zeilenanzahl."
    )
    for idx in range(0, len(items), batch_size):
        batch = items[idx : idx + batch_size]
        texts = [txt for _it, txt in batch]
        user_p = (
            f"Korrigiere diese {len(texts)} Zeilen (EXAKT {len(texts)} Einträge):\n"
            f"{json.dumps({'lines': texts}, ensure_ascii=False)}"
        )
        try:
            raw = llm.chat_json(sys_p, user_p, temp=0.0)
            parsed = json.loads(raw) if raw else {}
            lines = parsed.get("lines") if isinstance(parsed, dict) else parsed
            if isinstance(lines, list) and len(lines) == len(batch):
                for (it, old_txt), new_txt in zip(batch, lines):
                    cleaned = str(new_txt).strip() or old_txt
                    new_sub = srt.Subtitle(
                        index=it.index,
                        start=it.start,
                        end=it.end,
                        content=cleaned,
                    )
                    corrected_items.append((new_sub, cleaned))
                continue
        except Exception as exc:
            logger.warning(f"SRT Spell-Correction Batch übersprungen: {exc}")
        corrected_items.extend(batch)
    return corrected_items


def run(args):
    if (
        not isinstance(args.max_highlights, int)
        or isinstance(args.max_highlights, bool)
        or args.max_highlights <= 0
    ):
        raise ValueError("max_highlights muss eine positive Ganzzahl sein")

    load_dotenv_into_environ()

    conf = {}
    config_file = pathlib.Path(getattr(args, "config", None) or "config.yaml")
    if config_file.exists():
        conf = yaml.safe_load(
            config_file.read_text(encoding="utf-8")
        ) or {}

    # 1. Provider override must happen BEFORE UnifiedLLM is initialized.
    if args.llm_provider:
        conf["llm_provider"] = args.llm_provider
        conf["llm_provider_explicit"] = bool(getattr(args, "provider_explicit", True))

    provider = str(conf.get("llm_provider", os.getenv("LLM_PROVIDER", "ollama"))).lower()
    if provider == "gemini-api":
        provider = "gemini"
    conf.setdefault("llm_provider", provider)

    # 2. Explicit model override mapped to the active provider's field.
    if args.model:
        _map_model_to_provider_field(conf, provider, args.model)
        conf["model_explicit"] = bool(getattr(args, "model_explicit", True))

    # 3. Explicit API-key overrides win over environment and YAML.
    warn_deprecated_api_key_flags(args, warn_fn=logger.warning)
    gemini_key = getattr(args, "gemini_api_key", None)
    if gemini_key:
        conf["gemini_api_key"] = gemini_key
        conf["gemini_api_key_explicit"] = True
    openrouter_key = getattr(args, "openrouter_api_key", None)
    if openrouter_key:
        conf["openrouter_api_key"] = openrouter_key
        conf["openrouter_api_key_explicit"] = True
    openai_key = getattr(args, "openai_api_key", None)
    if openai_key:
        conf["openai_api_key"] = openai_key
        conf["openai_api_key_explicit"] = True
    allow_cloud_fb = getattr(args, "allow_cloud_fallback", None)
    if allow_cloud_fb is not None:
        conf["allow_cloud_fallback"] = bool(allow_cloud_fb)
    else:
        env_cloud_fb = os.getenv("ALLOW_CLOUD_FALLBACK", "").strip().lower()
        if env_cloud_fb:
            conf["allow_cloud_fallback"] = env_cloud_fb in ("1", "true", "yes", "on")

    env_timeout_raw = os.getenv("LLM_TIMEOUT", "").strip()
    if env_timeout_raw:
        base_timeout = float(env_timeout_raw)
    elif conf.get("llm_timeout") is not None:
        base_timeout = float(conf["llm_timeout"])
    else:
        base_timeout = 120.0

    req_timeout = getattr(args, "timeout", None)
    if req_timeout:
        conf["llm_timeout"] = min(float(req_timeout), base_timeout)
    else:
        conf["llm_timeout"] = base_timeout

    base_llm = UnifiedLLM(conf)
    llm = base_llm.for_step("summarizer") if hasattr(base_llm, "for_step") else base_llm
    bounds_llm = base_llm.for_step("bounds") if hasattr(base_llm, "for_step") else llm
    scout_llm = base_llm.for_step("scout") if hasattr(base_llm, "for_step") else llm
    reduce_llm = base_llm.for_step("reduce") if hasattr(base_llm, "for_step") else llm
    spelling_llm = base_llm.for_step("spelling") if hasattr(base_llm, "for_step") else llm
    logger.info(
        f"LLM: {getattr(llm, 'provider', 'unknown')} / "
        f"{getattr(llm, 'model', 'unknown')}"
    )

    # 3. Prompt and chunk selection based on cloud/local, not Gemini-only.
    prompt_map = GEMINI_PROMPT_MAP if llm.is_cloud_llm else OLLAMA_PROMPT_MAP
    prompt_reduce = (
        GEMINI_PROMPT_REDUCE if llm.is_cloud_llm else OLLAMA_PROMPT_REDUCE
    )
    prompt_chunk = GEMINI_PROMPT_CHUNK if llm.is_cloud_llm else OLLAMA_PROMPT_CHUNK
    prompt_merge = GEMINI_PROMPT_MERGE if llm.is_cloud_llm else OLLAMA_PROMPT_MERGE
    c_size = int(conf.get("cloud_chunk_chars", 250000)) if llm.is_cloud_llm else 6000

    items_all = list(srt_items(args.srt))
    if not items_all:
        raise ValueError("Das SRT-Transkript ist leer.")

    t0 = items_all[0][0].start.total_seconds()
    t1 = items_all[-1][0].end.total_seconds()

    if (
        getattr(args, "auto_sermon", False)
        and not args.sermon_start
        and not args.sermon_end
    ):
        min_mins = getattr(args, "min_sermon_minutes", None) or 10
        detected = detect_sermon_window(items_all, min_minutes=float(min_mins))
        if detected is not None:
            t0, t1 = detected
            logger.info(
                f"🎯 Auto-Sermon erkannt: {seconds_to_hms_ms(t0)} -> {seconds_to_hms_ms(t1)}"
            )
            verify_bounds = conf.get("verify_sermon_bounds", True)
            if getattr(args, "verify_sermon_bounds", None) is not None:
                verify_bounds = bool(args.verify_sermon_bounds)
            if verify_bounds and getattr(bounds_llm, "is_cloud_llm", False):
                prelim_items = filter_sermon_items(items_all, t0, t1)
                refined = verify_sermon_bounds_with_llm(
                    prelim_items, bounds_llm, min_minutes=float(min_mins)
                )
                if refined is not None:
                    t0, t1, bounds_meta = refined
                    logger.info(
                        f"🎯 Auto-Sermon durch LLM verfeinert: "
                        f"{seconds_to_hms_ms(t0)} -> {seconds_to_hms_ms(t1)}"
                    )
        else:
            logger.warning(
                "Auto-Sermon konnte kein Predigt-Fenster eingrenzen; nutze gesamtes Transkript."
            )

    if args.sermon_start:
        t0 = _parse_sermon_boundary(args.sermon_start, "sermon_start")
    if args.sermon_end:
        t1 = _parse_sermon_boundary(args.sermon_end, "sermon_end")

    if t1 <= t0:
        raise ValueError(
            f"Ungültiges Predigt-Fenster: start={t0:.2f}s, end={t1:.2f}s"
        )

    items = filter_sermon_items(items_all, t0, t1)
    if not items:
        raise ValueError("Keine Untertitel im angegebenen Predigt-Fenster.")

    if getattr(args, "fix_spelling", False):
        logger.info("✍️  Starte Spell-Correction für Predigt-SRT...")
        items = fix_srt_spelling(items, spelling_llm)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 4. Export the processed/filtered sermon SRT.
    if args.export_sermon_srt:
        export_path = pathlib.Path(args.export_sermon_srt)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        export_path.write_text(
            srt.compose([it for it, _txt in items]), encoding="utf-8"
        )
        logger.info(f"Predigt-SRT exportiert: {export_path}")

    transcript_lines = [
        f"[{seconds_to_hms_ms(it.start.total_seconds())}] {txt}"
        for it, txt in items
    ]
    transcript = "\n".join(transcript_lines)
    (out_dir / "transcript_predigt.txt").write_text(transcript, encoding="utf-8")

    force_rebuild = bool(getattr(args, "force", False))

    # 5. Summary (mit Checkpoint-Resume, zeilensauberes Chunking)
    summary_path = out_dir / "summary.md"
    if not force_rebuild and summary_path.exists() and summary_path.stat().st_size > 0:
        full_sum = summary_path.read_text(encoding="utf-8")
        logger.info("--- Summary aus Checkpoint geladen (summary.md) ---")
    else:
        chunks = chunk_transcript_lines(
            transcript_lines, max_chars=c_size, overlap_chars=0
        )
        parts = []
        logger.info(f"--- Summary ({len(chunks)} Chunks, c_size={c_size}) ---")
        summary_sys = (
            SUMMARY_CLOUD_SYSTEM_PROMPT
            if (llm.is_cloud_llm and hasattr(llm, "chat_json"))
            else "Du bist Redakteur."
        )
        for chunk in chunks:
            parts.append(
                llm.chat(
                    summary_sys,
                    prompt_chunk.format(chunk=chunk),
                    temp=0.1,
                )
            )

        if len(parts) == 1:
            full_sum = parts[0]
        else:
            full_sum = llm.chat(
                summary_sys,
                prompt_merge.format(parts="\n".join(parts)),
                temp=0.1,
            )
        summary_path.write_text(full_sum, encoding="utf-8")

    # 6. Highlights scouting (mit strukturiertem JSON-Checkpoint-Resume & überlappendem Chunking)
    candidates = build_highlight_candidates(items)
    longlist_path = out_dir / "highlights_longlist.md"
    longlist_json_path = out_dir / "highlights_longlist.json"
    use_structured_cloud = bool(
        getattr(scout_llm, "is_cloud_llm", False) and hasattr(scout_llm, "chat_json")
    )
    structured_scout_entries = []

    if (
        not force_rebuild
        and longlist_json_path.exists()
        and longlist_json_path.stat().st_size > 0
    ):
        try:
            loaded_raw = json.loads(longlist_json_path.read_text(encoding="utf-8"))
            loaded_list = ScoutCandidateList.model_validate(loaded_raw)
            structured_scout_entries = list(loaded_list.candidates)
            longlist = [
                f"- [{cand.start}] **{cand.category} | {cand.topic}**: {cand.hook_quote}"
                for cand in structured_scout_entries
            ]
            logger.info(
                f"--- Strukturierte Longlist aus JSON-Checkpoint geladen ({len(structured_scout_entries)} Einträge) ---"
            )
        except Exception as exc:
            logger.warning(f"JSON-Longlist-Checkpoint ungültig, prüfe Markdown/Neustart: {exc}")
            structured_scout_entries = []
            longlist = []
    elif (
        not force_rebuild
        and longlist_path.exists()
        and longlist_path.stat().st_size > 0
    ):
        longlist = [
            line
            for line in longlist_path.read_text(encoding="utf-8").splitlines()
            if "[" in line
        ]
        logger.info(
            f"--- Longlist aus Checkpoint geladen ({len(longlist)} Einträge) ---"
        )
    else:
        longlist = []

    if not longlist:
        logger.info("--- Highlights Scouting ---")
        candidate_lines = [
            f"[{seconds_to_hms_ms(c['start'])}] {c['text']}" for c in candidates
        ]
        overlap_chars = min(1200, max(0, c_size // 5))
        hl_chunks = chunk_transcript_lines(
            candidate_lines, max_chars=c_size, overlap_chars=overlap_chars
        )

        for i, chunk in enumerate(hl_chunks):
            logger.info(f"Scout Chunk {i + 1}/{len(hl_chunks)}...")
            if use_structured_cloud:
                try:
                    scout_res = invoke_structured_json(
                        scout_llm,
                        SCOUT_CLOUD_SYSTEM_PROMPT,
                        SCOUT_CLOUD_USER_PROMPT.format(block=chunk),
                        ScoutCandidateList,
                        temp=0.3,
                        max_tokens=4096,
                        step_name="scout",
                    )
                    if scout_res and scout_res.candidates:
                        structured_scout_entries.extend(scout_res.candidates)
                        for cand in scout_res.candidates:
                            longlist.append(
                                f"- [{cand.start}] **{cand.category} | {cand.topic}**: {cand.hook_quote}"
                            )
                        continue
                except Exception as exc:
                    logger.warning(f"Strukturiertes Scouting fehlgeschlagen, nutze Text-Fallback: {exc}")
            res = scout_llm.chat("Scout", prompt_map.format(block=chunk), temp=0.3)
            longlist.extend([line for line in res.splitlines() if "[" in line])

        longlist_path.write_text(
            "\n".join(longlist), encoding="utf-8"
        )
        if structured_scout_entries:
            save_json(
                longlist_json_path,
                ScoutCandidateList(candidates=structured_scout_entries).model_dump(),
            )

    # 7. Reduce / curation
    logger.info(f"Reducing ({len(longlist)} Candidates)...")
    final_clean = []
    if use_structured_cloud and longlist:
        try:
            reduced = invoke_structured_json(
                reduce_llm,
                REDUCE_CLOUD_SYSTEM_PROMPT.format(n=args.max_highlights),
                REDUCE_CLOUD_USER_PROMPT.format(
                    n=args.max_highlights,
                    summary=full_sum or "(keine Zusammenfassung)",
                    longlist="\n".join(longlist),
                ),
                ReducedSelection,
                temp=0.2,
                max_tokens=4096,
                step_name="reduce",
            )
            if reduced and reduced.highlights:
                final_clean = _resolve_structured_highlights(
                    reduced.highlights, items, tol=args.strict_snap_tol
                )
        except Exception as exc:
            logger.warning(f"Strukturiertes Reduce fehlgeschlagen, nutze Text-Fallback: {exc}")

    if not final_clean:
        final_raw = reduce_llm.chat(
            "Editor",
            prompt_reduce.format(
                longlist="\n".join(longlist),
                n=args.max_highlights,
            ),
            temp=0.2,
        )
        final_clean = sanitize_highlights(final_raw, items, args.strict_snap_tol)

    if len(final_clean) < args.max_highlights:
        logger.warning("Auffüllen aus Longlist...")
        more = (
            _resolve_structured_highlights(structured_scout_entries, items, tol=args.strict_snap_tol)
            if structured_scout_entries
            else []
        )
        if not more:
            more = sanitize_highlights(
                "\n".join(longlist), items, args.strict_snap_tol
            )
        existing_starts = [h["start"] for h in final_clean]
        for entry in more:
            if len(final_clean) >= args.max_highlights:
                break
            if all(abs(entry["start"] - s) >= 15.0 for s in existing_starts):
                final_clean.append(entry)
                existing_starts.append(entry["start"])

    if not final_clean and candidates:
        logger.warning("Keine kuratierten Highlights; nutze Kandidaten-Fallback.")
        final_clean = candidates[: args.max_highlights]

    final_clean = _dedupe_highlights(final_clean)
    final_clean = final_clean[: args.max_highlights]

    (out_dir / "highlights.md").write_text(
        "\n".join(
            f"- [{seconds_to_hms_ms(h['start'])}] {h['text']}"
            for h in final_clean
        ),
        encoding="utf-8",
    )

    # 8. Write strict JSON for build_highlight_spans.py / batch_reels.py.
    payload = []
    for highlight in final_clean:
        start = float(highlight["start"])
        text = highlight["text"]

        end = highlight.get("end") or min(start + 25.0, t1)
        if end <= start:
            end = start + 1.0

        payload.append(
            {
                "title": text[:100],
                "start": start,
                "end": end,
                "reason": highlight.get("reason") or text,
                "hook": text,
                "category": highlight.get("category", "kernimpuls"),
                "topic": highlight.get("topic", ""),
                "confidence": float(highlight.get("confidence", 0.85)),
            }
        )

    (out_dir / "highlights.json").write_text(
        json.dumps({"highlights": payload}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.success(f"Highlights gespeichert in: {out_dir / 'highlights.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srt", required=True)
    ap.add_argument("--out_dir", default="out_summ")
    ap.add_argument("--max-highlights", type=int, default=8)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", default=None)
    ap.add_argument("--llm-provider", default=None)
    ap.add_argument("--gemini-api-key", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--openrouter-api-key", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--openai-api-key", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--export-sermon-srt")
    ap.add_argument("--sermon-start")
    ap.add_argument("--sermon-end")
    ap.add_argument("--strict-snap-tol", type=int, default=8)
    ap.add_argument("--fix-spelling", action="store_true")
    ap.add_argument("--auto-sermon", action="store_true")
    ap.add_argument("--min-sermon-minutes", type=int)
    ap.add_argument("--preset")
    ap.add_argument("--min-gap-sec", type=int)
    ap.add_argument("--timeout", type=int)
    ap.add_argument("--force", action="store_true")

    args = ap.parse_args()

    try:
        run(args)
    except Exception as e:
        logger.exception(f"Fehler im Summarizer: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
