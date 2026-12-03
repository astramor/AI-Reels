#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
build_highlight_spans.py (ULTIMATE HYBRID EDITION)
--------------------------------------------------
- WEICHE: Ollama (Tabloid Style) / Gemini (Batch Mode)
- PROMPTS: Vollständig isolierte Prompts für Ollama und Gemini!
"""

import argparse, pathlib, re, json, yaml, difflib, math
from datetime import datetime
from typing import Optional
import srt
from core.time_utils import parse_time_to_seconds, seconds_to_hms, seconds_to_hms_ms, hms_to_seconds
from core.llm_client import UnifiedLLM, clean_thinking
from core.artifacts import generate_review_preview_html, save_json
from core.prompts import (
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


def collect_context_timed(subs, start_s, duration=60):
    buf = []
    for s in subs:
        if s.end.total_seconds() < start_s:
            continue
        if s.start.total_seconds() > start_s + duration:
            break
        buf.append(f"[{seconds_to_hms(s.end.total_seconds())}] {s.content.strip()}")
    return "\n".join(buf)


def get_next_sunday_info(yaml_path):
    defaults = {
        "date": "diesen Sonntag, 10:00 Uhr",
        "prediger": "unserem Team",
        "thema": "",
        "specials": "Gute Musik & Kaffee",
    }
    if not yaml_path:
        return defaults
    if not yaml_path.exists():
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
            except:
                continue
    except Exception as e:
        print(f"⚠️ Fehler beim Lesen der besuchen.md: {e}")
    return defaults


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
        text = f"{title}: {reason}" if reason else title
        entries.append({"sec": start, "text": text})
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


def score_candidates_with_llm(entries, total_duration, llm):
    """Score all candidates in one structured JSON batch request."""
    if not llm or not entries:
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
        clips_json=json.dumps(clips, ensure_ascii=False, indent=2)
    )

    try:
        raw = llm.chat_json(SCORE_SYSTEM_PROMPT, prompt)
        if not raw:
            return None

        data = json.loads(raw)
        if isinstance(data, list):
            score_items = data
        elif isinstance(data, dict):
            score_items = data.get("scores", [])
        else:
            return None

        scores = {}
        for item in score_items:
            if not isinstance(item, dict):
                continue
            try:
                cid = int(item["id"])
                hook = max(1, min(10, int(item["hook_strength"])))
                clarity = max(1, min(10, int(item["standalone_clarity"])))
                value = max(1, min(10, int(item["emotional_or_practical_value"])))
            except (KeyError, TypeError, ValueError):
                continue
            scores[cid] = hook + clarity + value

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
):
    if not entries or target_count <= 0:
        return []

    entries.sort(key=lambda x: x["sec"])
    scores = score_candidates_with_llm(entries, total_duration, llm)
    if not scores:
        return _fallback_balance(
            entries, total_duration, target_count, min_gap_sec=min_gap_sec
        )

    selected = []
    selected_secs = []
    used_indices = set()
    sector_size = total_duration / target_count

    for i in range(target_count):
        sector_start = i * sector_size
        sector_end = (i + 1) * sector_size

        candidates = []
        for idx, e in enumerate(entries):
            if idx in used_indices:
                continue
            if sector_start <= e["sec"] < sector_end:
                candidates.append((idx, e))

        # Highest LLM score first, then earlier position as tie-breaker.
        candidates.sort(key=lambda item: (-scores.get(item[0] + 1, 0), item[1]["sec"]))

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
            remaining.sort(
                key=lambda item: (
                    -scores.get(item[0] + 1, 0),
                    abs(item[1]["sec"] - sector_start),
                )
            )
            for idx, e in remaining:
                if all(abs(e["sec"] - s) >= min_gap_sec for s in selected_secs):
                    chosen = (idx, e)
                    break

        if chosen is not None:
            idx, e = chosen
            selected.append(e)
            used_indices.add(idx)
            selected_secs.append(e["sec"])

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


def llm_generate_posts(llm, title, context, next_sunday_info):
    res = {
        "monday": {"headline": title, "body": "Link in Bio."},
        "friday": {"headline": title, "body": "Wir sehen uns Sonntag!"},
    }

    # 1. WEICHE: Den richtigen Prompt anhand des Modells wählen
    prompt_monday = (
        GEMINI_PROMPT_CAPTION_MONDAY if llm.is_cloud_llm else OLLAMA_PROMPT_CAPTION_MONDAY
    )
    prompt_friday = (
        GEMINI_PROMPT_CAPTION_FRIDAY if llm.is_cloud_llm else OLLAMA_PROMPT_CAPTION_FRIDAY
    )

    sys_role_m = (
        "Du bist ein eleganter Copywriter."
        if llm.is_cloud_llm
        else "Du bist Social Media Manager."
    )
    sys_role_f = (
        "Du bist ein eleganter Copywriter."
        if llm.is_cloud_llm
        else "Du bist Community Manager."
    )

    # Monday
    try:
        m_prompt = prompt_monday.format(title=title, context=context)
        m_raw = llm.chat(sys_role_m, m_prompt, temp=0.4)
        h, b = parse_llm_response(m_raw, title)
        res["monday"] = {"headline": h, "body": b}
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
        f_raw = llm.chat(sys_role_f, f_prompt, temp=0.3)
        h, b = parse_llm_response(f_raw, title)
        res["friday"] = {"headline": h, "body": b}
    except Exception as e:
        print(f"Fehler Friday Gen: {e}")

    return res


# ====================== MAIN ======================


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--highlights", required=True)
    ap.add_argument("--srt", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json")
    ap.add_argument("--transcription-json")
    ap.add_argument("--target-count", type=int, default=6)
    ap.add_argument("--target-min", type=int, default=15)
    ap.add_argument("--target-max", type=int, default=60)
    ap.add_argument("--min-gap-sec", type=int, default=30)
    ap.add_argument("--llm-titles", action="store_true")
    ap.add_argument("--no-llm", action="store_true")

    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--llm-provider", default=None)
    ap.add_argument("--gemini-api-key", default=None)
    ap.add_argument("--openrouter-api-key", default=None)
    ap.add_argument("--gemini-model", default=None)

    ap.add_argument("--title-min")
    ap.add_argument("--title-max")
    ap.add_argument("--church-yaml")
    ap.add_argument("--end-boundary")
    ap.add_argument("--end-forward-tol")
    ap.add_argument("--title-model")
    ap.add_argument("--force", action="store_true")

    args = ap.parse_args()

    # 1. Config aus der Datei laden
    config = {}
    if pathlib.Path("config.yaml").exists():
        config = (
            yaml.safe_load(pathlib.Path("config.yaml").read_text(encoding="utf-8"))
            or {}
        )

    # 2. Nur explizit gesetzte Argumente als Override zulassen
    config = apply_cli_model_overrides(config, args)

    if "llm_provider" not in config:
        config["llm_provider"] = "ollama"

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

    print(f"Wähle {args.target_count} beste Clips aus {len(entries)} Kandidaten...")
    selected_entries = balance_highlights_from_data(
        entries,
        total_duration,
        args.target_count,
        llm=llm,
        min_gap_sec=args.min_gap_sec,
    )

    # Sunday Info laden
    next_sunday = get_next_sunday_info(
        pathlib.Path(args.church_yaml) if args.church_yaml else None
    )
    if args.church_yaml:
        print(
            f"ℹ️  Infos für Sonntag geladen: {next_sunday['date']} (Thema: '{next_sunday['thema']}')"
        )

    lines, spans, captions_output = [], [], []
    accepted_spans: list[ClipSpan] = []
    generated_gemini_titles = {}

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

    # --- CLOUD BATCH VERARBEITUNG FÜR TITEL (Gemini / OpenAI / OpenRouter) ---
    if llm and llm.is_cloud_llm and args.llm_titles:
        print(f"🚀 Sende Batch-Request für alle Titel an {llm.provider}...")
        clips_text = "".join(
            [
                f"\nCLIP {i}:\n{item['text']}\n---"
                for i, item in enumerate(selected_entries, 1)
            ]
        )
        full_prompt = GEMINI_BATCH_USER_TEMPLATE.format(clips_text=clips_text)
        try:
            json_str = llm.chat_json(GEMINI_BATCH_SYSTEM_PROMPT, full_prompt)
        except Exception as e:
            print(f"❌ Batch-Titel-Request fehlgeschlagen: {e}")
            json_str = None

        if json_str:
            try:
                data_list = json.loads(
                    json_str.replace("```json", "").replace("```", "").strip()
                )
                if isinstance(data_list, dict):
                    data_list = data_list.get("titles", data_list.get("clips", []))
                for item in data_list:
                    if isinstance(item, dict) and "id" in item:
                        generated_gemini_titles[int(item["id"])] = clean_title_final(
                            item.get("title", "")
                        )
            except Exception as e:
                print(f"❌ JSON Parse Error: {e}")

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
                posts = {
                    "monday": cached_clip.get("monday", {"headline": c_title, "body": ""}),
                    "friday": cached_clip.get("friday", {"headline": c_title, "body": ""}),
                }
                lines.append(
                    f"- [{seconds_to_hms_ms(final_span.start)} -> {seconds_to_hms_ms(final_span.end)}] {c_title}"
                )
                spans.append(cached_clip)
                md_block = (
                    f"### Reel {i}: {c_title}\n"
                    f"**Clip:** {seconds_to_hms_ms(final_span.start)} - {seconds_to_hms_ms(final_span.end)}\n\n"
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
            except SpanValidationError:
                pass

        # A.0 ACOUSTIC START SNAP & FILLER TRIMMING (only when WhisperX words are available)
        if words:
            start_s = processor.snap_start_to_sentence_begin(words, start_s)
            start_s = processor.trim_leading_fillers(words, start_s)

        # A. SMART CUT (Narrative Arc End Detection for all LLM providers)
        end_s: Optional[float] = None
        if llm:
            ctx_timed = collect_context_timed(subs, start_s, args.target_max + 10)
            end_resp = llm.chat(
                "Cutter",
                PROMPT_PICK_END.format(
                    min_s=args.target_min, max_s=args.target_max, context=ctx_timed
                ),
                temp=0.1,
                max_tokens=20,
            )
            parsed_end = extract_timestamp_from_llm_response(end_resp)
            if parsed_end is not None and parsed_end > start_s:
                end_s = parsed_end

        if end_s is None:
            if words:
                end_s = processor.find_prosodic_smart_end(
                    words,
                    start_s,
                    min_dur=args.target_min,
                    max_dur=args.target_max,
                )
            else:
                for s in subs:
                    s_end = s.end.total_seconds()
                    if s_end > start_s + args.target_max:
                        break
                    if s_end >= start_s + args.target_min and _ends_with_real_sentence(s.content):
                        end_s = s_end
                        break
            if end_s is None:
                end_s = start_s + min(args.target_max, max(args.target_min, 30.0))

        # A.2 PAUSE-SAFE CLAMPING & ACOUSTIC PAUSE SNAP
        end_s = clamp_end_to_max(start_s, end_s, args.target_max, media_duration)
        if words:
            effective_max_dur = (
                min(args.target_max, media_duration - start_s)
                if media_duration is not None
                else args.target_max
            )
            if effective_max_dur >= args.target_min:
                end_s = processor.snap_end_to_speech_pause(
                    words,
                    chosen_end=end_s,
                    start_sec=start_s,
                    min_duration=args.target_min,
                    max_duration=effective_max_dur,
                )

        # A.3 FINAL VALIDATION: clamp over-long ends, reject impossible or overlapping spans.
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
        start_s = final_span.start
        end_s = final_span.end

        # B. TITLE GENERATION
        title = "Clip Highlight"
        if llm and i in generated_gemini_titles and generated_gemini_titles[i]:
            title = generated_gemini_titles[i]
        elif llm and llm.is_cloud_llm and args.llm_titles:
            title = clean_title_final(description) or (" ".join(description.split()[:5]) + ".")
        elif llm:
            title = llm_transform_title(llm, description)
        else:
            title = " ".join(description.split()[:5]) + "."

        # C. SOCIAL MEDIA POSTS
        posts = {
            "monday": {"headline": title, "body": ""},
            "friday": {"headline": title, "body": ""},
        }
        if llm:
            print(f"   -> Generiere Social Media Posts für Clip {i}...")
            ctx_for_posts = collect_context_timed(subs, start_s, end_s - start_s + 10)
            posts = llm_generate_posts(llm, title, ctx_for_posts, next_sunday)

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
        print(f"   Clip {i} ({seconds_to_hms(start_s)}): {title}")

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
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    print("Fertig.")


if __name__ == "__main__":
    main()
