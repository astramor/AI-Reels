#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import math
import pathlib
import re
from typing import List, Tuple, Generator, Optional

import srt
from loguru import logger
from pydantic import ValidationError
from core.prompts import (
    JSON_HIGHLIGHT_SYSTEM_PROMPT,
    JSON_HIGHLIGHT_USER_PROMPT,
    JSON_HIGHLIGHT_REDUCE_SYSTEM_PROMPT,
    JSON_HIGHLIGHT_REDUCE_USER_PROMPT,
    GEMINI_PROMPT_CHUNK,
    GEMINI_PROMPT_MERGE,
    OLLAMA_PROMPT_CHUNK,
    OLLAMA_PROMPT_MERGE,
)
from core.llm_client import UnifiedLLM
from core.time_utils import parse_time_to_seconds
from domains.transcription.processor import (
    chunk_transcript_lines,
    detect_sermon_window,
    filter_sermon_items,
)
from domains.llm.errors import LLMApiError, LLMInvalidJsonError
from domains.highlights.errors import (
    HighlightValidationError,
    EmptyTranscriptError,
    NoValidHighlightsError,
)
from domains.highlights.models import HighlightPayload, HighlightItem


_SERMON_TIME_RE = re.compile(r"\d+(?:\.\d+)?(?::\d+(?:\.\d+)?){0,2}")


def _parse_sermon_boundary(value: str, label: str) -> float:
    text = str(value).strip()
    if not _SERMON_TIME_RE.fullmatch(text):
        raise ValueError(f"Ungültige {label}: {value!r}")
    parsed = parse_time_to_seconds(text)
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"Ungültige {label}: {value!r}")
    return parsed


def _overlaps(a: HighlightItem, b: HighlightItem) -> bool:
    return a.start < b.end and b.start < a.end


def _select_balanced_candidates(candidates: List[dict], limit: int = 25) -> List[dict]:
    """Deduplicate Stage-1 candidates and sample evenly across the sermon when > limit."""
    deduped: List[dict] = []
    seen_starts = set()
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        try:
            validated = HighlightItem.model_validate(cand)
        except ValidationError:
            continue
        key = round(validated.start, 1)
        if key in seen_starts:
            continue
        seen_starts.add(key)
        deduped.append(validated.model_dump())

    deduped.sort(key=lambda item: float(item["start"]))
    if len(deduped) <= limit:
        return deduped

    # Evenly sample across the full sermon timeline instead of truncating the ending.
    indices = [round(i * (len(deduped) - 1) / (limit - 1)) for i in range(limit)]
    selected = []
    used = set()
    for idx in indices:
        if idx not in used:
            used.add(idx)
            selected.append(deduped[idx])
    return selected


class SermonSummarizer:
    """
    Klasse zur Zusammenfassung von Videos und Extraktion von Highlights mittels LLMs.
    Unterstützt Ollama, Gemini und OpenAI-kompatible Provider (OpenRouter, llama-server usw.).
    Nutzt ein robustes Zwei-Stufen-Verfahren (Scouting & Curation).
    """

    def __init__(self, settings):
        self.settings = settings
        self.provider = settings.llm_provider.lower()

        config = {
            "llm_provider": self.provider,
            "llm_model": settings.llm_model,
            "gemini_model": settings.gemini_model,
            "openrouter_model": settings.openrouter_model,
            "openai_model": settings.openai_model,
            "ollama_model": settings.ollama_model,
            "llama_server_model": settings.llama_server_model,
            "gemini_api_key": settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else "",
            "openai_api_key": settings.openai_api_key,
            "openai_base_url": settings.openai_base_url,
            "openrouter_api_key": settings.openrouter_api_key.get_secret_value() if settings.openrouter_api_key else "",
            "openrouter_base_url": settings.openrouter_base_url,
            "openrouter_json_mode": settings.openrouter_json_mode,
        }
        self.llm = UnifiedLLM(config)
        self.provider = self.llm.provider
        self.is_gemini = self.llm.is_gemini
        self.is_openai = self.llm.is_openai
        self.model_name = self.llm.gemini_model if self.llm.is_gemini else self.llm.model
        logger.info(f"LLM Mode: {self.llm.provider} / {self.model_name}")



    def extract_json_from_llm_response(self, raw_text: str) -> dict:
        """Extrahiert JSON aus potenziell unsauberem LLM-Output."""
        if not raw_text:
            raise LLMInvalidJsonError("LLM-Ausgabe war leer.")
            
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError:
            pass

        match = re.search(r"```(?:json)?(.*?)```", raw_text, re.DOTALL | re.IGNORECASE)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except json.JSONDecodeError:
                pass

        start_idx = raw_text.find("{")
        end_idx = raw_text.rfind("}")
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            try:
                return json.loads(raw_text[start_idx:end_idx+1])
            except json.JSONDecodeError as e:
                raise LLMInvalidJsonError(f"Konnte JSON aus Fallback nicht parsen: {e}")
                
        raise LLMInvalidJsonError("Kein JSON-Objekt gefunden.")

    def chat_json(self, sys_p: str, user_p: str, temp: float = 0.2) -> str:
        """Sendet einen Request an das LLM mit Anweisung für JSON-Ausgabe."""
        try:
            raw = self.llm.chat_json(sys_p, user_p, temp=temp)
        except ValueError as exc:
            raise LLMInvalidJsonError(str(exc)) from exc
        if not raw:
            raise LLMApiError("LLM-Ausgabe war leer.")
        return raw

    def chat(self, sys_p: str, user_p: str, temp: float = 0.1) -> str:
        """Klassischer Text-Chat (für Summary)."""
        return self.llm.chat(sys_p, user_p, temp=temp)



    def unload(self):
        self.llm.unload()

    def _srt_items(self, srt_path: pathlib.Path) -> Generator[Tuple[srt.Subtitle, str], None, None]:
        for it in srt.parse(srt_path.read_text(encoding="utf-8")):
            yield it, re.sub(r"\s+", " ", it.content.replace("\n", " ").strip())

    def validate_highlight_payload(self, payload: dict) -> HighlightPayload:
        try:
            return HighlightPayload.model_validate(payload)
        except ValidationError as e:
            raise HighlightValidationError(f"JSON erfüllt nicht das Pydantic Schema: {e}")

    def process(
        self,
        srt_path_str: str,
        out_dir_str: str,
        max_highlights: int = 8,
        sermon_start: Optional[str] = None,
        sermon_end: Optional[str] = None,
        export_sermon_srt: Optional[str] = None,
        force_rebuild: bool = False,
        auto_sermon: bool = False,
        min_sermon_minutes: float = 10.0,
    ):
        if (
            not isinstance(max_highlights, int)
            or isinstance(max_highlights, bool)
            or max_highlights <= 0
        ):
            raise ValueError("max_highlights muss eine positive Ganzzahl sein")

        srt_path = pathlib.Path(srt_path_str)
        out_dir = pathlib.Path(out_dir_str)
        out_dir.mkdir(parents=True, exist_ok=True)

        items_all = list(self._srt_items(srt_path))
        if not items_all:
            raise EmptyTranscriptError("Das SRT-Transkript ist leer.")

        t0 = items_all[0][0].start.total_seconds()
        t1 = items_all[-1][0].end.total_seconds()
        if auto_sermon and not sermon_start and not sermon_end:
            detected = detect_sermon_window(items_all, min_minutes=min_sermon_minutes)
            if detected is not None:
                t0, t1 = detected
                logger.info(f"🎯 Auto-Sermon erkannt: {t0:.2f}s -> {t1:.2f}s")
        if sermon_start:
            t0 = _parse_sermon_boundary(sermon_start, "sermon_start")
        if sermon_end:
            t1 = _parse_sermon_boundary(sermon_end, "sermon_end")
        if t1 <= t0:
            raise ValueError(
                f"Ungültiges Predigt-Fenster: start={t0:.2f}s, end={t1:.2f}s"
            )

        items = filter_sermon_items(items_all, t0, t1)
        if not items:
            raise EmptyTranscriptError(
                "Keine Untertitel im angegebenen Predigt-Fenster."
            )

        if export_sermon_srt:
            export_path = pathlib.Path(export_sermon_srt)
            export_path.parent.mkdir(parents=True, exist_ok=True)
            export_path.write_text(
                srt.compose([it for it, _txt in items]), encoding="utf-8"
            )
            logger.info(f"Predigt-SRT exportiert: {export_path}")

        transcript_lines = [
            f"[{it.start.total_seconds():.2f}s] {txt}" for it, txt in items
        ]
        transcript_for_json = "\n".join(transcript_lines)
        (out_dir / "transcript_predigt.txt").write_text(
            transcript_for_json, encoding="utf-8"
        )

        # 1. Summary erstellen (mit Checkpoint-Resume, zeilensauberes Chunking)
        if self.llm.is_cloud_llm:
            prompt_chunk = GEMINI_PROMPT_CHUNK
            prompt_merge = GEMINI_PROMPT_MERGE
            c_size = 40000
        else:
            prompt_chunk = OLLAMA_PROMPT_CHUNK
            prompt_merge = OLLAMA_PROMPT_MERGE
            c_size = 6000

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
            for c in chunks:
                parts.append(
                    self.chat(
                        "Du bist Redakteur.",
                        prompt_chunk.format(chunk=c),
                        temp=0.1,
                    )
                )

            if len(parts) == 1:
                full_sum = parts[0]
            else:
                full_sum = self.chat(
                    "Du bist Redakteur.",
                    prompt_merge.format(parts="\n".join(parts)),
                    temp=0.1,
                )
            summary_path.write_text(full_sum, encoding="utf-8")

        # 2. Highlights Scouting (Stage 1: Candidates via überlappendem Chunking)
        stage1_path = out_dir / "highlights_stage1_parsed.json"
        longlist_candidates = None
        if not force_rebuild and stage1_path.exists():
            try:
                cached = json.loads(stage1_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and isinstance(cached.get("highlights"), list):
                    longlist_candidates = cached["highlights"]
                    logger.info(
                        f"--- Stage 1 Kandidaten aus Checkpoint geladen ({len(longlist_candidates)}) ---"
                    )
            except Exception as e:
                logger.warning(f"Stage-1-Checkpoint ungültig, starte neu: {e}")

        if longlist_candidates is None:
            logger.info("--- Highlights Scouting (Stage 1: Candidates) ---")
            longlist_candidates = []

            overlap_chars = min(1200, max(0, c_size // 5))
            scout_chunks = chunk_transcript_lines(
                transcript_lines, max_chars=c_size, overlap_chars=overlap_chars
            )

            for i, chunk in enumerate(scout_chunks):
                logger.info(f"Scout Chunk {i + 1}/{len(scout_chunks)}...")
                user_msg = JSON_HIGHLIGHT_USER_PROMPT.format(transcript=chunk)
                try:
                    raw_res = self.chat_json(
                        JSON_HIGHLIGHT_SYSTEM_PROMPT, user_msg, temp=0.3
                    )
                    parsed = self.extract_json_from_llm_response(raw_res)
                    longlist_candidates.extend(parsed.get("highlights", []))
                except Exception as e:
                    logger.warning(f"Fehler in Scout Chunk {i+1}: {e}")

            stage1_path.write_text(
                json.dumps(
                    {"highlights": longlist_candidates},
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        # 3. Highlights Selection (Stage 2: Curation)
        logger.info("--- Highlights Selection (Stage 2: Curation) ---")
        try:
            stage2_candidates = _select_balanced_candidates(
                longlist_candidates, limit=25
            )
            reduce_user_msg = JSON_HIGHLIGHT_REDUCE_USER_PROMPT.format(
                summary=full_sum,
                candidates=json.dumps(
                    {"highlights": stage2_candidates},
                    indent=2,
                    ensure_ascii=False,
                ),
            )

            logger.info("Wähle die besten 5-6 Clips für Social Media aus...")
            raw_response_s2 = self.chat_json(
                JSON_HIGHLIGHT_REDUCE_SYSTEM_PROMPT, reduce_user_msg, temp=0.1
            )
            (out_dir / "highlights_raw_llm.txt").write_text(
                raw_response_s2, encoding="utf-8"
            )

            parsed_json = self.extract_json_from_llm_response(raw_response_s2)
            (out_dir / "highlights_parsed.json").write_text(
                json.dumps(parsed_json, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            validated_payload = self.validate_highlight_payload(parsed_json)

            # Falls zu wenige Ergebnisse, füllen wir validierte Kandidaten auf.
            target_highlights = max_highlights
            if (
                len(validated_payload.highlights) < target_highlights
                and longlist_candidates
            ):
                logger.warning(
                    "Zu wenige Highlights kuratiert. Fülle aus Kandidaten-Pool auf..."
                )
                existing_starts = [h.start for h in validated_payload.highlights]
                for cand in longlist_candidates:
                    if len(validated_payload.highlights) >= target_highlights:
                        break
                    try:
                        candidate_model = HighlightItem.model_validate(cand)
                    except ValidationError as e:
                        logger.warning(f"Kandidat konnte nicht validiert werden: {e}")
                        continue
                    if candidate_model.start in existing_starts:
                        continue
                    if candidate_model.finalized:
                        conflict = next(
                            (
                                h
                                for h in validated_payload.highlights
                                if h.finalized and _overlaps(candidate_model, h)
                            ),
                            None,
                        )
                        if conflict:
                            logger.warning(
                                f"Fallback-Kandidat '{candidate_model.title}' "
                                f"überschneidet finalisierten Span '{conflict.title}'; "
                                "übersprungen."
                            )
                            continue
                    validated_payload.highlights.append(candidate_model)
                    existing_starts.append(candidate_model.start)

                try:
                    validated_payload = HighlightPayload.model_validate(
                        validated_payload.model_dump()
                    )
                except ValidationError as e:
                    raise HighlightValidationError(
                        f"Fallback-Merge erfüllt nicht das Pydantic Schema: {e}"
                    )

            validated_payload.highlights = validated_payload.highlights[:max_highlights]

            final_json_path = out_dir / "highlights.json"
            final_json_path.write_text(
                validated_payload.model_dump_json(indent=2), encoding="utf-8"
            )
            logger.success(
                f"Erfolgreich {len(validated_payload.highlights)} Top-Highlights kuratiert."
            )

        except (LLMApiError, LLMInvalidJsonError, HighlightValidationError) as e:
            logger.error(f"Fehler bei der Kuratierung: {e}")
            raise NoValidHighlightsError(f"Abbruch: {e}")

        return {
            "summary_path": out_dir / "summary.md",
            "highlights_path": final_json_path,
        }
