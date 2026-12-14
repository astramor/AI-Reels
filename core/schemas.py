#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
core/schemas.py
---------------
Zentrale Pydantic-v2-Schemas für strukturierte LLM-Outputs (Gemini response_schema,
OpenRouter/DeepSeek strict json_schema und Ollama JSON-Format).
"""

import json
from typing import Any, List, Literal, Optional, Type, TypeVar

from pydantic import BaseModel, Field

TModel = TypeVar("TModel", bound=BaseModel)


class SermonBounds(BaseModel):
    sermon_start: str = Field(..., description="Exakter Start-Zeitstempel der eigentlichen Predigt (HH:MM:SS.mmm)")
    sermon_end: str = Field(..., description="Exakter End-Zeitstempel der eigentlichen Predigt (HH:MM:SS.mmm)")
    preacher_name: Optional[str] = Field(None, description="Name des Predigers, falls im Transkript genannt")
    sermon_title: Optional[str] = Field(None, description="Thema oder Titel der Predigt, falls genannt")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    reason: str = Field(default="", description="Kurze Begründung für Start- und Endgrenze")


class ScoutCandidate(BaseModel):
    start: str = Field(..., description="Exakter Zeitstempel der Anker-Zeile aus dem Transkript (HH:MM:SS.mmm)")
    end: Optional[str] = Field(None, description="Optionaler End-Zeitstempel der Aussage (HH:MM:SS.mmm)")
    category: Literal[
        "these",
        "story",
        "perspektivwechsel",
        "humor_ehrlichkeit",
        "kernimpuls",
    ] = Field(default="kernimpuls", description="Inhaltliche Kategorie für Vielfalt")
    topic: str = Field(..., description="Kurzes Unterthema (2-5 Wörter) zur Duplikat-Erkennung")
    hook_quote: str = Field(..., description="Prägnantes Zitat aus dem Transkript ohne einleitende Füllwörter")
    reason: str = Field(..., description="Warum dieser Moment als Kurz-Reel stark wirkt")
    standalone_score: int = Field(default=7, ge=1, le=10)


class ScoutCandidateList(BaseModel):
    candidates: List[ScoutCandidate] = Field(default_factory=list)


class ReducedHighlight(BaseModel):
    start: str = Field(..., description="Exakter Zeitstempel aus den Kandidaten (HH:MM:SS.mmm)")
    end: Optional[str] = Field(None, description="Optionaler End-Zeitstempel (HH:MM:SS.mmm)")
    category: str = Field(default="kernimpuls")
    topic: str = Field(default="")
    hook_quote: str = Field(..., description="Zitat/Hook des Highlights")
    reason: str = Field(default="", description="Warum ausgewählt")
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)


class ReducedSelection(BaseModel):
    highlights: List[ReducedHighlight] = Field(default_factory=list)


class CandidateScoreItem(BaseModel):
    id: int = Field(..., ge=1)
    hook_strength: int = Field(..., ge=1, le=10)
    standalone_clarity: int = Field(..., ge=1, le=10)
    emotional_or_practical_value: int = Field(..., ge=1, le=10)
    duplicate_of_id: Optional[int] = Field(
        None,
        description="ID eines besseren Kandidaten, falls dieser Kandidat inhaltlich dasselbe Thema wiederholt",
    )


class CandidateScoreList(BaseModel):
    scores: List[CandidateScoreItem] = Field(default_factory=list)


class ClipCutResult(BaseModel):
    start: str = Field(..., description="Exakter Start-Zeitstempel aus dem Kontext (HH:MM:SS.mmm)")
    end: str = Field(..., description="Exakter End-Zeitstempel aus dem Kontext (HH:MM:SS.mmm)")
    punchline_role: Literal["opening", "middle", "closing"] = Field(
        default="closing",
        description="Position der Haupt-Pointe im geschnittenen Clip",
    )
    reason: str = Field(default="", description="Kurze Begründung der Schnittgrenzen")


class BatchClipCutItem(BaseModel):
    id: int = Field(..., ge=1)
    start: str = Field(..., description="Exakter Start-Zeitstempel aus dem Kontext (HH:MM:SS.mmm)")
    end: str = Field(..., description="Exakter End-Zeitstempel aus dem Kontext (HH:MM:SS.mmm)")
    punchline_role: Literal["opening", "middle", "closing"] = Field(default="closing")
    reason: str = Field(default="")


class BatchClipCutResult(BaseModel):
    cuts: List[BatchClipCutItem] = Field(default_factory=list)


class SocialPost(BaseModel):
    headline: str = Field(..., description="Kurze, starke Headline ohne eckige Klammern")
    body: str = Field(..., description="Fließender Post-Text inkl. Abschluss/Hashtags")


class ReelContentItem(BaseModel):
    id: int = Field(..., ge=1)
    title: str = Field(..., description="Kurzer Visual Hook / Reel-Titel")
    hook: str = Field(default="", description="Stärkster Einstiegssatz des Clips")
    topic: str = Field(default="", description="Kernthema des Clips")
    reason: str = Field(default="", description="Warum der Titel zum Clip passt")
    monday_caption: SocialPost
    friday_caption: SocialPost


class BatchReelContent(BaseModel):
    reels: List[ReelContentItem] = Field(default_factory=list)


class WordReplacement(BaseModel):
    start_idx: int = Field(..., ge=0, description="Erster zu ersetzender Token-Index (inklusiv)")
    end_idx: int = Field(..., ge=0, description="Letzter zu ersetzender Token-Index (inklusiv)")
    replacement: str = Field(..., description="Korrigierter Text für den Token-Bereich")


class WordReplacementList(BaseModel):
    replacements: List[WordReplacement] = Field(default_factory=list)


def with_schema_hint(
    sys_prompt: str,
    schema_cls: Type[BaseModel],
    provider: str = "",
) -> str:
    """Mirror the compact JSON schema into the system prompt for non-Gemini providers.

    Gemini enforces ``response_schema`` server-side; OpenRouter/DeepSeek or local
    fallbacks benefit from seeing the exact JSON keys inside the system prompt.
    """
    norm_provider = str(provider or "").strip().lower()
    if norm_provider in ("gemini", "gemini-api"):
        return sys_prompt
    compact_schema = json.dumps(
        schema_cls.model_json_schema(), ensure_ascii=False, separators=(",", ":")
    )
    return (
        f"{sys_prompt}\n\n"
        "ANTWORTE AUSSCHLIESSLICH MIT GÜLTIGEM JSON GEMÄSS DIESEM SCHEMA "
        "(KEIN Markdown, KEINE Erklärungen):\n"
        f"{compact_schema}"
    )


def invoke_structured_json(
    llm: Any,
    sys_p: str,
    user_p: str,
    schema_cls: Type[TModel],
    *,
    temp: float = 0.2,
    max_tokens: Optional[int] = None,
    step_name: Optional[str] = None,
) -> Optional[TModel]:
    """Call ``llm.chat_json`` with schema support and validate into ``schema_cls``.

    Gracefully handles lightweight test mocks whose ``chat_json`` signature only
    accepts ``(sys_p, user_p, temp=...)``.
    """
    if llm is None or not hasattr(llm, "chat_json"):
        return None

    provider = str(getattr(llm, "provider", "") or "")
    effective_sys = with_schema_hint(sys_p, schema_cls, provider)

    thinking_budget = None
    if step_name and hasattr(llm, "thinking_budget_for_step"):
        thinking_budget = llm.thinking_budget_for_step(step_name)

    kwargs: dict[str, Any] = {"temp": temp, "json_schema": schema_cls}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if thinking_budget is not None:
        kwargs["thinking_budget"] = thinking_budget

    try:
        raw = llm.chat_json(effective_sys, user_p, **kwargs)
    except TypeError:
        try:
            raw = llm.chat_json(effective_sys, user_p, temp=temp, json_schema=schema_cls)
        except TypeError:
            raw = llm.chat_json(effective_sys, user_p, temp=temp)

    if not raw:
        return None

    data = json.loads(raw) if isinstance(raw, str) else raw
    return schema_cls.model_validate(data)
