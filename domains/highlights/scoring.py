#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Candidate scoring and sector-balanced selection for highlight reels."""

import json
from typing import Any, Dict, List, Optional

from loguru import logger

from core.prompts import SCORE_SYSTEM_PROMPT, SCORE_USER_PROMPT
from core.schemas import CandidateScoreList, invoke_structured_json
from core.time_utils import seconds_to_hms_ms


def _position_label(sec: float, total_duration: float) -> str:
    if total_duration <= 0:
        return "unknown"
    ratio = sec / total_duration
    if ratio < 1 / 3:
        return "Anfang"
    if ratio < 2 / 3:
        return "Hauptteil"
    return "Schluss"


def _step_llm(llm: Any, step_name: str) -> Any:
    if llm is None:
        return None
    if hasattr(llm, "for_step"):
        return llm.for_step(step_name)
    return llm


def score_candidates_with_llm(
    entries: List[Dict[str, Any]],
    total_duration: float,
    llm: Any,
    summary: str = "",
) -> Optional[Dict[int, int]]:
    """Score all candidates in one structured JSON batch request."""
    scoring_llm = _step_llm(llm, "scoring")
    if not scoring_llm or not entries:
        return None

    clips = []
    for i, entry in enumerate(entries, 1):
        clips.append(
            {
                "id": i,
                "start": seconds_to_hms_ms(entry["sec"]),
                "position": _position_label(entry["sec"], total_duration),
                "text": entry["text"],
            }
        )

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

        scores: Dict[int, int] = {}
        for item in parsed.scores:
            total = (
                item.hook_strength
                + item.standalone_clarity
                + item.emotional_or_practical_value
            )
            if item.duplicate_of_id is not None and item.duplicate_of_id != item.id:
                total = max(1, total - 12)
            scores[item.id] = total

        return scores or None
    except Exception as exc:
        logger.warning(f"⚠️ LLM-Scoring fehlgeschlagen: {exc}")
        return None


def _fallback_balance(
    entries: List[Dict[str, Any]],
    total_duration: float,
    target_count: int,
    min_gap_sec: float = 30,
) -> List[Dict[str, Any]]:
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
        for idx, entry in enumerate(entries):
            if idx in used_indices:
                continue
            if sector_start <= entry["sec"] < sector_end:
                candidates.append((idx, entry))

        chosen = None
        for idx, entry in candidates:
            if all(abs(entry["sec"] - s) >= min_gap_sec for s in selected_secs):
                chosen = (idx, entry)
                break

        if chosen is None:
            remaining = [
                (idx, entry)
                for idx, entry in enumerate(entries)
                if idx not in used_indices
            ]
            remaining.sort(key=lambda x: abs(x[1]["sec"] - sector_start))
            for idx, entry in remaining:
                if all(abs(entry["sec"] - s) >= min_gap_sec for s in selected_secs):
                    chosen = (idx, entry)
                    break

        if chosen is not None:
            idx, best = chosen
            selected.append(best)
            used_indices.add(idx)
            selected_secs.append(best["sec"])

    return sorted(selected, key=lambda x: x["sec"])


def balance_highlights_from_data(
    entries: List[Dict[str, Any]],
    total_duration: float,
    target_count: int,
    llm: Any = None,
    min_gap_sec: float = 30,
    summary: str = "",
) -> List[Dict[str, Any]]:
    """Select the strongest, temporally distributed highlights."""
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
        for idx, entry in enumerate(entries):
            if idx in used_indices:
                continue
            if not all(abs(entry["sec"] - s) >= min_gap_sec for s in selected_secs):
                continue
            base_score = float(scores.get(idx + 1, 0))
            sec_id = _sector_of(entry["sec"])
            eff_score = base_score + (
                diversity_bonus if sec_id not in covered_sectors else 0.0
            )
            eligible.append((eff_score, base_score, -entry["sec"], idx, entry, sec_id))

        if not eligible:
            break

        eligible.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        _, _, _, best_idx, best_entry, best_sector = eligible[0]
        selected.append(best_entry)
        used_indices.add(best_idx)
        selected_secs.append(best_entry["sec"])
        covered_sectors.add(best_sector)

    return sorted(selected, key=lambda x: x["sec"])
