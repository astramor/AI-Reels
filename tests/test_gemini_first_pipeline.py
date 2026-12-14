import json
from datetime import timedelta
from types import SimpleNamespace

import pytest
import srt

import build_highlight_spans as spans_mod
import srt_summarizer_local as summ_mod
from core.schemas import (
    BatchReelContent,
    ClipCutResult,
    SermonBounds,
    WordReplacementList,
    with_schema_hint,
)
from domains.transcription.processor import SubtitleProcessor


def _make_subs(entries):
    return [
        srt.Subtitle(
            index=i + 1,
            start=timedelta(seconds=s),
            end=timedelta(seconds=e),
            content=txt,
        )
        for i, (s, e, txt) in enumerate(entries)
    ]


def test_collect_context_timed_includes_relative_offsets_and_anchor_marker():
    subs = _make_subs(
        [
            (10.0, 15.0, "Einleitung vor dem Anker."),
            (16.0, 22.0, "Hier steht die starke Pointe!"),
            (23.0, 30.0, "Und danach folgt noch ein Satz."),
        ]
    )
    ctx = spans_mod.collect_context_timed(
        subs, start_s=18.0, duration=20.0, pre_sec=10.0, show_relative=True
    )
    assert "-8s..-3s" in ctx
    assert "<<< ANKER >>>" in ctx
    assert "+5s..+12s" in ctx


def test_bidirectional_cutting_allows_punchline_at_clip_end():
    subs = _make_subs(
        [
            (100.0, 108.0, "Erster Vorbereitungssatz für die Geschichte."),
            (108.5, 117.0, "Zweiter Satz baut Spannung auf."),
            (117.5, 124.0, "Und genau das ist die starke Schluss-Pointe!"),
            (125.0, 134.0, "Vielen Dank, jetzt kommt die nächste Ansage."),
        ]
    )
    words = [
        {"word": "Erster", "start": 100.0, "end": 100.5},
        {"word": "Vorbereitungssatz.", "start": 107.0, "end": 108.0},
        {"word": "Zweiter", "start": 108.6, "end": 109.1},
        {"word": "Satz.", "start": 116.5, "end": 117.0},
        {"word": "Starke", "start": 117.6, "end": 118.2},
        {"word": "Schluss-Pointe!", "start": 123.0, "end": 124.0},
        {"word": "Vielen", "start": 125.2, "end": 125.8},
    ]

    class FakeCloudCutter:
        is_cloud_llm = True
        provider = "gemini"

        def chat_json(self, sys_p, user_p, **kwargs):
            return ClipCutResult(
                start="00:01:40.000",
                end="00:02:04.000",
                punchline_role="closing",
                reason="Baut vor dem Anker auf und endet sauber auf der Pointe.",
            ).model_dump_json()

    processor = SubtitleProcessor()
    start_s, end_s = spans_mod.cut_clip_bidirectionally(
        subs,
        words,
        processor,
        anchor_s=117.5,
        description="Starke Schluss-Pointe!",
        cutting_llm=FakeCloudCutter(),
        min_s=15.0,
        max_s=32.0,
        ideal_min_s=20.0,
        ideal_max_s=28.0,
        media_duration=200.0,
    )
    # Clip started BEFORE anchor (117.5s) and ended cleanly after punchline (~124s), excluding handover at 125s
    assert start_s < 110.0
    assert 123.5 <= end_s <= 125.0
    assert 15.0 <= (end_s - start_s) <= 32.0


def test_overlong_llm_end_uses_prosodic_sentence_end_under_max_instead_of_hard_clamp():
    subs = _make_subs(
        [
            (0.0, 12.0, "Erster Gedanke beginnt hier."),
            (12.5, 25.0, "Das ist das saubere erste Satzende!"),
            (26.0, 38.0, "Dieser zweite Gedanke zieht sich weit über das Limit hinaus"),
        ]
    )
    words = [
        {"word": "Erster", "start": 0.0, "end": 0.5},
        {"word": "hier.", "start": 11.5, "end": 12.0},
        {"word": "Das", "start": 12.6, "end": 13.0},
        {"word": "Satzende!", "start": 24.2, "end": 25.0},
        {"word": "Dieser", "start": 26.2, "end": 26.7},
        {"word": "Gedanke", "start": 31.5, "end": 32.5},
    ]

    class OverlongCutter:
        is_cloud_llm = True
        provider = "openrouter"

        def chat_json(self, sys_p, user_p, **kwargs):
            return ClipCutResult(
                start="00:00:00.000",
                end="00:00:45.000",  # exceeds max_s=32
                punchline_role="opening",
            ).model_dump_json()

    processor = SubtitleProcessor()
    start_s, end_s = spans_mod.cut_clip_bidirectionally(
        subs,
        words,
        processor,
        anchor_s=0.0,
        description="Erster Gedanke",
        cutting_llm=OverlongCutter(),
        min_s=15.0,
        max_s=32.0,
        ideal_min_s=20.0,
        ideal_max_s=28.0,
        media_duration=100.0,
    )
    # Must snap cleanly to sentence end at ~25.0s, NOT hard-clamp at 32.0s mid-sentence!
    assert 24.8 <= end_s <= 25.5


def test_batch_reel_content_injects_title_bounds_and_uses_full_clip_transcript():
    captured = {}

    class FakeBatchLLM:
        is_cloud_llm = True
        provider = "openrouter"

        def chat_json(self, sys_p, user_p, **kwargs):
            captured["sys_p"] = sys_p
            captured["user_p"] = user_p
            return BatchReelContent(
                reels=[
                    {
                        "id": 1,
                        "title": "Haltung trotz Gegenwind!",
                        "hook": "Nett sein eckt nicht an.",
                        "topic": "Mut zur Mission",
                        "reason": "Felix Nmecha Beispiel",
                        "monday_caption": {
                            "headline": "Steh zu deinen Werten",
                            "body": "Kurzer nahbarer Montagstext in Du-Form.",
                        },
                        "friday_caption": {
                            "headline": "Willkommen am Sonntag",
                            "body": "Herzliche Einladung zum Sonntag.",
                        },
                    }
                ]
            ).model_dump_json()

    cut_clips = [
        {
            "id": 1,
            "start": 100.0,
            "end": 124.0,
            "description": "Nett sein eckt nicht an.",
            "transcript": "Nett sein eckt nicht an, aber Mission schon. Felix Nmecha hat das erlebt.",
        }
    ]
    res = spans_mod.llm_generate_batch_reel_content(
        FakeBatchLLM(),
        cut_clips,
        summary="Predigt über Hoffnung und Mut.",
        next_sunday_info={"date": "Sonntag", "prediger": "", "thema": "", "specials": "", "has_real_data": False},
        title_min=3,
        title_max=5,
    )
    assert "3 und 5 Wörter" in captured["sys_p"]
    assert "Felix Nmecha" in captured["user_p"]
    # OpenRouter receives schema mirror in system prompt
    assert '"reels"' in captured["sys_p"]
    assert res[1]["title"] == "Haltung trotz Gegenwind!"
    assert res[1]["monday"]["headline"] == "Steh zu deinen Werten"


def test_with_schema_hint_mirrors_for_deepseek_and_stays_lean_for_gemini():
    gem = with_schema_hint("Base prompt", ClipCutResult, provider="gemini")
    ds = with_schema_hint("Base prompt", ClipCutResult, provider="openrouter")
    assert gem == "Base prompt"
    assert "punchline_role" in ds


def test_verify_sermon_bounds_strips_leading_announcements():
    items = []
    # 0..180s announcements, 180..900s actual sermon
    for s in range(0, 900, 10):
        txt = "Kollekte und Gemeindeinfos." if s < 180 else "Predigttext über Hoffnung und Ziel."
        sub = srt.Subtitle(
            index=s // 10 + 1,
            start=timedelta(seconds=s),
            end=timedelta(seconds=s + 9),
            content=txt,
        )
        items.append((sub, txt))

    class FakeBoundsLLM:
        is_cloud_llm = True
        provider = "gemini"

        def chat_json(self, sys_p, user_p, **kwargs):
            return SermonBounds(
                sermon_start="00:03:00.000",
                sermon_end="00:14:59.000",
                preacher_name="Dr. Friedrich Mayer",
                sermon_title="Dem Ziele zu",
                confidence=0.95,
                reason="Ansagen bis 03:00 ausgeschlossen.",
            ).model_dump_json()

    refined = summ_mod.verify_sermon_bounds_with_llm(items, FakeBoundsLLM(), min_minutes=10.0)
    assert refined is not None
    new_start, new_end, meta = refined
    assert new_start == pytest.approx(180.0)
    assert new_end == pytest.approx(899.0)
    assert meta.preacher_name == "Dr. Friedrich Mayer"


def test_apply_word_replacements_supports_1to1_merge_split_and_monotonicity():
    words = [
        {"word": "Im", "start": 1.0, "end": 1.2},
        {"word": "Philippa", "start": 1.3, "end": 1.7},
        {"word": "Brief", "start": 1.75, "end": 2.1},
        {"word": "sagte", "start": 2.2, "end": 2.5},
        {"word": "FelixNetscher", "start": 2.6, "end": 3.6},
        {"word": "über", "start": 3.7, "end": 3.9},
        {"word": "Katzen.", "start": 4.0, "end": 4.5},
    ]
    replacements = [
        {"start_idx": 1, "end_idx": 2, "replacement": "Philipperbrief"},  # Merge 2 -> 1
        {"start_idx": 4, "end_idx": 4, "replacement": "Felix Nmecha"},   # Split 1 -> 2
        {"start_idx": 6, "end_idx": 6, "replacement": "Kerzen."},        # 1:1
        {"start_idx": 2, "end_idx": 3, "replacement": "Overlapping"},    # Overlap -> ignored
        {"start_idx": 99, "end_idx": 100, "replacement": "OutOfBounds"}, # OOB -> ignored
    ]
    fixed = SubtitleProcessor.apply_word_replacements(words, replacements)
    assert [w["word"] for w in fixed] == [
        "Im",
        "Philipperbrief",
        "sagte",
        "Felix",
        "Nmecha",
        "über",
        "Kerzen.",
    ]
    # Merge keeps [first.start, last.end]
    assert fixed[1]["start"] == pytest.approx(1.3)
    assert fixed[1]["end"] == pytest.approx(2.1)
    # Split distributes [2.6, 3.6] monotonically
    assert fixed[3]["start"] == pytest.approx(2.6)
    assert fixed[4]["end"] == pytest.approx(3.6)
    assert fixed[3]["end"] == pytest.approx(fixed[4]["start"])
    assert fixed[3]["start"] < fixed[3]["end"] < fixed[4]["end"]
    # 1:1 preserves exact timestamps
    assert fixed[6]["start"] == pytest.approx(4.0)
    assert fixed[6]["end"] == pytest.approx(4.5)
    # Global monotonicity check
    for a, b in zip(fixed, fixed[1:]):
        assert a["start"] <= a["end"]
        assert a["start"] <= b["start"]


def test_correct_clip_windows_in_json_writes_non_destructive_copy(tmp_path):
    raw_json = tmp_path / "raw_whisper.json"
    out_json = tmp_path / "transcription_corrected.json"
    raw_payload = {
        "segments": [
            {
                "start": 10.0,
                "end": 13.0,
                "text": "Felix Netscher spielt.",
                "words": [
                    {"word": "Felix", "start": 10.0, "end": 10.5},
                    {"word": "Netscher", "start": 10.6, "end": 11.4},
                    {"word": "spielt.", "start": 11.5, "end": 12.2},
                ],
            }
        ]
    }
    raw_json.write_text(json.dumps(raw_payload), encoding="utf-8")

    class FakeSpellingLLM:
        is_cloud_llm = True
        provider = "gemini"

        def chat_json(self, sys_p, user_p, **kwargs):
            return WordReplacementList(
                replacements=[{"start_idx": 1, "end_idx": 1, "replacement": "Nmecha"}]
            ).model_dump_json()

    processor = SubtitleProcessor()
    updated_words, saved = processor.correct_clip_windows_in_json(
        raw_json, [(10.0, 12.5)], FakeSpellingLLM(), out_json, summary="Predigt"
    )
    assert saved == out_json
    assert out_json.exists()
    assert [w["word"] for w in updated_words] == ["Felix", "Nmecha", "spielt."]
    # Raw WhisperX cache file must remain completely untouched
    assert "Netscher" in raw_json.read_text(encoding="utf-8")
    assert "Nmecha" in out_json.read_text(encoding="utf-8")


def test_get_next_sunday_info_marks_missing_church_yaml_without_fake_placeholders(tmp_path):
    info = spans_mod.get_next_sunday_info(tmp_path / "nonexistent.md")
    assert info["has_real_data"] is False
    assert info["prediger"] == ""


def test_build_highlight_candidates_keeps_short_punchy_hooks():
    subs = _make_subs(
        [
            (10.0, 12.0, "Das ändert alles!"),
            (12.5, 15.0, "Gott rechnet völlig anders."),
            (15.5, 17.0, "   "),
        ]
    )
    items = [(sub, sub.content) for sub in subs]
    cands = summ_mod.build_highlight_candidates(items)
    assert len(cands) == 2
    assert cands[0]["text"] == "Das ändert alles!"
    assert cands[1]["text"] == "Gott rechnet völlig anders."


def test_sanitize_highlights_strips_markdown_category_topic_prefix():
    subs = _make_subs([(72.15, 76.0, "Wer immer nur funktioniert verliert sein Herz.")])
    items = [(sub, sub.content) for sub in subs]
    raw = "- [00:01:12.150] **these | Leistungsdruck**: Wer immer nur funktioniert verliert sein Herz."
    cleaned = summ_mod.sanitize_highlights(raw, items)
    assert len(cleaned) == 1
    assert cleaned[0]["start"] == pytest.approx(72.15)
    assert "**these" not in cleaned[0]["text"]
    assert cleaned[0]["text"] == "Wer immer nur funktioniert verliert sein Herz."


def test_bidirectional_cutting_rejects_fabricated_timestamp_and_uses_real_sentence_end():
    subs = _make_subs(
        [
            (10.0, 18.0, "Erster Satz beginnt die Story."),
            (18.5, 31.0, "Zweiter Satz bringt die klare Pointe!"),
            (32.0, 46.0, "Dritter Satz geht noch weiter"),
        ]
    )

    class HallucinatingCutter:
        is_cloud_llm = True
        provider = "gemini"

        def chat_json(self, sys_p, user_p, **kwargs):
            # 00:00:36.000 existiert als Cue-Grenze nicht (mitten im Cue 32..46)
            return ClipCutResult(
                start="00:00:10.000",
                end="00:00:36.000",
                punchline_role="closing",
            ).model_dump_json()

    processor = SubtitleProcessor()
    start_s, end_s = spans_mod.cut_clip_bidirectionally(
        subs,
        words=[],
        processor=processor,
        anchor_s=10.0,
        description="Erster Satz",
        cutting_llm=HallucinatingCutter(),
        min_s=15.0,
        max_s=32.0,
        ideal_min_s=20.0,
        ideal_max_s=28.0,
        media_duration=100.0,
    )
    assert start_s == pytest.approx(10.0)
    # Muss auf echtes Satzende bei 31.0s fallen, nicht auf halluzinierte 36.0s
    assert end_s == pytest.approx(31.0)


def test_parse_highlights_json_deduplicates_title_reason_and_keeps_metadata(tmp_path):
    hl_path = tmp_path / "highlights.json"
    hl_path.write_text(
        json.dumps(
            {
                "highlights": [
                    {
                        "title": "Gleicher Satz.",
                        "start": 42.5,
                        "end": 65.0,
                        "reason": "Gleicher Satz.",
                        "category": "these",
                        "topic": "Mut",
                        "confidence": 0.92,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    entries = spans_mod.parse_highlights_json(hl_path)
    assert len(entries) == 1
    assert entries[0]["text"] == "Gleicher Satz."
    assert entries[0]["category"] == "these"
    assert entries[0]["topic"] == "Mut"
    assert entries[0]["confidence"] == pytest.approx(0.92)


def test_cut_clips_batch_cuts_multiple_clips_in_one_call_and_validates_cues():
    from core.schemas import BatchClipCutResult

    subs = _make_subs(
        [
            (10.0, 18.0, "Clip eins startet."),
            (18.5, 32.0, "Clip eins Pointe!"),
            (100.0, 110.0, "Clip zwei startet."),
            (110.5, 124.0, "Clip zwei Pointe!"),
        ]
    )
    calls = []

    class FakeBatchCutter:
        is_cloud_llm = True
        provider = "openrouter"

        def chat_json(self, sys_p, user_p, **kwargs):
            calls.append(user_p)
            return BatchClipCutResult(
                cuts=[
                    {"id": 1, "start": "00:00:10.000", "end": "00:00:32.000", "punchline_role": "closing"},
                    {"id": 2, "start": "00:01:40.000", "end": "00:02:04.000", "punchline_role": "closing"},
                ]
            ).model_dump_json()

    cands = [
        {"id": 1, "sec": 10.0, "text": "Clip eins"},
        {"id": 2, "sec": 100.0, "text": "Clip zwei"},
    ]
    cuts = spans_mod.cut_clips_batch(
        subs,
        cands,
        FakeBatchCutter(),
        min_s=15.0,
        max_s=32.0,
        ideal_min_s=20.0,
        ideal_max_s=28.0,
    )
    assert len(calls) == 1
    assert cuts[1] == (pytest.approx(10.0), pytest.approx(32.0))
    assert cuts[2] == (pytest.approx(100.0), pytest.approx(124.0))

    # Mit precomputed_cut darf cut_clip_bidirectionally keinen weiteren LLM-Call absetzen
    class FailIfCalledLLM:
        is_cloud_llm = True
        provider = "openrouter"

        def chat_json(self, *a, **kw):
            raise AssertionError("Einzel-LLM-Call darf bei gültigem precomputed_cut nicht laufen")

    s_out, e_out = spans_mod.cut_clip_bidirectionally(
        subs,
        words=[],
        processor=SubtitleProcessor(),
        anchor_s=10.0,
        description="Clip eins",
        cutting_llm=FailIfCalledLLM(),
        min_s=15.0,
        max_s=32.0,
        ideal_min_s=20.0,
        ideal_max_s=28.0,
        media_duration=200.0,
        precomputed_cut=cuts[1],
    )
    assert (s_out, e_out) == (pytest.approx(10.0), pytest.approx(32.0))
