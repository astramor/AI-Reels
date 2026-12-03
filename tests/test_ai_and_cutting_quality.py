from types import SimpleNamespace

import pytest

import core.llm_client as llm_client
from build_highlight_spans import (
    _ends_with_real_sentence,
    extract_timestamp_from_llm_response,
)
from core.llm_client import UnifiedLLM
from domains.llm.summarizer import _select_balanced_candidates
from domains.transcription.processor import SubtitleProcessor, chunk_transcript_lines


def test_chunk_transcript_lines_never_splits_mid_line_and_overlaps():
    lines = [f"[{i * 10:06.2f}s] Satz Nummer {i} mit klarer Botschaft." for i in range(12)]
    chunks = chunk_transcript_lines(lines, max_chars=180, overlap_chars=60)

    assert len(chunks) >= 3
    for chunk in chunks:
        for line in chunk.splitlines():
            assert line in lines

    # Adjacent chunks share at least one overlapping boundary line
    for prev, nxt in zip(chunks, chunks[1:]):
        prev_lines = prev.splitlines()
        nxt_lines = nxt.splitlines()
        assert prev_lines[-1] in nxt_lines


def test_select_balanced_candidates_preserves_sermon_ending_and_filters_invalid():
    candidates = [
        {"title": "Invalid", "start": "bad", "end": 10.0, "reason": "x"},
    ]
    for i in range(40):
        candidates.append(
            {
                "title": f"Clip {i}",
                "start": float(i * 90),
                "end": float(i * 90 + 35),
                "reason": "Good",
                "confidence": 0.8,
            }
        )
    # Add duplicate start
    candidates.append(
        {
            "title": "Duplicate",
            "start": 0.0,
            "end": 35.0,
            "reason": "Dup",
            "confidence": 0.9,
        }
    )

    selected = _select_balanced_candidates(candidates, limit=25)
    assert len(selected) == 25
    assert selected[0]["start"] == 0.0
    assert selected[-1]["start"] == float(39 * 90)


def test_unified_llm_passes_json_schema_to_ollama_and_openai(monkeypatch):
    schema = {
        "type": "object",
        "properties": {"highlights": {"type": "array"}},
        "required": ["highlights"],
    }

    ollama_calls = []

    class FakeOllama:
        def __init__(self, host, timeout=None):
            pass

        def chat(self, **kwargs):
            ollama_calls.append(kwargs)
            return {"message": {"content": '{"highlights": []}'}}

    monkeypatch.setattr(llm_client, "OllamaClient", FakeOllama)
    ollama_llm = UnifiedLLM({"llm_provider": "ollama", "ollama_model": "qwen2.5:14b"})
    assert ollama_llm.chat_json("sys", "usr", json_schema=schema) == '{"highlights": []}'
    assert ollama_calls[0]["format"] == schema

    openai_calls = []

    class FakeOpenAI:
        def __init__(self, base_url, api_key, timeout=None):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self.create)
            )

        def create(self, **kwargs):
            openai_calls.append(kwargs)
            if kwargs.get("response_format", {}).get("type") == "json_schema":
                raise RuntimeError("Unsupported response_format json_schema")
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='{"highlights": []}')
                    )
                ]
            )

    monkeypatch.setattr(llm_client, "OpenAI", FakeOpenAI)
    openai_llm = UnifiedLLM(
        {"llm_provider": "openai", "openai_api_key": "fake-key", "openai_model": "gpt"}
    )
    assert openai_llm.chat_json("sys", "usr", json_schema=schema) == '{"highlights": []}'
    assert openai_calls[0]["response_format"]["type"] == "json_schema"
    assert openai_calls[1]["response_format"] == {"type": "json_object"}


def test_extract_timestamp_from_llm_response_handles_brackets_and_prose():
    assert extract_timestamp_from_llm_response("[00:14:22]") == pytest.approx(862.0)
    assert extract_timestamp_from_llm_response("Ende: 00:14:22.500") == pytest.approx(862.5)
    assert extract_timestamp_from_llm_response("14:22") == pytest.approx(862.0)
    assert extract_timestamp_from_llm_response("kein zeitstempel") is None


def test_ends_with_real_sentence_rejects_abbreviations_and_mid_cue_periods():
    assert _ends_with_real_sentence("Das verändert alles!") is True
    assert _ends_with_real_sentence("Glaube trägt.") is True
    assert _ends_with_real_sentence("Wir lesen 1.") is False
    assert _ends_with_real_sentence("Das gilt z.B.") is False
    assert _ends_with_real_sentence("Ja. Und genau deshalb sage ich euch") is False


def test_trim_leading_fillers_advances_to_first_content_word():
    words = [
        {"word": "Und", "start": 10.0, "end": 10.3},
        {"word": "ähm", "start": 10.4, "end": 10.7},
        {"word": "also,", "start": 10.8, "end": 11.1},
        {"word": "Heute", "start": 11.3, "end": 11.8},
        {"word": "starten", "start": 11.9, "end": 12.4},
    ]
    processor = SubtitleProcessor()
    trimmed = processor.trim_leading_fillers(words, start_sec=10.0)
    assert trimmed == pytest.approx(11.25)


def test_snap_end_to_speech_pause_never_exceeds_max_duration():
    words = [
        {"word": "Wort", "start": 28.0, "end": 29.0},
        {"word": "Ende.", "start": 29.1, "end": 29.95},
        {"word": "Danach", "start": 31.0, "end": 31.5},
    ]
    processor = SubtitleProcessor()
    snapped = processor.snap_end_to_speech_pause(
        words,
        chosen_end=29.9,
        start_sec=0.0,
        min_duration=15.0,
        max_duration=30.0,
    )
    assert snapped <= 30.0
