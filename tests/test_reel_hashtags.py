import json
from types import SimpleNamespace

import build_highlight_spans as spans_mod
from core.prompts import (
    BATCH_CONTENT_SYSTEM_PROMPT,
    DEFAULT_REEL_HASHTAGS,
    GEMINI_PROMPT_CAPTION_FRIDAY,
    GEMINI_PROMPT_CAPTION_MONDAY,
    OLLAMA_PROMPT_CAPTION_FRIDAY,
    OLLAMA_PROMPT_CAPTION_MONDAY,
)
from core.schemas import BatchReelContent


EXPECTED_TAGS = (
    "#ChristustreffMering",
    "#Mering",
    "#Gottesdienst",
    "#Gemeinschaft",
    "#Predigt",
    "#Alltag",
)


def test_default_reel_hashtags_constant():
    assert DEFAULT_REEL_HASHTAGS == EXPECTED_TAGS


def test_all_caption_prompts_include_all_standard_hashtags():
    prompts = [
        OLLAMA_PROMPT_CAPTION_MONDAY,
        OLLAMA_PROMPT_CAPTION_FRIDAY,
        GEMINI_PROMPT_CAPTION_MONDAY,
        GEMINI_PROMPT_CAPTION_FRIDAY,
        BATCH_CONTENT_SYSTEM_PROMPT,
    ]
    for prompt in prompts:
        for tag in EXPECTED_TAGS:
            assert tag in prompt


def test_ensure_standard_hashtags_merges_and_deduplicates_case_insensitively():
    body = (
        "Ein starker Impuls für den Wochenstart.\n\n"
        "Was nimmst du heute mit?\n\n"
        "#Hoffnung #gottesdienst #Alltag #Advent"
    )
    result = spans_mod.ensure_standard_hashtags(body)
    expected = (
        "Ein starker Impuls für den Wochenstart.\n\n"
        "Was nimmst du heute mit?\n\n"
        "#ChristustreffMering #Mering #Gottesdienst #Gemeinschaft #Predigt #Alltag "
        "#Hoffnung #Advent"
    )
    assert result == expected
    # Idempotency
    assert spans_mod.ensure_standard_hashtags(result) == expected


def test_ensure_standard_hashtags_handles_multiline_missing_and_empty_bodies():
    multiline = "Kurzer Text.\n\n#ChristustreffMering\n\n#Mering\n#Predigt"
    assert spans_mod.ensure_standard_hashtags(multiline) == (
        "Kurzer Text.\n\n"
        "#ChristustreffMering #Mering #Gottesdienst #Gemeinschaft #Predigt #Alltag"
    )

    no_tags = "Nur Text ohne Hashtags."
    assert spans_mod.ensure_standard_hashtags(no_tags) == (
        "Nur Text ohne Hashtags.\n\n"
        "#ChristustreffMering #Mering #Gottesdienst #Gemeinschaft #Predigt #Alltag"
    )

    assert spans_mod.ensure_standard_hashtags("") == " ".join(EXPECTED_TAGS)


def test_resolve_standard_hashtags_supports_config_override_and_fallback():
    assert spans_mod.resolve_standard_hashtags({}) == EXPECTED_TAGS
    assert spans_mod.resolve_standard_hashtags({"default_hashtags": []}) == EXPECTED_TAGS
    custom = spans_mod.resolve_standard_hashtags(
        {"default_hashtags": ["ChristustreffMering", "#Mering", "#mering"]}
    )
    assert custom == ("#ChristustreffMering", "#Mering")


def test_llm_generate_posts_enforces_standard_hashtags_even_when_llm_omits_them():
    class FakeLLM:
        is_cloud_llm = True

        def chat(self, sys_p, user_p, temp=0.1):
            return "HEADLINE: Wochenstart\nBODY: Kurzer Post ohne alle Tags.\n\n#Hoffnung"

    info = {
        "date": "Sonntag, 10:00",
        "prediger": "Max",
        "thema": "Hoffnung",
        "specials": "",
    }
    res = spans_mod.llm_generate_posts(FakeLLM(), "Titel", "Kontext", info)
    for day in ("monday", "friday"):
        body = res[day]["body"]
        for tag in EXPECTED_TAGS:
            assert tag in body
        assert "#Hoffnung" in body


def test_llm_generate_batch_reel_content_enforces_standard_hashtags():
    class FakeBatchLLM:
        is_cloud_llm = True
        provider = "gemini"

        def chat_json(self, sys_p, user_p, **kwargs):
            return BatchReelContent(
                reels=[
                    {
                        "id": 1,
                        "title": "Mut im Alltag!",
                        "hook": "Mut beginnt heute.",
                        "topic": "Mut",
                        "reason": "Konkreter Impuls",
                        "monday_caption": {
                            "headline": "Mutig starten",
                            "body": "Starte mutig in die Woche.\n\n#Mut #Alltag",
                        },
                        "friday_caption": {
                            "headline": "Sonntag gemeinsam",
                            "body": "Komm am Sonntag vorbei!",
                        },
                    }
                ]
            ).model_dump_json()

    cut_clips = [
        {
            "id": 1,
            "start": 10.0,
            "end": 30.0,
            "description": "Mut im Alltag.",
            "transcript": "Mut beginnt heute im Alltag.",
        }
    ]
    res = spans_mod.llm_generate_batch_reel_content(
        FakeBatchLLM(),
        cut_clips,
        summary="Predigt über Mut.",
        next_sunday_info={"date": "Sonntag", "prediger": "", "thema": "", "specials": "", "has_real_data": False},
    )
    assert res[1]["monday"]["body"].endswith(
        "#ChristustreffMering #Mering #Gottesdienst #Gemeinschaft #Predigt #Alltag #Mut"
    )
    assert res[1]["friday"]["body"].endswith(
        "#ChristustreffMering #Mering #Gottesdienst #Gemeinschaft #Predigt #Alltag"
    )


def test_run_span_builder_no_llm_writes_standard_hashtags_to_reels_content(tmp_path):
    srt_path = tmp_path / "sermon.srt"
    srt_path.write_text(
        "1\n00:00:05,000 --> 00:00:15,000\nErster Satz über Hoffnung im Alltag.\n\n"
        "2\n00:00:15,500 --> 00:00:26,000\nZweiter Satz über Gemeinschaft und Gottesdienst.\n",
        encoding="utf-8",
    )
    hl_path = tmp_path / "highlights.json"
    hl_path.write_text(
        json.dumps({"highlights": [{"start": "00:00:05.000", "title": "Hoffnung im Alltag", "reason": "Stark"}]}),
        encoding="utf-8",
    )
    out_md = tmp_path / "highlight_spans.md"
    out_json = tmp_path / "reel_spans.json"

    args = SimpleNamespace(
        highlights=str(hl_path),
        srt=str(srt_path),
        out_md=str(out_md),
        out_json=str(out_json),
        transcription_json=None,
        target_count=1,
        target_min=15,
        target_max=32,
        span_target_min=None,
        span_target_max=None,
        min_gap_sec=30,
        spelling_mode="off",
        llm_titles=False,
        no_llm=True,
        config=str(tmp_path / "missing_config.yaml"),
        llm_model=None,
        llm_provider=None,
        gemini_api_key=None,
        openrouter_api_key=None,
        openai_api_key=None,
        gemini_model=None,
        title_min=None,
        title_max=None,
        church_yaml=None,
        end_boundary=None,
        end_forward_tol=None,
        title_model=None,
        scoring_model=None,
        cutting_model=None,
        caption_model=None,
        force=True,
    )

    spans_mod.run_span_builder(args)

    reels_md = (tmp_path / "reels_content.md").read_text(encoding="utf-8")
    expected_line = " ".join(EXPECTED_TAGS)
    assert reels_md.count(expected_line) == 2  # Once in MONDAY, once in FRIDAY
    assert "Am Sonntag feiern wir Gottesdienst im Christustreff Mering:" in reels_md
    assert "Wallbergstraße 10-12, Mering" in reels_md
    assert "Im Anschluss gibt es Kaffee im Foyer." in reels_md


def test_get_next_sunday_info_parses_kigo_and_no_kigo_from_besuchen_md(tmp_path):
    from datetime import datetime

    besuchen = tmp_path / "besuchen.md"
    besuchen.write_text(
        """---
termine:
  - date: "12.04."
    prediger: "Markus Krause"
    thema: "Mut zur zweiten Reihe"
    icon1: ""
    icon2: ""
  - date: "19.04."
    prediger: "Markus Krause"
    thema: "Die Blaupause"
    icon1: "icon-[material-symbols--family-star-outline]"
    icon2: ""
---
""",
        encoding="utf-8",
    )

    no_kigo = spans_mod.get_next_sunday_info(besuchen, now=datetime(2026, 4, 10, 12, 0))
    assert no_kigo["has_real_data"] is True
    assert no_kigo["date"] == "Sonntag, 12.04., 10:00 Uhr"
    assert no_kigo["thema"] == "Mut zur zweiten Reihe"
    assert no_kigo["prediger"] == "Markus Krause"
    assert no_kigo["has_kigo"] is False

    with_kigo = spans_mod.get_next_sunday_info(besuchen, now=datetime(2026, 4, 15, 12, 0))
    assert with_kigo["has_real_data"] is True
    assert with_kigo["date"] == "Sonntag, 19.04., 10:00 Uhr"
    assert with_kigo["has_kigo"] is True


def test_ensure_friday_info_block_kigo_else_and_idempotency():
    info_kigo = {
        "date": "Sonntag, 19.04., 10:00 Uhr",
        "location": "Wallbergstraße 10-12, Mering",
        "thema": "Die Blaupause",
        "prediger": "Markus Krause",
        "has_kigo": True,
    }
    res_kigo = spans_mod.ensure_friday_info_block(
        "Komm diesen Sonntag vorbei!\n\n#Hoffnung",
        next_sunday_info=info_kigo,
    )
    assert (
        "Komm diesen Sonntag vorbei!\n\n"
        "Am Sonntag feiern wir Gottesdienst im Christustreff Mering:\n\n"
        "Sonntag, 19.04., 10:00 Uhr\n"
        "Wallbergstraße 10-12, Mering\n"
        "Thema: Die Blaupause\n"
        "Predigt: Markus Krause\n\n"
        "Kindergottesdienst findet parallel statt, im Anschluss gibt es Kaffee im Foyer.\n\n"
        "#ChristustreffMering #Mering #Gottesdienst #Gemeinschaft #Predigt #Alltag #Hoffnung"
    ) == res_kigo
    # Idempotency
    assert spans_mod.ensure_friday_info_block(res_kigo, next_sunday_info=info_kigo) == res_kigo

    info_no_kigo = {
        "date": "Sonntag, 12.04., 10:00 Uhr",
        "location": "Wallbergstraße 10-12, Mering",
        "thema": "",
        "prediger": "Friedrich Meyer",
        "has_kigo": False,
    }
    res_no_kigo = spans_mod.ensure_friday_info_block(
        "Wir freuen uns auf dich!",
        next_sunday_info=info_no_kigo,
    )
    assert "Thema:" not in res_no_kigo
    assert "Predigt: Friedrich Meyer" in res_no_kigo
    assert "Im Anschluss gibt es Kaffee im Foyer." in res_no_kigo
    assert "Kindergottesdienst findet parallel statt" not in res_no_kigo


def test_friday_prompts_include_variation_templates():
    for prompt in (
        OLLAMA_PROMPT_CAPTION_FRIDAY,
        GEMINI_PROMPT_CAPTION_FRIDAY,
        BATCH_CONTENT_SYSTEM_PROMPT,
    ):
        assert "Diesen Sonntag greifen wir das auf" in prompt
        assert "Familiengottesdienst" in prompt
        assert "atme durch und richte den Blick neu aus" in prompt
