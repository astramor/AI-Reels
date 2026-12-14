import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import srt

from core.artifacts import generate_review_preview_html
from core.commands import CommandResult
from domains.transcription.processor import SubtitleProcessor, detect_sermon_window
from domains.video.renderer import FFmpegRenderer
from domains.vision.tracker import FaceTracker
from srt_summarizer_local import fix_srt_spelling


def test_detect_sermon_window_isolates_main_preaching_block():
    items = []
    idx = 1
    # Minutes 0..5: sparse worship lyrics (10 words/min)
    for m in range(5):
        sub = srt.Subtitle(
            index=idx,
            start=timedelta(seconds=m * 60 + 5),
            end=timedelta(seconds=m * 60 + 15),
            content="Halleluja wir singen dir heute ein neues Lied",
        )
        items.append((sub, sub.content))
        idx += 1

    # Minutes 10..22: dense continuous preaching (80 words/min)
    sermon_line = " ".join(["Predigtwort"] * 40)
    for m in range(10, 22):
        for half in (0, 30):
            sub = srt.Subtitle(
                index=idx,
                start=timedelta(seconds=m * 60 + half),
                end=timedelta(seconds=m * 60 + half + 28),
                content=sermon_line,
            )
            items.append((sub, sub.content))
            idx += 1

    # Minute 28: closing blessing (sparse)
    sub = srt.Subtitle(
        index=idx,
        start=timedelta(seconds=28 * 60),
        end=timedelta(seconds=28 * 60 + 10),
        content="Der Herr segne dich und behüte dich",
    )
    items.append((sub, sub.content))

    window = detect_sermon_window(items, min_minutes=10.0)
    assert window is not None
    start_s, end_s = window
    assert start_s == pytest.approx(600.0)
    assert end_s == pytest.approx(21 * 60 + 58)


def test_two_pass_linear_loudnorm_measurement_and_filter_chain(tmp_path):
    renderer = FFmpegRenderer()
    fake_stderr = """
    [Parsed_loudnorm_3 @ 0x123]
    {
        "input_i" : "-21.40",
        "input_tp" : "-4.20",
        "input_lra" : "8.10",
        "input_thresh" : "-32.10",
        "target_offset" : "0.35"
    }
    """
    with patch(
        "domains.video.renderer.run_command",
        return_value=CommandResult(["ffmpeg"], 0, "", fake_stderr),
    ):
        measured = renderer.measure_clip_loudness(tmp_path / "in.mp4", 10.0, 20.0)

    assert measured is not None
    assert measured["input_i"] == "-21.40"

    chain = renderer.build_audio_filter_chain(measured)
    assert "linear=true" in chain
    assert "dual_mono=true" in chain
    assert "measured_I=-21.40" in chain
    assert "offset=0.35" in chain


def test_face_tracker_mar_scoring_and_shot_aware_smoothing():
    tracker = FaceTracker()

    # Build minimal 309-landmark dummy face with open vs closed mouth
    def make_landmarks(open_delta: float):
        lms = [SimpleNamespace(x=0.5, y=0.5) for _ in range(310)]
        lms[78] = SimpleNamespace(x=0.45, y=0.50)
        lms[308] = SimpleNamespace(x=0.55, y=0.50)
        lms[13] = SimpleNamespace(x=0.50, y=0.50 - open_delta / 2.0)
        lms[14] = SimpleNamespace(x=0.50, y=0.50 + open_delta / 2.0)
        return lms

    mar_closed = tracker._mouth_aspect_ratio(make_landmarks(0.002))
    mar_open = tracker._mouth_aspect_ratio(make_landmarks(0.04))
    assert mar_open > mar_closed * 5

    # Shot 1 around x=300, hard camera cut at t=2.0s to x=1500
    raw_track = [
        (0.0, 300.0, 540.0),
        (0.5, 305.0, 540.0),
        (1.0, 302.0, 540.0),
        (1.5, 304.0, 540.0),
        (2.0, 1500.0, 540.0),
        (2.5, 1505.0, 540.0),
        (3.0, 1498.0, 540.0),
    ]
    smoothed = tracker.smooth_track(raw_track, cut_jump_px=280.0)

    # Immediately before the cut, camera stays near shot 1 (~300); at t=2.0 it jumps to shot 2 (~1500)
    pre_cut = [p for p in smoothed if p[0] < 2.0]
    post_cut = [p for p in smoothed if p[0] >= 2.0]
    assert pre_cut[-1][1] < 350.0
    assert post_cut[0][1] > 1450.0


def test_word_and_srt_spell_correction_enforces_exact_alignment():
    processor = SubtitleProcessor()
    words = [
        {"word": "Im", "start": 1.0, "end": 1.2},
        {"word": "Korinta", "start": 1.3, "end": 1.8},
        {"word": "Brief", "start": 1.9, "end": 2.3},
    ]

    good_llm = SimpleNamespace(
        chat_json=lambda s, u, temp=0.0: json.dumps({"words": ["Im", "Korinther", "Brief"]})
    )
    fixed = processor.correct_clip_words(words, good_llm, glossary=["Korinther"])
    assert [w["word"] for w in fixed] == ["Im", "Korinther", "Brief"]
    assert fixed[1]["start"] == 1.3

    # Mismatched length must safely return original words untouched
    bad_llm = SimpleNamespace(
        chat_json=lambda s, u, temp=0.0: json.dumps({"words": ["Nur", "zwei"]})
    )
    unchanged = processor.correct_clip_words(words, bad_llm)
    assert unchanged == words

    # SRT-level batch correction
    sub = srt.Subtitle(1, timedelta(seconds=0), timedelta(seconds=3), "Im Korinta Brief")
    srt_llm = SimpleNamespace(
        chat_json=lambda s, u, temp=0.0: json.dumps({"lines": ["Im Korinther-Brief"]})
    )
    fixed_items = fix_srt_spelling([(sub, sub.content)], srt_llm)
    assert fixed_items[0][1] == "Im Korinther-Brief"


def test_generate_review_preview_html_escapes_and_renders_spans(tmp_path):
    spans = [
        {
            "start": "00:01:00.000",
            "end": "00:01:35.000",
            "title": "Mut zur <Stille>!",
            "monday": {"headline": "Montag", "body": "Starte stark."},
            "friday": {"headline": "Freitag", "body": "Komm vorbei!"},
        }
    ]
    out_html = tmp_path / "preview.html"
    generate_review_preview_html(spans, out_html, title="Sonntag Predigt")

    html_text = out_html.read_text(encoding="utf-8")
    assert "Sonntag Predigt (1 Clips)" in html_text
    assert "Mut zur &lt;Stille&gt;!" in html_text
    assert "(35.0s)" in html_text
    assert "KARAOKE SUBTITLE ZONE" in html_text


def test_generate_review_preview_html_has_interactive_export_and_escapes_script_tag(tmp_path):
    spans = [
        {
            "start": "00:00:10.000",
            "end": "00:00:30.000",
            "title": "Test </script><img src=x>",
            "monday": {"headline": "Mo", "body": "Text"},
            "friday": {"headline": "Fr", "body": "Text"},
        }
    ]
    out_html = tmp_path / "preview.html"
    generate_review_preview_html(spans, out_html)
    html_text = out_html.read_text(encoding="utf-8")

    assert 'id="btn-export-json"' in html_text
    assert 'id="btn-export-md"' in html_text
    assert 'data-field="enabled"' in html_text
    assert 'data-field="title"' in html_text
    assert "<\\/script>" in html_text
    assert "Test </script>" not in html_text
