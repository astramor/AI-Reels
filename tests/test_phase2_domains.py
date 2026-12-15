import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import srt

import batch_reels
import build_highlight_spans as spans_mod
import video_highlight_pipeline_smart as pipeline
from core.artifacts import RunWorkspace
from core.config import Settings
from domains.highlights.cutter import (
    collect_context_timed,
    extract_timestamp_from_llm_response,
    finalize_clip_span,
    parse_highlights_json,
)
from domains.highlights.pipeline import SpanBuilderRequest, SummarizerRequest
from domains.highlights.scoring import balance_highlights_from_data
from domains.social.captions import (
    build_friday_info_block,
    clean_title_final,
    ensure_standard_hashtags,
    format_reel_markdown_block,
)
from domains.social.church_schedule import get_next_sunday_info
from domains.transcription.whisperx_runner import (
    build_whisperx_cmd,
    json_to_srt_subtitles,
    slice_srt_subtitles,
    slice_whisper_json,
)
from domains.video.media import get_random_music, probe_duration, probe_wh


def test_extracted_highlights_and_social_modules_match_reexports(tmp_path):
    assert spans_mod.balance_highlights_from_data is balance_highlights_from_data
    assert spans_mod.extract_timestamp_from_llm_response is extract_timestamp_from_llm_response
    assert spans_mod.collect_context_timed is collect_context_timed
    assert spans_mod.finalize_clip_span is finalize_clip_span
    assert spans_mod.parse_highlights_json is parse_highlights_json
    assert spans_mod.get_next_sunday_info is get_next_sunday_info
    assert spans_mod.clean_title_final is clean_title_final
    assert spans_mod.ensure_standard_hashtags is ensure_standard_hashtags
    assert spans_mod.build_friday_info_block is build_friday_info_block

    # Configurable church location flows cleanly into Sunday info and Friday block
    info = get_next_sunday_info(
        None,
        now=datetime(2026, 12, 15, 10, 0),
        default_location="Musterstraße 1, Augsburg",
    )
    assert info["location"] == "Musterstraße 1, Augsburg"
    block = build_friday_info_block(info)
    assert "Musterstraße 1, Augsburg" in block

    md = format_reel_markdown_block(
        reel_index=1,
        title="Klare Botschaft!",
        filename="reel_01_Klare_Botschaft.mp4",
        start_sec=10.0,
        end_sec=32.5,
        monday={"headline": "Montag", "body": "Text M"},
        friday={"headline": "Freitag", "body": "Text F"},
    )
    assert "### Reel 1: Klare Botschaft!" in md
    assert "**Video:** `reel_01_Klare_Botschaft.mp4`" in md
    assert "(22.5s)" in md


def test_build_whisperx_cmd_and_subtitle_slicing_helpers(tmp_path):
    s = Settings(
        whisper_model="large-v3",
        whisper_device="cuda",
        whisper_compute_type="float16",
        whisper_batch_size=8,
        whisper_language="de",
        diarization_enabled=True,
        min_speakers=1,
        max_speakers=3,
    )
    cmd = build_whisperx_cmd(Path("video.mp4"), tmp_path, s)
    assert "--output_format" in cmd
    assert cmd[cmd.index("--output_format") + 1] == "all"
    assert cmd[cmd.index("--model") + 1] == "large-v3"
    assert "--diarize" in cmd
    assert cmd[cmd.index("--min_speakers") + 1] == "1"
    assert cmd[cmd.index("--max_speakers") + 1] == "3"

    raw_json = tmp_path / "whisper.json"
    raw_json.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "start": 10.0,
                        "end": 12.0,
                        "text": "Hallo Welt",
                        "words": [
                            {"word": "Hallo", "start": 10.0, "end": 10.8},
                            {"word": "Welt", "start": 11.0, "end": 12.0},
                        ],
                    },
                    {
                        "start": 50.0,
                        "end": 52.0,
                        "text": "Später",
                        "words": [{"word": "Später", "start": 50.0, "end": 52.0}],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    sliced = slice_whisper_json(raw_json, 9.5, 13.0)
    assert len(sliced["segments"]) == 1
    subs = json_to_srt_subtitles(sliced)
    assert len(subs) == 1
    assert subs[0].content == "Hallo Welt"

    all_subs = [
        srt.Subtitle(1, timedelta(seconds=10), timedelta(seconds=12), "Hallo"),
        srt.Subtitle(2, timedelta(seconds=50), timedelta(seconds=52), "Später"),
    ]
    assert len(slice_srt_subtitles(all_subs, 10.0, 12.0)) == 1


def test_media_helpers_reused_by_pipeline_and_batch(tmp_path, monkeypatch):
    music_dir = tmp_path / "music"
    music_dir.mkdir()
    song = music_dir / "track.mp3"
    song.write_bytes(b"mp3")
    assert get_random_music(music_dir) == song

    fake_probe = {
        "streams": [{"codec_type": "video", "width": 1920, "height": 1080}],
        "format": {"duration": "123.45"},
    }
    monkeypatch.setattr("domains.video.media.ffprobe_json", lambda p: fake_probe)
    assert probe_wh(Path("x.mp4")) == (1920, 1080)
    assert probe_duration(Path("x.mp4")) == 123.45


def test_batch_execute_render_orchestration_uses_single_batch_pass_for_workspace(
    tmp_path, monkeypatch
):
    video = tmp_path / "sermon.mp4"
    video.write_bytes(b"video")
    predigt_srt = tmp_path / "predigt.srt"
    predigt_srt.write_text(
        "1\n00:00:05,000 --> 00:02:00,000\nPredigttext.\n", encoding="utf-8"
    )
    ws = RunWorkspace(out_root=tmp_path / "output", video_path=video)
    ws.spans_json_path.write_text(
        json.dumps(
            [
                {
                    "reel_id": "reel_01",
                    "filename": "reel_01_First.mp4",
                    "start": 10.0,
                    "end": 30.0,
                    "title": "First!",
                    "finalized": True,
                },
                {
                    "reel_id": "reel_02",
                    "filename": "reel_02_Second.mp4",
                    "start": 40.0,
                    "end": 62.0,
                    "title": "Second!",
                    "finalized": True,
                },
            ]
        ),
        encoding="utf-8",
    )

    probe_wh_calls = []
    batch_render_calls = []

    monkeypatch.setattr(batch_reels, "probe_media_duration", lambda p: 180.0)
    monkeypatch.setattr(
        pipeline,
        "probe_wh",
        lambda p: (probe_wh_calls.append(p), (1920, 1080))[1],
    )
    monkeypatch.setattr(pipeline.settings, "blur_bg", True)

    def fake_run_batch_render(jobs):
        batch_render_calls.append(list(jobs))
        out = []
        for j in jobs:
            j.out_file.parent.mkdir(parents=True, exist_ok=True)
            j.out_file.write_bytes(b"mp4")
            out.append(j.out_file)
        return out

    monkeypatch.setattr(pipeline, "run_batch_render", fake_run_batch_render)

    args = SimpleNamespace(
        confirm_subtitles=False,
        dry_run=False,
        force=False,
        music_dir=None,
    )
    batch_reels.execute_render_orchestration(
        video,
        ws.video_slug,
        ws.editorial_dir,
        None,
        predigt_srt,
        ws.spans_json_path,
        tmp_path / "output",
        args,
        workspace=ws,
    )

    # Single batch pass: ffprobe_wh called once, run_batch_render called once with 2 jobs
    assert len(probe_wh_calls) == 1
    assert len(batch_render_calls) == 1
    assert len(batch_render_calls[0]) == 2
    assert [j.out_file.name for j in batch_render_calls[0]] == [
        "reel_01_First.mp4",
        "reel_02_Second.mp4",
    ]
    assert list(ws.editorial_dir.glob("tmp_span_*.json")) == []


def test_typed_pipeline_requests_preserve_auto_sermon_and_step_models():
    summ_req = SummarizerRequest(
        srt="sermon.srt",
        out_dir="work",
        export_sermon_srt="work/sermon_predigt.srt",
        auto_sermon=True,
    )
    assert summ_req.auto_sermon is True
    assert summ_req.max_highlights == 10

    span_req = SpanBuilderRequest(
        highlights="work/highlights.json",
        srt="work/sermon_predigt.srt",
        out_md="work/highlight_spans.md",
        out_json="work/reel_spans.json",
        title_model="gemini-3.6-flash",
    )
    assert span_req.title_model == "gemini-3.6-flash"
