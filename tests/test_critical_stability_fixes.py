import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import batch_reels
import core.llm_client as llm_client
import main as cli_main
from build_highlight_spans import balance_highlights_from_data
from core.commands import CommandError, CommandResult, redact_command, run_command
from core.config import settings
from core.llm_client import UnifiedLLM, clean_thinking
from domains.highlights.models import HighlightPayload
from domains.llm.errors import LLMInvalidJsonError
from domains.llm.summarizer import SermonSummarizer
from domains.transcription.processor import SubtitleProcessor
from domains.video.renderer import FFmpegRenderer
from domains.vision.tracker import FaceTracker


def test_clean_thinking_preserves_json_after_closed_think_tag():
    raw = (
        "<think>\nIch analysiere die Predigt ohne das englische Wort.\n</think>\n"
        '{"highlights": [{"title": "Strong response", "start": 10.0, "end": 40.0}]}'
    )
    cleaned = clean_thinking(raw)
    assert cleaned == (
        '{"highlights": [{"title": "Strong response", "start": 10.0, "end": 40.0}]}'
    )


def test_clean_thinking_strips_unclosed_think_tail_only():
    raw = '{"ok": true}\n<think>abgeschnittener Gedankengang ohne Ende'
    assert clean_thinking(raw) == '{"ok": true}'


def test_face_tracker_uses_mediapipe_tasks_and_returns_none_fallback(tmp_path):
    video_path = tmp_path / "blank.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (320, 180),
    )
    assert writer.isOpened()
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    for _ in range(15):
        writer.write(frame)
    writer.release()

    tracker = FaceTracker()
    centers = tracker.compute_face_centers(video_path, 0.0, 1.0, sample_fps=5.0)
    assert centers == []

    start_center = tracker.robust_start_center(
        video_path,
        clip_abs_start=0.5,
        rng=1.0,
        face_sample=5.0,
        use_pose=False,
    )
    assert start_center is None


def test_highlight_payload_rejects_partial_5s_overlap():
    payload = {
        "highlights": [
            {
                "title": "Clip A",
                "start": 100.0,
                "end": 140.0,
                "reason": "Earlier",
                "confidence": 0.6,
            },
            {
                "title": "Clip B",
                "start": 135.0,
                "end": 175.0,
                "reason": "Overlaps by 5s",
                "confidence": 0.9,
            },
        ]
    }
    model = HighlightPayload.model_validate(payload)
    assert len(model.highlights) == 1
    assert model.highlights[0].title == "Clip B"


def test_fallback_balance_enforces_min_gap_sec():
    entries = [
        {"sec": 28.0, "text": "near boundary 1"},
        {"sec": 31.0, "text": "near boundary 2"},
        {"sec": 80.0, "text": "far away"},
    ]
    selected = balance_highlights_from_data(
        entries,
        total_duration=90.0,
        target_count=2,
        llm=None,
        min_gap_sec=30,
    )
    assert [e["sec"] for e in selected] == [28.0, 80.0]


def test_execute_span_builder_forwards_min_gap_sec(monkeypatch, tmp_path):
    captured = {}

    def fake_run(cmd, *, env=None, dry_run=False, cwd=None):
        captured["cmd"] = cmd
        return 0

    monkeypatch.setattr(batch_reels, "run", fake_run)
    args = SimpleNamespace(
        spans_script="build_highlight_spans.py",
        target_count=6,
        span_min=15,
        span_max=25,
        title_min=3,
        title_max=6,
        min_gap_sec=30,
        llm_titles=False,
        church_yaml=None,
        dry_run=True,
    )
    batch_reels.execute_span_builder(
        tmp_path / "highlights.json",
        tmp_path / "predigt.srt",
        tmp_path / "highlight_spans.md",
        tmp_path / "reel_spans.json",
        args,
    )
    cmd = captured["cmd"]
    assert "--min-gap-sec" in cmd
    assert cmd[cmd.index("--min-gap-sec") + 1] == "30"


def test_find_whisper_artifacts_matches_german_umlauts_and_spaces(tmp_path):
    raw_stem = "Erlösung in Sicht"
    sanitized = batch_reels.sanitize_stem(raw_stem)
    srt_path = tmp_path / f"{raw_stem}.srt"
    json_path = tmp_path / f"{raw_stem}.json"
    srt_path.write_text("1\n00:00:00,000 --> 00:00:02,000\nHallo\n", encoding="utf-8")
    json_path.write_text('{"segments": []}', encoding="utf-8")

    assert batch_reels.find_whisper_srt(tmp_path, sanitized) == srt_path
    assert batch_reels.find_whisper_json(tmp_path, sanitized) == json_path
    assert (
        batch_reels.find_whisper_srt(tmp_path, sanitized, raw_stem=raw_stem)
        == srt_path
    )


def test_process_pre_cuts_matches_unsanitized_manifest_keys(monkeypatch, tmp_path):
    raw_dir = tmp_path / "raw"
    input_dir = tmp_path / "input"
    out_whisper = tmp_path / "out_srt"
    raw_dir.mkdir()
    (raw_dir / "Erlösung in Sicht.mp4").write_bytes(b"fake")

    manifest = tmp_path / "sermon_windows.yaml"
    manifest.write_text(
        'sermon_windows:\n  "Erlösung in Sicht":\n    start: "00:01:00"\n    end: "00:02:00"\n',
        encoding="utf-8",
    )

    executed = []
    monkeypatch.setattr(batch_reels, "run", lambda cmd, **kwargs: executed.append(cmd))

    batch_reels.process_pre_cuts(raw_dir, input_dir, manifest, out_whisper, force=True)
    assert len(executed) == 1
    assert str(input_dir / "Erlösung in Sicht.mp4") in executed[0]
    assert "-vn" not in executed[0]


def test_chat_json_extracts_json_with_conversational_preamble(monkeypatch):
    class PreambleClient:
        def __init__(self, base_url, api_key, timeout=None):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(
                                    content='Hier ist das JSON:\n```json\n{"highlights": []}\n```\nFertig!'
                                )
                            )
                        ]
                    )
                )
            )

    monkeypatch.setattr(llm_client, "OpenAI", PreambleClient)
    llm = UnifiedLLM({"llm_provider": "openrouter", "openrouter_api_key": "fake"})
    assert llm.chat_json("sys", "usr") == '{"highlights": []}'


def test_summarizer_chat_json_converts_value_error_to_llm_invalid_json_error():
    summarizer = SermonSummarizer(settings)

    def raise_value_error(sys_p, user_p, temp=0.2):
        raise ValueError("Invalid JSON output")

    summarizer.llm.chat_json = raise_value_error
    with pytest.raises(LLMInvalidJsonError):
        summarizer.chat_json("sys", "usr")


def test_run_command_timeout_kills_process_and_raises_command_error():
    with pytest.raises(CommandError) as exc_info:
        run_command(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            timeout=0.1,
        )
    assert "timed out" in str(exc_info.value)


def test_unified_llm_retries_transient_rate_limit_error(monkeypatch):
    attempts = []

    class TransientRateLimitClient:
        def __init__(self, base_url, api_key, timeout=None):
            self.timeout = timeout
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self.create)
            )

        def create(self, **kwargs):
            attempts.append(kwargs)
            if len(attempts) == 1:
                raise RuntimeError("HTTP 429 Too Many Requests: rate limit exceeded")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))]
            )

    monkeypatch.setattr(llm_client, "OpenAI", TransientRateLimitClient)
    llm = UnifiedLLM(
        {
            "llm_provider": "openrouter",
            "openrouter_api_key": "fake",
            "llm_timeout": 42.0,
            "llm_max_retries": 2,
            "llm_retry_base_delay": 0.0,
        }
    )
    assert llm.chat_json("sys", "usr") == '{"ok": true}'
    assert len(attempts) == 2
    assert llm._clients["openrouter"].timeout == 42.0


def test_batch_reels_boolean_flags_can_be_negated_over_yaml_defaults():
    ap = batch_reels.setup_argparse(
        {"confirm_spans": True, "confirm_subtitles": True, "whisper": True}
    )
    args = ap.parse_args(["--no-confirm-spans", "--no-confirm-subtitles", "--no-whisper"])
    assert args.confirm_spans is False
    assert args.confirm_subtitles is False
    assert args.whisper is False


def test_execute_render_orchestration_cleans_temp_files_and_skips_input_non_tty(
    monkeypatch, tmp_path
):
    spans_path = tmp_path / "reel_spans.json"
    spans_path.write_text(
        json.dumps(
            [{"start": 10.0, "end": 30.0, "title": "Clip 1", "finalized": True}]
        ),
        encoding="utf-8",
    )
    predigt_srt = tmp_path / "predigt.srt"
    predigt_srt.write_text(
        "1\n00:00:10,000 --> 00:00:30,000\nHallo Welt.\n", encoding="utf-8"
    )
    summ_dir = tmp_path / "summ"
    out_reels = tmp_path / "out"
    summ_dir.mkdir()
    out_reels.mkdir()

    args = SimpleNamespace(
        confirm_subtitles=True,
        music_dir=None,
        nvenc=False,
        dry_run=True,
        face_sample_rate=10.0,
        face_min_conf=0.4,
        face_smooth_sec=2.5,
        face_keys=15,
        face_first_range=1.0,
        face_first_grid=0.4,
        face_first_steps=3,
        face_first_sample_rate=8.0,
    )

    monkeypatch.setattr(batch_reels, "probe_media_duration", lambda path: 100.0)
    monkeypatch.setattr(batch_reels, "render_clip", lambda *a, **kw: None)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)

    batch_reels.execute_render_orchestration(
        tmp_path / "video.mp4",
        "stem",
        summ_dir,
        None,
        predigt_srt,
        spans_path,
        out_reels,
        args,
    )

    assert not (summ_dir / "temp_edit_reel_1.srt").exists()
    assert not (summ_dir / "temp_edit_reel_1.json").exists()


def test_main_forwards_force_flag_to_run_smart_pipeline(monkeypatch, tmp_path):
    video = tmp_path / "sermon.mp4"
    video.write_bytes(b"fake")
    captured = {}

    def fake_run_smart_pipeline(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(cli_main, "run_smart_pipeline", fake_run_smart_pipeline)
    exit_code = cli_main.main(["--video", str(video), "--out_dir", str(tmp_path), "--force"])
    assert exit_code == 0
    assert captured["force_rebuild"] is True


def test_config_yaml_has_no_duplicate_fade_sec_key():
    lines = Path("config.yaml").read_text(encoding="utf-8").splitlines()
    fade_sec_lines = [
        line for line in lines if line.strip().startswith("fade_sec:")
    ]
    assert len(fade_sec_lines) == 1


def test_cover_scale_crop_filter_interpolates_across_tree_midpoint():
    renderer = FFmpegRenderer()
    track = [
        (0.0, 400.0, 540.0),
        (1.0, 960.0, 540.0),
        (2.0, 1520.0, 540.0),
    ]
    expr = renderer.cover_scale_crop_filter_with_track(1920, 1080, 1080, 1920, track)
    assert "clip((t-0.0)/1.0,0,1)" in expr
    assert "clip((t-1.0)/1.0,0,1)" in expr


def test_write_clipped_srt_rebases_and_renderer_escapes_filter_path(tmp_path):
    src_srt = tmp_path / "Predigt: Lk 10,25 [Live].srt"
    src_srt.write_text(
        "1\n00:10:02,000 --> 00:10:05,500\nHallo Gemeinde!\n",
        encoding="utf-8",
    )
    out_srt = tmp_path / "clipped: 1,2 [a].srt"
    processor = SubtitleProcessor()
    result = processor.write_clipped_srt(
        src_srt, start_abs=600.0, duration=15.0, out_srt=out_srt
    )
    assert result == out_srt
    subs = processor.load_srt_file(out_srt)
    assert len(subs) == 1
    assert subs[0].start.total_seconds() == pytest.approx(2.0)
    assert subs[0].end.total_seconds() == pytest.approx(5.5)

    cmd = FFmpegRenderer().build_ffmpeg_cmd(
        input_video=tmp_path / "in.mp4",
        start_ts=600.0,
        duration=15.0,
        out_file=tmp_path / "out.mp4",
        subtitles=out_srt,
    )
    assert "-fps_mode" in cmd
    assert cmd[cmd.index("-fps_mode") + 1] == "cfr"
    vf = cmd[cmd.index("-vf") + 1]
    assert r"\:" in vf
    assert r"\," in vf
    assert r"\[" in vf
    assert r"\]" in vf


def test_karaoke_ass_preserves_initial_pause_and_escapes_braces(tmp_path):
    whisper_json = tmp_path / "words.json"
    whisper_json.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "words": [
                            {"word": "{Hallo}", "start": 11.5, "end": 12.0},
                            {"word": "Welt", "start": 12.2, "end": 12.8},
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out_ass = tmp_path / "karaoke.ass"
    SubtitleProcessor().generate_karaoke_ass(
        whisper_json, start_abs=10.0, duration=10.0, out_ass=out_ass
    )
    content = out_ass.read_text(encoding="utf-8")
    assert "Dialogue: 0,0:00:01.50," in content
    assert r"\{Hallo\}" in content


def test_redact_command_and_command_error_hide_api_keys():
    cmd = [
        "python",
        "srt_summarizer_local.py",
        "--openrouter-api-key",
        "sk-secret-123",
        "--gemini-api-key=gem-secret-456",
    ]
    redacted = redact_command(cmd)
    assert "sk-secret-123" not in " ".join(redacted)
    assert "gem-secret-456" not in " ".join(redacted)
    assert "***REDACTED***" in redacted

    err = CommandError(CommandResult(cmd, 1, "", "boom"))
    assert "sk-secret-123" not in str(err)
    assert "gem-secret-456" not in str(err)


def test_face_tracker_warns_when_face_detector_missing_or_empty(tmp_path, monkeypatch):
    from loguru import logger

    messages = []
    sink_id = logger.add(lambda msg: messages.append(str(msg)), level="WARNING")
    try:
        empty_det = tmp_path / "face_detector.task"
        empty_det.write_bytes(b"")
        valid_lm = tmp_path / "face_landmarker.task"
        valid_lm.write_bytes(b"weights")
        valid_pose = tmp_path / "pose_landmarker.task"
        valid_pose.write_bytes(b"weights")

        monkeypatch.setattr(
            FaceTracker,
            "_resolve_model_path",
            lambda self, rel: (
                None
                if "face_detector" in rel
                else (valid_lm if "face_landmarker" in rel else valid_pose)
            ),
        )
        FaceTracker()
    finally:
        logger.remove(sink_id)

    assert any("FaceLandmarker-Fallback" in m for m in messages)


def test_pyproject_and_ci_packaging_consistency():
    pyproject_text = Path("pyproject.toml").read_text(encoding="utf-8")
    assert 'py-modules = [' in pyproject_text
    assert '"main"' in pyproject_text
    assert "[tool.ruff]" in pyproject_text

    ci_compat = Path(".github/workflows/python-compatibility.yml").read_text(encoding="utf-8")
    assert '"3.9"' not in ci_compat
    assert "pytest" in ci_compat

    ci_release = Path(".github/workflows/build-and-release.yml").read_text(encoding="utf-8")
    assert '"3.9"' not in ci_release
