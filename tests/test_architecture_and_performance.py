import json
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import srt

import build_highlight_spans
import core.llm_client as llm_client
import core.prompts as prompts
from core.config import settings
from core.llm_client import UnifiedLLM
from domains.llm.summarizer import SermonSummarizer
from domains.video.renderer import (
    EBU_R128_AUDIO_FILTER_CHAIN,
    FFmpegError,
    FFmpegRenderer,
    RenderJob,
    render_clip,
)


def test_prompts_are_single_source_of_truth_from_core_prompts():
    assert build_highlight_spans.SCORE_SYSTEM_PROMPT is prompts.SCORE_SYSTEM_PROMPT
    assert build_highlight_spans.SCORE_USER_PROMPT is prompts.SCORE_USER_PROMPT
    assert (
        build_highlight_spans.OLLAMA_PROMPT_TABLOID_TRANSFORM
        is prompts.OLLAMA_PROMPT_TABLOID_TRANSFORM
    )
    assert (
        build_highlight_spans.GEMINI_BATCH_SYSTEM_PROMPT
        is prompts.GEMINI_BATCH_SYSTEM_PROMPT
    )


def test_ollama_uses_non_zero_keep_alive_and_16k_context(monkeypatch):
    recorded_kwargs = []

    class FakeOllamaClient:
        def __init__(self, host, timeout=None):
            self.host = host
            self.timeout = timeout

        def chat(self, **kwargs):
            recorded_kwargs.append(kwargs)
            return {"message": {"content": "ok"}}

    monkeypatch.setattr(llm_client, "OllamaClient", FakeOllamaClient)
    llm = UnifiedLLM({"llm_provider": "ollama", "ollama_model": "qwen2.5:14b"})
    assert llm.chat("sys", "user") == "ok"
    assert recorded_kwargs[0]["keep_alive"] == "5m"
    assert recorded_kwargs[0]["options"]["num_ctx"] == 16384


def test_renderer_fast_blur_loudnorm_toggle_and_libx264_default():
    renderer = FFmpegRenderer()

    cmd_blur = renderer.build_ffmpeg_cmd(
        input_video=Path("in.mp4"),
        start_ts=0.0,
        duration=15.0,
        out_file=Path("out.mp4"),
        target_w=1080,
        target_h=1920,
        blur_bg=True,
        loudnorm=False,
    )
    assert cmd_blur[cmd_blur.index("-c:v") + 1] == "libx264"
    assert "-pix_fmt" in cmd_blur
    vf = cmd_blur[cmd_blur.index("-vf") + 1]
    assert "scale=270:480" in vf
    assert "gblur=sigma=5:steps=2" in vf
    assert "unsharp" not in vf
    assert "-af" not in cmd_blur

    cmd_loud = renderer.build_ffmpeg_cmd(
        input_video=Path("in.mp4"),
        start_ts=0.0,
        duration=15.0,
        out_file=Path("out.mp4"),
        loudnorm=True,
    )
    assert EBU_R128_AUDIO_FILTER_CHAIN in cmd_loud[cmd_loud.index("-af") + 1]


def test_summarizer_resumes_from_summary_and_stage1_checkpoints(tmp_path):
    srt_path = tmp_path / "sermon.srt"
    subs = [
        srt.Subtitle(
            index=1,
            start=timedelta(seconds=0),
            end=timedelta(seconds=35),
            content="Eine inspirierende Predigt mit klarer Botschaft.",
        )
    ]
    srt_path.write_text(srt.compose(subs), encoding="utf-8")

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "summary.md").write_text("Cached summary", encoding="utf-8")
    (out_dir / "highlights_stage1_parsed.json").write_text(
        json.dumps(
            {
                "highlights": [
                    {
                        "title": "Cached Stage 1",
                        "start": 0.0,
                        "end": 30.0,
                        "reason": "Strong",
                        "hook": "Hook",
                        "confidence": 0.9,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    summarizer = SermonSummarizer(settings)
    chat_calls = []
    json_calls = []

    def fail_if_summary_called(sys_p, user_p, temp=0.1):
        chat_calls.append(user_p)
        raise AssertionError("Summary LLM should not be called when summary.md exists")

    def fake_chat_json(sys_p, user_p, temp=0.2):
        json_calls.append(sys_p)
        return json.dumps(
            {
                "highlights": [
                    {
                        "title": "Curated Clip",
                        "start": 0.0,
                        "end": 30.0,
                        "reason": "Strong",
                        "hook": "Hook",
                        "confidence": 0.95,
                    }
                ]
            }
        )

    summarizer.chat = fail_if_summary_called
    summarizer.chat_json = fake_chat_json

    res = summarizer.process(str(srt_path), str(out_dir), max_highlights=1)
    assert res["highlights_path"].exists()
    assert chat_calls == []
    assert len(json_calls) == 1


def test_render_clip_atomic_cleanup_on_failure_and_skip_existing(tmp_path):
    out_file = tmp_path / "clip_01.mp4"
    job = RenderJob(
        input_video=tmp_path / "in.mp4",
        start_ts=0.0,
        duration=10.0,
        out_file=out_file,
        job_id="1",
    )

    def write_partial_and_fail(cmd):
        part_path = Path(cmd[-1])
        part_path.write_bytes(b"corrupt partial data")
        raise RuntimeError("ffmpeg crashed mid-render")

    with patch("domains.video.renderer.FFmpegRenderer.run_ffmpeg", side_effect=write_partial_and_fail):
        with pytest.raises(FFmpegError):
            render_clip(job)

    assert not out_file.exists()
    assert list(tmp_path.glob("*.part.mp4")) == []

    # Existing clip with skip_existing=True should not invoke ffmpeg
    out_file.write_bytes(b"valid mp4")
    skip_job = RenderJob(
        input_video=tmp_path / "in.mp4",
        start_ts=0.0,
        duration=10.0,
        out_file=out_file,
        job_id="2",
        skip_existing=True,
    )
    with patch("domains.video.renderer.FFmpegRenderer.run_ffmpeg") as mock_ffmpeg:
        returned = render_clip(skip_job)
        assert returned == out_file
        mock_ffmpeg.assert_not_called()
