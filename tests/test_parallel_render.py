import pytest
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch
from domains.video.renderer import RenderJob, render_clip, run_batch_render, FFmpegError
from core.config import settings

@pytest.fixture
def mock_renderer_run():
    with patch("domains.video.renderer.FFmpegRenderer.run_ffmpeg") as mock:
        yield mock

@pytest.fixture
def mock_settings():
    original_max = settings.max_parallel_renders
    settings.max_parallel_renders = 2
    yield settings
    settings.max_parallel_renders = original_max

def test_render_job_dataclass():
    job = RenderJob(
        input_video=Path("in.mp4"),
        start_ts=10.0,
        duration=5.0,
        out_file=Path("out.mp4"),
        job_id="test-1"
    )
    assert job.job_id == "test-1"
    assert job.duration == 5.0
    assert isinstance(job.kwargs, dict)

def test_parallel_limit_respected(mock_renderer_run, mock_settings, tmp_path):
    """Testet, ob das Parallelitäts-Limit (Semaphore) eingehalten wird."""
    active_threads = []
    max_observed_parallel = 0
    lock = threading.Lock()

    def slow_render(cmd):
        nonlocal max_observed_parallel
        thread_id = threading.get_ident()
        with lock:
            active_threads.append(thread_id)
            max_observed_parallel = max(max_observed_parallel, len(active_threads))
        
        time.sleep(0.5) # Simuliere Arbeit
        
        with lock:
            active_threads.remove(thread_id)
        
        # Erstelle Dummy-Datei für Validierung
        out_path = Path(cmd[-1])
        out_path.write_text("dummy content")

    mock_renderer_run.side_effect = slow_render

    jobs = [
        RenderJob(Path("in.mp4"), 0, 1, tmp_path / f"out_{i}.mp4", job_id=str(i))
        for i in range(5)
    ]

    # Wir setzen max_parallel explizit auf 2
    run_batch_render(jobs, max_parallel=2)

    assert max_observed_parallel <= 2
    assert len(list(tmp_path.glob("out_*.mp4"))) == 5

def test_render_retry_logic(mock_renderer_run, tmp_path):
    """Testet den Retry-Mechanismus bei Fehlern."""
    call_count = 0

    def fail_once(cmd):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("FFmpeg temporary failure")
        out_path = Path(cmd[-1])
        out_path.write_text("some content") # Darf nicht leer sein

    mock_renderer_run.side_effect = fail_once

    from domains.video.renderer import render_with_retry
    job = RenderJob(Path("in.mp4"), 0, 1, tmp_path / "retry.mp4", max_retries=2)
    
    # Sollte beim zweiten Versuch klappen
    result = render_with_retry(job)
    
    assert result.exists()
    assert call_count == 2

def test_render_with_retry_fails_after_max(mock_renderer_run, tmp_path):
    """Testet, ob nach max_retries aufgegeben wird."""
    mock_renderer_run.side_effect = RuntimeError("Permanent Failure")

    from domains.video.renderer import render_with_retry
    job = RenderJob(Path("in.mp4"), 0, 1, tmp_path / "fail.mp4", max_retries=1)

    with pytest.raises(FFmpegError):
        render_with_retry(job)
    
    assert mock_renderer_run.call_count == 2 # Initial + 1 Retry

def test_batch_render_handles_partial_failures(mock_renderer_run, tmp_path):
    """Testet, ob das Batch-Rendering bei einzelnen Fehlern weitermacht."""
    def fail_job_2(cmd):
        if "out_1.mp4" in str(cmd[-1]):
            raise RuntimeError("Job 2 failed")
        out_path = Path(cmd[-1])
        out_path.write_text("success")

    mock_renderer_run.side_effect = fail_job_2

    jobs = [
        RenderJob(Path("in.mp4"), 0, 1, tmp_path / f"out_{i}.mp4", job_id=str(i), max_retries=0)
        for i in range(3)
    ]

    results = run_batch_render(jobs, max_parallel=3)

    assert len(results) == 2
    assert (tmp_path / "out_0.mp4").exists()
    assert not (tmp_path / "out_1.mp4").exists()
    assert (tmp_path / "out_2.mp4").exists()


def test_render_clip_falls_back_from_nvenc_to_libx264(mock_renderer_run, tmp_path):
    """Testet automatischen Fallback von h264_nvenc auf libx264 bei Laufzeitfehler."""
    seen_codecs = []

    def fail_nvenc_then_succeed(cmd):
        codec_idx = cmd.index("-c:v") + 1
        codec = cmd[codec_idx]
        seen_codecs.append(codec)
        if codec == "h264_nvenc":
            raise RuntimeError(
                "ffmpeg failed: Command failed with exit code 187 "
                "(OpenEncodeSessionEx failed: unsupported device)"
            )
        out_path = Path(cmd[-1])
        out_path.write_text("rendered with libx264")

    mock_renderer_run.side_effect = fail_nvenc_then_succeed

    job = RenderJob(
        input_video=Path("in.mp4"),
        start_ts=0.0,
        duration=5.0,
        out_file=tmp_path / "fallback.mp4",
        job_id="nvenc-fallback",
        kwargs={"video_codec": "h264_nvenc", "loudnorm": False},
    )

    result = render_clip(job)

    assert result == tmp_path / "fallback.mp4"
    assert result.exists()
    assert seen_codecs == ["h264_nvenc", "libx264"]
    assert job.kwargs["video_codec"] == "libx264"


def test_run_smart_pipeline_raises_when_batch_render_fails(tmp_path, monkeypatch):
    """Testet, dass run_smart_pipeline nicht mehr mit Exit 0 endet, wenn Clips fehlen."""
    import json
    import video_highlight_pipeline_smart as pipeline

    video_path = tmp_path / "input.mp4"
    video_path.write_bytes(b"fake")
    srt_path = tmp_path / "input.srt"
    srt_path.write_text("1\n00:00:00,000 --> 00:00:05,000\nHallo\n", encoding="utf-8")
    json_path = tmp_path / "input.json"
    json_path.write_text(json.dumps({"segments": []}), encoding="utf-8")
    spans_json = tmp_path / "reel_spans.json"
    spans_json.write_text(
        json.dumps([{"index": 1, "start": 0.0, "end": 30.0, "title": "Test"}]),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"

    monkeypatch.setattr(pipeline, "probe_wh", lambda p: (1920, 1080))
    monkeypatch.setattr(pipeline, "probe_duration", lambda p: 60.0)
    monkeypatch.setattr(
        pipeline,
        "prepare_render_job",
        lambda **kwargs: RenderJob(video_path, 0.0, 10.0, out_dir / "clip_01.mp4", job_id="1"),
    )
    monkeypatch.setattr(pipeline, "run_batch_render", lambda jobs: [])

    with pytest.raises(RuntimeError, match="0/1 Clips erfolgreich gerendert"):
        pipeline.run_smart_pipeline(
            video_path=video_path,
            spans_json=spans_json,
            srt_input=srt_path,
            transcription_json=json_path,
            out_dir=out_dir,
        )


def test_prepare_render_job_skips_tracking_when_skip_existing_and_file_present(tmp_path):
    from domains.highlights.parser import Highlight
    from domains.transcription.processor import SubtitleProcessor
    from domains.video.renderer import FFmpegRenderer
    from video_highlight_pipeline_smart import prepare_render_job

    existing = tmp_path / "predigt_03_Test_Titel.mp4"
    existing.write_bytes(b"already rendered")

    class FailIfCalledTracker:
        def robust_start_center(self, *args, **kwargs):
            raise AssertionError("Tracker darf bei skip_existing nicht laufen")

        def compute_face_centers(self, *args, **kwargs):
            raise AssertionError("Tracker darf bei skip_existing nicht laufen")

    job = prepare_render_job(
        idx=3,
        h=Highlight(start=10.0, end=30.0, label="Test Titel", finalized=True),
        video_path=tmp_path / "in.mp4",
        out_dir=tmp_path,
        json_path=None,
        temp_dir_path=tmp_path,
        src_w=1920,
        src_h=1080,
        target_w=1080,
        target_h=1920,
        renderer=FFmpegRenderer(),
        tracker=FailIfCalledTracker(),
        sub_processor=SubtitleProcessor(),
        music_file=None,
        subtitles_path=None,
        prefix="predigt_",
        skip_existing=True,
    )
    assert job.skip_existing is True
    assert job.out_file == existing


def test_run_smart_pipeline_uses_clip_index_for_filename_and_isolated_work_dir(
    tmp_path, monkeypatch
):
    import json
    import video_highlight_pipeline_smart as pipeline

    video_path = tmp_path / "sermon.mp4"
    video_path.write_bytes(b"fake")
    srt_path = tmp_path / "sermon.srt"
    srt_path.write_text("1\n00:00:00,000 --> 00:00:35,000\nHallo\n", encoding="utf-8")
    spans_json = tmp_path / "tmp_span_3.json"
    spans_json.write_text(
        json.dumps(
            {
                "highlights": [
                    {
                        "title": "Starker Titel",
                        "start": 0.0,
                        "end": 25.0,
                        "reason": "Batch clip",
                        "finalized": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_reels"
    captured_jobs = []

    monkeypatch.setattr(pipeline, "probe_wh", lambda p: (1920, 1080))
    monkeypatch.setattr(pipeline, "probe_duration", lambda p: 60.0)
    monkeypatch.setattr(pipeline.settings, "blur_bg", True)

    def fake_batch(jobs):
        captured_jobs.extend(jobs)
        return [j.out_file for j in jobs]

    monkeypatch.setattr(pipeline, "run_batch_render", fake_batch)

    pipeline.run_smart_pipeline(
        video_path=video_path,
        spans_json=spans_json,
        srt_input=srt_path,
        out_dir=out_dir,
        force_rebuild=False,
        prefix="predigt_",
        clip_index=3,
    )

    assert len(captured_jobs) == 1
    assert captured_jobs[0].out_file.name == "predigt_03_Starker_Titel.mp4"
    assert captured_jobs[0].out_file.parent == out_dir / "sermon" / "deliverables"
    assert captured_jobs[0].staging_dir == out_dir / "sermon" / "work" / "03_render"
    assert captured_jobs[0].skip_existing is True
    assert (out_dir / "sermon" / "work" / "03_render" / "render_plan_clip_03.json").exists()


def test_batch_render_clip_calls_in_process_with_clean_prefix_and_clip_index(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    import batch_reels

    captured = {}

    def fake_run_smart_pipeline(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(batch_reels, "run_smart_pipeline", fake_run_smart_pipeline)

    item = {
        "idx": 4,
        "start": 10.0,
        "end": 30.0,
        "title": "Mein Clip",
        "finalized": True,
        "final_srt_arg": str(tmp_path / "clip.srt"),
        "final_json_arg": str(tmp_path / "clip.json"),
    }
    args = SimpleNamespace(dry_run=False, force=False, music_dir=None)

    batch_reels.render_clip(
        item,
        tmp_path / "video.mp4",
        tmp_path / "reels",
        tmp_path,
        "predigt",
        args,
    )

    assert captured["prefix"] == "predigt_"
    assert captured["clip_index"] == 4
    assert captured["force_rebuild"] is False
    assert not (tmp_path / "tmp_span_4.json").exists()


def test_execute_render_orchestration_continues_when_one_clip_fails(
    tmp_path, monkeypatch
):
    import json
    from types import SimpleNamespace
    import batch_reels

    spans_path = tmp_path / "reel_spans.json"
    spans_path.write_text(
        json.dumps(
            [
                {"start": 10.0, "end": 30.0, "title": "Clip 1", "finalized": True},
                {"start": 40.0, "end": 60.0, "title": "Clip 2", "finalized": True},
            ]
        ),
        encoding="utf-8",
    )
    predigt_srt = tmp_path / "predigt.srt"
    predigt_srt.write_text(
        "1\n00:00:10,000 --> 00:01:00,000\nHallo Welt.\n", encoding="utf-8"
    )
    summ_dir = tmp_path / "summ"
    out_reels = tmp_path / "out"
    summ_dir.mkdir()
    out_reels.mkdir()

    seen = []

    def flaky_render(item, vid, reels_out, summ_dir, stem, args):
        seen.append(item["idx"])
        if item["idx"] == 1:
            raise RuntimeError("Clip 1 crashed")

    monkeypatch.setattr(batch_reels, "probe_media_duration", lambda path: 120.0)
    monkeypatch.setattr(batch_reels, "render_clip", flaky_render)

    args = SimpleNamespace(confirm_subtitles=False, dry_run=False, music_dir=None)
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

    assert sorted(seen) == [1, 2]
