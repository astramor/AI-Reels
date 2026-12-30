import json
from pathlib import Path
from unittest.mock import patch

import pytest

from core.commands import CancelledError, CancelToken
from core.config import Settings, settings as global_settings
from core.service import PipelineEvent, PipelineService
from domains.video.renderer import FFmpegRenderer, RenderJob, render_with_retry, run_batch_render


def test_ffmpeg_renderer_uses_injected_settings_without_reading_global():
    custom = Settings(
        ffmpeg_crf=24,
        ffmpeg_preset="fast",
        ffmpeg_audio_bitrate="128k",
        audio_denoise=False,
    )
    renderer = FFmpegRenderer(settings_obj=custom)
    cmd = renderer.build_ffmpeg_cmd(
        input_video=Path("in.mp4"),
        start_ts=0.0,
        duration=15.0,
        out_file=Path("out.mp4"),
        loudnorm=True,
    )
    assert cmd[cmd.index("-crf") + 1] == "24"
    assert cmd[cmd.index("-preset") + 1] == "fast"
    assert cmd[cmd.index("-b:a") + 1] == "128k"
    assert "afftdn" not in cmd[cmd.index("-af") + 1]


def test_render_with_retry_aborts_immediately_on_cancel_without_retry_storm(tmp_path):
    token = CancelToken(run_id="cancel-test")
    staging = tmp_path / "work" / "03_render"
    deliverables = tmp_path / "deliverables"
    staging.mkdir(parents=True)
    deliverables.mkdir(parents=True)

    attempts = []

    def fake_streaming(self, cmd, *, duration_sec=None, on_progress=None, on_log=None, cancel_token=None):
        attempts.append(cmd)
        part = Path(cmd[-1])
        part.write_bytes(b"partial-encode")
        if on_progress:
            on_progress(25.0)
        token.cancel(terminate_processes=False)
        raise CancelledError("cancelled mid-encode")

    progress_seen = []
    job = RenderJob(
        input_video=tmp_path / "in.mp4",
        start_ts=0.0,
        duration=20.0,
        out_file=deliverables / "reel_01_Test.mp4",
        job_id="reel_01",
        max_retries=3,
        staging_dir=staging,
        cancel_token=token,
        on_progress=progress_seen.append,
    )

    with patch.object(FFmpegRenderer, "run_ffmpeg_streaming", fake_streaming):
        with pytest.raises(CancelledError):
            render_with_retry(job)

    assert len(attempts) == 1
    assert progress_seen == [25.0]
    assert not (deliverables / "reel_01_Test.mp4").exists()
    assert list(staging.glob("*.part.mp4")) == []


def test_run_batch_render_propagates_cancelled_error_and_uses_isolated_semaphore(tmp_path):
    token = CancelToken(run_id="batch-cancel")
    token.cancel(terminate_processes=False)
    job = RenderJob(
        input_video=tmp_path / "in.mp4",
        start_ts=0.0,
        duration=10.0,
        out_file=tmp_path / "out.mp4",
        job_id="1",
        cancel_token=token,
    )
    with pytest.raises(CancelledError):
        run_batch_render([job], max_parallel=1, cancel_token=token)


def test_pipeline_service_isolates_settings_from_global():
    original_crf = global_settings.ffmpeg_crf
    custom = Settings(ffmpeg_crf=27, target_count=3)
    svc = PipelineService(settings_obj=custom)

    svc.settings.ffmpeg_crf = 29
    assert global_settings.ffmpeg_crf == original_crf
    assert custom.ffmpeg_crf == 27


def test_pipeline_service_save_edited_spans_syncs_json_captions_and_preview(tmp_path):
    video = tmp_path / "sermon.mp4"
    video.write_bytes(b"fake-video")
    svc = PipelineService(settings_obj=Settings(span_min=15, max_window=60.0))
    ws = svc.open_workspace(video, out_root=tmp_path / "output")

    edited = [
        {
            "reel_id": "reel_01",
            "start": "00:00:10.000",
            "end": "00:00:32.000",
            "title": "Neuer starker Titel!",
            "monday": {"headline": "Montag Neu", "body": "Neuer Montagstext #Test"},
            "friday": {"headline": "Freitag Neu", "body": "Neuer Freitagstext #Test"},
            "finalized": True,
        }
    ]
    paths = svc.save_edited_spans(ws, edited)

    saved_spans = json.loads(paths["spans_json"].read_text(encoding="utf-8"))
    assert len(saved_spans) == 1
    assert saved_spans[0]["reel_id"] == "reel_01"
    assert saved_spans[0]["filename"] == "reel_01_Neuer_starker_Titel.mp4"

    md_text = paths["captions_md"].read_text(encoding="utf-8")
    assert "### Reel 1: Neuer starker Titel!" in md_text
    assert "**Video:** `reel_01_Neuer_starker_Titel.mp4`" in md_text
    assert "Neuer Montagstext" in md_text

    assert paths["preview_html"].exists()
    assert "../../deliverables/reel_01_Neuer_starker_Titel.mp4" in paths["preview_html"].read_text(
        encoding="utf-8"
    )


def test_pipeline_service_selective_single_reel_rerender_preserves_other_deliverables(
    tmp_path, monkeypatch
):
    video = tmp_path / "sermon.mp4"
    video.write_bytes(b"fake-video")
    events: list[PipelineEvent] = []
    svc = PipelineService(
        settings_obj=Settings(blur_bg=True, span_min=15, max_window=60.0),
        event_callback=events.append,
    )
    ws = svc.open_workspace(video, out_root=tmp_path / "output")

    spans = [
        {
            "reel_id": "reel_01",
            "filename": "reel_01_First.mp4",
            "start": "00:00:05.000",
            "end": "00:00:25.000",
            "title": "First!",
            "monday": {"headline": "M1", "body": "B1"},
            "friday": {"headline": "F1", "body": "B1"},
            "finalized": True,
        },
        {
            "reel_id": "reel_02",
            "filename": "reel_02_Second.mp4",
            "start": "00:00:35.000",
            "end": "00:00:57.000",
            "title": "Second!",
            "monday": {"headline": "M2", "body": "B2"},
            "friday": {"headline": "F2", "body": "B2"},
            "finalized": True,
        },
    ]
    svc.save_edited_spans(ws, spans)

    # Pre-existing reel_01 must remain untouched when only reel_02 is re-rendered
    existing_reel_1 = ws.deliverables_dir / "reel_01_First.mp4"
    existing_reel_1.write_bytes(b"keep-reel-1")

    rendered_job_ids = []

    def fake_batch_render(jobs, max_parallel=None, *, cancel_token=None):
        out = []
        for j in jobs:
            rendered_job_ids.append(j.job_id)
            if j.on_progress:
                j.on_progress(50.0)
                j.on_progress(100.0)
            j.out_file.parent.mkdir(parents=True, exist_ok=True)
            j.out_file.write_bytes(b"new-reel-2")
            out.append(j.out_file)
        return out

    monkeypatch.setattr("core.service.probe_wh", lambda p: (1920, 1080))
    monkeypatch.setattr("core.service.run_batch_render", fake_batch_render)

    outputs = svc.render_reels(video, ws, reel_ids=["reel_02"])
    assert [p.name for p in outputs] == ["reel_02_Second.mp4"]
    assert rendered_job_ids == ["reel_02"]
    assert existing_reel_1.read_bytes() == b"keep-reel-1"
    assert (ws.deliverables_dir / "reel_02_Second.mp4").read_bytes() == b"new-reel-2"

    progress_events = [e for e in events if e.stage == "render" and e.status == "progress"]
    assert [e.pct for e in progress_events] == [50.0, 100.0]
    assert all(e.reel_id == "reel_02" for e in progress_events)


def test_generate_reel_spans_preserves_fallback_and_caps_timeout(tmp_path, monkeypatch):
    import build_highlight_spans as spans_mod
    import srt_summarizer_local as summ_mod
    from core.llm_client import UnifiedLLM
    from domains.highlights.pipeline import SummarizerRequest, generate_reel_spans

    monkeypatch.delenv("LLM_TIMEOUT", raising=False)
    monkeypatch.setattr(summ_mod, "load_dotenv_into_environ", lambda *a, **kw: {})

    srt_file = tmp_path / "sermon.srt"
    srt_file.write_text("1\n00:00:00,000 --> 00:00:05,000\nHallo Welt.\n", encoding="utf-8")
    work_dir = tmp_path / "work"
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "llm_provider: ollama\nllm_fallback_provider: llama-server\nllm_timeout: 60.0\n",
        encoding="utf-8",
    )

    # 1. Verify real UnifiedLLM fallback behavior through srt_summarizer_local.run
    captured_confs = []
    calls = []

    class RecordingFallbackLLM(UnifiedLLM):
        def __init__(self, conf):
            captured_confs.append(dict(conf))
            super().__init__(conf)

        def _chat_with_provider(self, provider, sys_p, user_p, **kwargs):
            calls.append(provider)
            if provider == self.provider:
                raise RuntimeError("primary down")
            return "fallback-ok"

    monkeypatch.setattr(summ_mod, "UnifiedLLM", RecordingFallbackLLM)
    monkeypatch.setattr(spans_mod, "run_span_builder", lambda req: None)

    captured_real_llm = []
    orig_init = RecordingFallbackLLM.__init__

    def spy_init(self, conf):
        orig_init(self, conf)
        captured_real_llm.append(self)

    monkeypatch.setattr(RecordingFallbackLLM, "__init__", spy_init)
    monkeypatch.setattr(summ_mod, "srt_items", lambda _p: [])

    real_run = summ_mod.run

    def wrapped_summ_run(req):
        try:
            real_run(req)
        except ValueError:
            # Expected because mocked srt_items returned empty
            pass
        (work_dir / "highlights.json").write_text("[]", encoding="utf-8")
        (work_dir / "sermon_predigt.srt").write_text(srt_file.read_text(encoding="utf-8"), encoding="utf-8")

    monkeypatch.setattr(summ_mod, "run", wrapped_summ_run)

    settings_obj = Settings(
        llm_provider="ollama",
        llm_fallback_provider="llama-server",
        llm_timeout=60.0,
        summarizer_timeout=900,
    )
    generate_reel_spans(
        srt_input=srt_file,
        work_dir=work_dir,
        settings_obj=settings_obj,
        config_path=str(cfg_file),
        force_rebuild=True,
    )

    assert captured_confs, "UnifiedLLM sollte mit einer Config initialisiert worden sein"
    conf = captured_confs[0]
    assert conf.get("llm_provider_explicit") is False
    assert conf.get("model_explicit") is False
    assert conf["llm_timeout"] == 60.0
    # Real UnifiedLLM fallback succeeds (local -> local does not need cloud opt-in)
    assert captured_real_llm[0].chat("sys", "user") == "fallback-ok"
    assert calls == ["ollama", "llama-server"]

    # 2. req_timeout < base_timeout must use the smaller request timeout
    captured_confs.clear()
    try:
        real_run(
            SummarizerRequest(
                srt=str(srt_file),
                out_dir=str(work_dir),
                config=str(cfg_file),
                timeout=30,
                llm_provider="ollama",
                provider_explicit=False,
            )
        )
    except ValueError:
        pass
    assert captured_confs[-1]["llm_timeout"] == 30.0

    # 3. build_highlight_spans.apply_cli_model_overrides respects explicit=False and allow_cloud_fallback
    from types import SimpleNamespace

    span_conf = spans_mod.apply_cli_model_overrides(
        {},
        SimpleNamespace(
            llm_provider="ollama",
            llm_model=None,
            gemini_model=None,
            gemini_api_key=None,
            openrouter_api_key=None,
            openai_api_key=None,
            provider_explicit=False,
            model_explicit=False,
            allow_cloud_fallback=True,
        ),
    )
    assert span_conf["llm_provider_explicit"] is False
    assert span_conf["allow_cloud_fallback"] is True


def test_summarizer_and_span_builder_honor_env_allow_cloud_fallback_and_llm_timeout(
    tmp_path, monkeypatch
):
    import build_highlight_spans as spans_mod
    import srt_summarizer_local as summ_mod
    from types import SimpleNamespace
    from domains.highlights.pipeline import SummarizerRequest

    srt_file = tmp_path / "sermon.srt"
    srt_file.write_text("1\n00:00:00,000 --> 00:00:05,000\nHallo Welt.\n", encoding="utf-8")
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("llm_provider: ollama\nllm_timeout: null\n", encoding="utf-8")

    monkeypatch.setenv("ALLOW_CLOUD_FALLBACK", "true")
    monkeypatch.setenv("LLM_TIMEOUT", "25")

    seen_confs = []

    class DummyLLM:
        provider = "ollama"
        model = "qwen"
        is_cloud_llm = False

        def __init__(self, conf):
            seen_confs.append(dict(conf))

    monkeypatch.setattr(summ_mod, "UnifiedLLM", DummyLLM)
    monkeypatch.setattr(summ_mod, "srt_items", lambda _p: [])
    try:
        summ_mod.run(
            SummarizerRequest(
                srt=str(srt_file),
                out_dir=str(tmp_path / "work"),
                config=str(cfg_file),
                timeout=900,
                provider_explicit=False,
            )
        )
    except ValueError:
        pass
    assert seen_confs[0]["allow_cloud_fallback"] is True
    assert seen_confs[0]["llm_timeout"] == 25.0

    span_confs = []

    class SpanDummyLLM:
        provider = "ollama"
        model = "qwen"
        is_cloud_llm = False

        def __init__(self, conf):
            span_confs.append(dict(conf))

    monkeypatch.setattr(spans_mod, "UnifiedLLM", SpanDummyLLM)
    monkeypatch.setattr(spans_mod, "load_dotenv_into_environ", lambda *a, **kw: {})
    monkeypatch.setattr(spans_mod, "load_srt", lambda _p: [])
    hl_file = tmp_path / "highlights.json"
    hl_file.write_text("[]", encoding="utf-8")
    spans_mod.run_span_builder(
        SimpleNamespace(
            highlights=str(hl_file),
            srt=str(srt_file),
            out_md=str(tmp_path / "spans.md"),
            out_json=str(tmp_path / "spans.json"),
            captions_out=None,
            preview_out=None,
            transcription_json=None,
            target_count=6,
            target_min=15,
            target_max=32,
            span_target_min=None,
            span_target_max=None,
            min_gap_sec=75,
            spelling_mode=None,
            llm_titles=False,
            no_llm=False,
            config=str(cfg_file),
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
            force=False,
            allow_cloud_fallback=None,
        )
    )
    assert span_confs[0]["allow_cloud_fallback"] is True
    assert span_confs[0]["llm_timeout"] == 25.0


def test_ui_provider_override_marks_explicit(tmp_path):
    from ui.job_manager import JobManager

    input_dir = tmp_path / "input"
    out_root = tmp_path / "output"
    input_dir.mkdir()
    out_root.mkdir()

    seen = {}

    def fake_worker(service: PipelineService, _req: dict):
        seen["provider"] = service.settings.llm_provider
        seen["explicit"] = getattr(service.settings, "llm_provider_explicit", None)
        return {"run_name": "test"}

    mgr = JobManager(
        input_dir=input_dir,
        out_root=out_root,
        base_settings=Settings(llm_provider="ollama"),
        job_runner=fake_worker,
    )
    rec = mgr.start_job({"video_name": "a.mp4", "mode": "editorial", "llm_provider": "gemini"})
    import time

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and rec.status == "running":
        time.sleep(0.02)

    assert rec.status == "completed"
    assert seen["provider"] == "gemini"
    assert seen["explicit"] is True


def test_curate_and_cut_rebuilds_when_config_hash_changes(tmp_path, monkeypatch):
    video = tmp_path / "sermon.mp4"
    video.write_bytes(b"fake-video")
    srt_file = tmp_path / "sermon.srt"
    srt_file.write_text("1\n00:00:00,000 --> 00:00:05,000\nHallo.\n", encoding="utf-8")

    calls = []

    def fake_generate_reel_spans(**kwargs):
        calls.append(bool(kwargs.get("force_rebuild")))
        work_dir = Path(kwargs["work_dir"])
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "highlights.json").write_text("[]", encoding="utf-8")
        (work_dir / "reel_spans.json").write_text("[]", encoding="utf-8")
        return {"captions_md": None}

    monkeypatch.setattr("core.service.generate_reel_spans", fake_generate_reel_spans)

    svc_v1 = PipelineService(settings_obj=Settings(llm_provider="ollama", target_count=4))
    ws = svc_v1.open_workspace(video, out_root=tmp_path / "output")
    svc_v1.curate_and_cut(ws, srt_input=srt_file)
    assert calls == [False]

    # Same config -> stage is fresh, LLM call skipped completely
    svc_v1.curate_and_cut(ws, srt_input=srt_file)
    assert calls == [False]

    # Changed target_count -> stage stale, force_rebuild=True passed
    svc_v2 = PipelineService(settings_obj=Settings(llm_provider="ollama", target_count=6))
    svc_v2.curate_and_cut(ws, srt_input=srt_file)
    assert calls == [False, True]


def test_curate_and_cut_preserves_manual_edits_unless_forced(tmp_path, monkeypatch):
    video = tmp_path / "sermon.mp4"
    video.write_bytes(b"fake-video")
    srt_file = tmp_path / "sermon.srt"
    srt_file.write_text("1\n00:00:00,000 --> 00:00:05,000\nHallo.\n", encoding="utf-8")

    calls = []

    def fake_generate_reel_spans(**kwargs):
        calls.append(bool(kwargs.get("force_rebuild")))
        return {"captions_md": None}

    monkeypatch.setattr("core.service.generate_reel_spans", fake_generate_reel_spans)

    events = []
    svc = PipelineService(
        settings_obj=Settings(llm_provider="ollama", target_count=6, span_min=15, max_window=60.0),
        event_callback=events.append,
    )
    ws = svc.open_workspace(video, out_root=tmp_path / "output")
    svc.save_edited_spans(
        ws,
        [
            {
                "reel_id": "reel_01",
                "start": "00:00:05.000",
                "end": "00:00:25.000",
                "title": "Manueller Titel",
                "monday": {"headline": "M", "body": "B"},
                "friday": {"headline": "F", "body": "B"},
                "finalized": True,
            }
        ],
    )

    res = svc.curate_and_cut(ws, srt_input=srt_file)
    assert calls == []
    assert res["spans"][0]["title"] == "Manueller Titel"
    assert any(e.stage == "editorial" and e.status == "warning" for e in events)

    # Explicit force=True overrides manual edit guard
    svc.curate_and_cut(ws, srt_input=srt_file, force=True)
    assert calls == [True]


def test_transcribe_rebuilds_when_whisper_model_changes(tmp_path, monkeypatch):
    video = tmp_path / "sermon.mp4"
    video.write_bytes(b"fake-video")

    calls = []

    def fake_streaming(cmd, **_kwargs):
        calls.append(cmd)
        out_dir = Path(cmd[cmd.index("--output_dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{video.stem}.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\nHi\n", encoding="utf-8")
        (out_dir / f"{video.stem}.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr("core.service.run_command_streaming", fake_streaming)

    svc_v1 = PipelineService(settings_obj=Settings(whisper_model="small"))
    ws = svc_v1.open_workspace(video, out_root=tmp_path / "output")
    svc_v1.transcribe(video, ws)
    assert len(calls) == 1

    # Same whisper model -> fresh, reused
    svc_v1.transcribe(video, ws)
    assert len(calls) == 1

    # Different whisper model -> stale, re-runs
    svc_v2 = PipelineService(settings_obj=Settings(whisper_model="large-v3"))
    svc_v2.transcribe(video, ws)
    assert len(calls) == 2
