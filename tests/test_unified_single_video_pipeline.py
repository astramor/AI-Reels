import json
from pathlib import Path

from core.config import Settings
from domains.highlights.pipeline import generate_reel_spans
from domains.video.renderer import RenderJob


def test_generate_reel_spans_runs_unified_summarizer_and_span_builder(tmp_path, monkeypatch):
    import build_highlight_spans as spans_mod
    import srt_summarizer_local as summ_mod

    srt_file = tmp_path / "sermon.srt"
    srt_file.write_text("1\n00:00:00,000 --> 00:00:30,000\nHallo Gemeinde.\n", encoding="utf-8")
    work_dir = tmp_path / "work"
    calls = []

    def fake_summ_run(args):
        calls.append(("summarizer", args.llm_provider, args.model))
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "highlights.json").write_text('{"highlights": []}', encoding="utf-8")
        (out / "summary.md").write_text("Kurze Summary", encoding="utf-8")
        Path(args.export_sermon_srt).write_text(srt_file.read_text(encoding="utf-8"), encoding="utf-8")

    def fake_span_run(args):
        calls.append(("span_builder", args.llm_provider, args.llm_model))
        out = Path(args.out_md).parent
        Path(args.out_md).write_text("- [00:00:00.000 -> 00:00:25.000] Titel!\n", encoding="utf-8")
        Path(args.out_json).write_text(
            json.dumps([{"start": 0.0, "end": 25.0, "title": "Titel!", "finalized": True}]),
            encoding="utf-8",
        )
        (out / "reels_content.md").write_text("### Reel 1\n", encoding="utf-8")
        (out / "preview.html").write_text("<html></html>", encoding="utf-8")
        (out / "transcription_corrected.json").write_text('{"segments": []}', encoding="utf-8")

    monkeypatch.setattr(summ_mod, "run", fake_summ_run)
    monkeypatch.setattr(spans_mod, "run_span_builder", fake_span_run)

    s = Settings(
        llm_provider="openrouter",
        openrouter_model="deepseek/deepseek-v4.1-flash-1017",
    )
    res = generate_reel_spans(
        srt_input=srt_file,
        work_dir=work_dir,
        settings_obj=s,
        force_rebuild=True,
    )

    assert calls == [
        ("summarizer", "openrouter", "deepseek/deepseek-v4.1-flash-1017"),
        ("span_builder", "openrouter", "deepseek/deepseek-v4.1-flash-1017"),
    ]
    assert res["spans_json"] == work_dir / "reel_spans.json"
    assert res["captions_md"] == work_dir / "reels_content.md"
    assert res["preview_html"] == work_dir / "preview.html"
    assert res["corrected_json"] == work_dir / "transcription_corrected.json"


def test_run_smart_pipeline_uses_unified_spans_and_mirrors_captions_and_corrected_json(
    tmp_path, monkeypatch
):
    import video_highlight_pipeline_smart as pipeline

    video_path = tmp_path / "sermon.mp4"
    video_path.write_bytes(b"fake")
    srt_path = tmp_path / "sermon.srt"
    srt_path.write_text("1\n00:00:00,000 --> 00:00:30,000\nHallo Welt.\n", encoding="utf-8")
    out_dir = tmp_path / "out_clips"
    seen_json_paths = []

    def fake_generate_reel_spans(
        *,
        srt_input,
        work_dir,
        settings_obj,
        transcription_json,
        force_rebuild,
        captions_out=None,
        preview_out=None,
    ):
        work_dir.mkdir(parents=True, exist_ok=True)
        spans_json = work_dir / "reel_spans.json"
        spans_json.write_text(
            json.dumps([{"start": 0.0, "end": 22.0, "title": "Einheitlich!", "finalized": True}]),
            encoding="utf-8",
        )
        captions_md = Path(captions_out) if captions_out else (work_dir / "reels_content.md")
        captions_md.parent.mkdir(parents=True, exist_ok=True)
        captions_md.write_text("### Reel 1: Einheitlich!\n", encoding="utf-8")
        preview_html = Path(preview_out) if preview_out else (work_dir / "preview.html")
        preview_html.parent.mkdir(parents=True, exist_ok=True)
        preview_html.write_text("<html>preview</html>", encoding="utf-8")
        corrected_json = work_dir / "transcription_corrected.json"
        corrected_json.write_text('{"segments": []}', encoding="utf-8")
        return {
            "spans_json": spans_json,
            "spans_md": None,
            "captions_md": captions_md,
            "preview_html": preview_html,
            "corrected_json": corrected_json,
            "sermon_srt": srt_input,
            "summary_md": None,
        }

    monkeypatch.setattr(pipeline, "generate_reel_spans", fake_generate_reel_spans)
    monkeypatch.setattr(pipeline, "probe_wh", lambda p: (1920, 1080))
    monkeypatch.setattr(pipeline, "probe_duration", lambda p: 60.0)

    def fake_prepare(**kwargs):
        seen_json_paths.append(kwargs["json_path"])
        return RenderJob(video_path, 0.0, 22.0, out_dir / "clip_01.mp4", job_id="1")

    monkeypatch.setattr(pipeline, "prepare_render_job", fake_prepare)
    monkeypatch.setattr(pipeline, "run_batch_render", lambda jobs: [j.out_file for j in jobs])

    pipeline.run_smart_pipeline(
        video_path=video_path,
        srt_input=srt_path,
        out_dir=out_dir,
    )

    assert (out_dir / "sermon" / "deliverables" / "reels_content.md").exists()
    assert (out_dir / "sermon" / "work" / "review" / "preview.html").exists()
    assert not (out_dir / "sermon" / "deliverables" / "preview.html").exists()
    assert seen_json_paths and seen_json_paths[0].name == "transcription_corrected.json"


def test_run_reel_sh_delegates_to_main_py():
    content = Path("run_reel.sh").read_text(encoding="utf-8")
    assert "main.py" in content
    assert "--spans_md" not in content
