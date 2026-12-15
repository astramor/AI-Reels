import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import build_highlight_spans as spans_mod
import video_highlight_pipeline_smart as pipeline
from core.artifacts import RunWorkspace
from domains.highlights.parser import HighlightParser
from domains.video.renderer import RenderJob, render_clip


def test_span_builder_locks_contiguous_reel_id_and_filename_after_drop(tmp_path):
    srt_path = tmp_path / "sermon.srt"
    srt_path.write_text(
        "1\n00:00:05,000 --> 00:00:26,000\nErster starker Satz über Hoffnung im Alltag.\n\n"
        "2\n00:00:40,000 --> 00:00:43,000\nZu kurz.\n\n"
        "3\n00:01:10,000 --> 00:01:32,000\nZweiter starker Satz über Mut und Gemeinschaft.\n",
        encoding="utf-8",
    )
    hl_path = tmp_path / "highlights.json"
    hl_path.write_text(
        json.dumps(
            {
                "highlights": [
                    {"start": "00:00:05.000", "title": "Hoffnung im Alltag", "reason": "Stark"},
                    {"start": "00:00:40.000", "title": "Zu kurz", "reason": "Drop"},
                    {"start": "00:01:10.000", "title": "Mut und Gemeinschaft", "reason": "Stark"},
                ]
            }
        ),
        encoding="utf-8",
    )

    out_md = tmp_path / "work" / "02_editorial" / "highlight_spans.md"
    out_json = tmp_path / "work" / "02_editorial" / "reel_spans.json"
    captions_out = tmp_path / "deliverables" / "reels_content.md"
    preview_out = tmp_path / "work" / "review" / "preview.html"
    out_md.parent.mkdir(parents=True, exist_ok=True)

    # Simulate clip 2 being rejected by SpanValidationError
    real_cut = spans_mod.cut_clip_bidirectionally

    def flaky_cut(subs, words, processor, anchor_s, *a, **kw):
        if abs(anchor_s - 40.0) < 1.0:
            return 40.0, 43.0  # < target_min=15 -> SpanValidationError drop
        return real_cut(subs, words, processor, anchor_s, *a, **kw)

    args = SimpleNamespace(
        highlights=str(hl_path),
        srt=str(srt_path),
        out_md=str(out_md),
        out_json=str(out_json),
        captions_out=str(captions_out),
        preview_out=str(preview_out),
        transcription_json=None,
        target_count=3,
        target_min=15,
        target_max=32,
        span_target_min=None,
        span_target_max=None,
        min_gap_sec=10,
        spelling_mode="off",
        llm_titles=False,
        no_llm=True,
        config=str(tmp_path / "missing.yaml"),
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

    with patch.object(spans_mod, "cut_clip_bidirectionally", side_effect=flaky_cut):
        spans_mod.run_span_builder(args)

    spans = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(spans) == 2
    assert [s["reel_id"] for s in spans] == ["reel_01", "reel_02"]
    assert spans[0]["filename"].startswith("reel_01_")
    assert spans[1]["filename"].startswith("reel_02_")
    assert spans[0]["filename"].endswith(".mp4")

    captions_text = captions_out.read_text(encoding="utf-8")
    assert "### Reel 1:" in captions_text
    assert "### Reel 2:" in captions_text
    assert "### Reel 3:" not in captions_text
    assert f"**Video:** `{spans[0]['filename']}`" in captions_text
    assert f"**Video:** `{spans[1]['filename']}`" in captions_text

    assert preview_out.exists()
    assert f"../../deliverables/{spans[0]['filename']}" in preview_out.read_text(encoding="utf-8")


def test_highlight_parser_preserves_reel_id_and_filename(tmp_path):
    spans_json = tmp_path / "reel_spans.json"
    spans_json.write_text(
        json.dumps(
            [
                {
                    "reel_id": "reel_01",
                    "filename": "reel_01_Hoffnung.mp4",
                    "start": "00:00:05.000",
                    "end": "00:00:25.000",
                    "title": "Hoffnung!",
                    "finalized": True,
                }
            ]
        ),
        encoding="utf-8",
    )

    marks = HighlightParser().load_highlights_from_json(spans_json)
    assert len(marks) == 1
    assert marks[0].reel_id == "reel_01"
    assert marks[0].filename == "reel_01_Hoffnung.mp4"


def test_render_clip_stages_part_file_in_staging_dir(tmp_path):
    deliverables_dir = tmp_path / "deliverables"
    render_dir = tmp_path / "work" / "03_render"
    deliverables_dir.mkdir(parents=True)
    render_dir.mkdir(parents=True)

    out_file = deliverables_dir / "reel_01_Test.mp4"
    job = RenderJob(
        input_video=tmp_path / "in.mp4",
        start_ts=0.0,
        duration=10.0,
        out_file=out_file,
        job_id="1",
        staging_dir=render_dir,
    )

    seen_targets = []

    def fake_ffmpeg(cmd):
        target = Path(cmd[-1])
        seen_targets.append(target)
        target.write_bytes(b"rendered-mp4")

    with patch("domains.video.renderer.FFmpegRenderer.run_ffmpeg", side_effect=fake_ffmpeg):
        result = render_clip(job)

    assert result == out_file
    assert out_file.exists()
    assert seen_targets[0].parent == render_dir
    assert seen_targets[0].name == ".reel_01_Test.mp4.part.mp4"
    assert list(deliverables_dir.iterdir()) == [out_file]
    assert list(render_dir.glob("*.part.mp4")) == []


def test_run_smart_pipeline_isolates_deliverables_and_work(tmp_path, monkeypatch):
    video_path = tmp_path / "input" / "Predigt über Hoffnung.mp4"
    video_path.parent.mkdir(parents=True)
    video_path.write_bytes(b"fake-video")
    srt_path = tmp_path / "input" / "Predigt über Hoffnung.srt"
    srt_path.write_text("1\n00:00:00,000 --> 00:00:30,000\nHallo Welt.\n", encoding="utf-8")
    out_root = tmp_path / "output"

    ws_expected = RunWorkspace(out_root=out_root, video_path=video_path)
    stale_mp4 = ws_expected.deliverables_dir / "reel_99_Stale.mp4"
    stale_mp4.write_bytes(b"old-clip")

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
            json.dumps(
                [
                    {
                        "reel_id": "reel_01",
                        "filename": "reel_01_Einheitlich.mp4",
                        "start": 0.0,
                        "end": 22.0,
                        "title": "Einheitlich!",
                        "finalized": True,
                    }
                ]
            ),
            encoding="utf-8",
        )
        cap_dst = Path(captions_out) if captions_out else (work_dir / "reels_content.md")
        cap_dst.parent.mkdir(parents=True, exist_ok=True)
        cap_dst.write_text("### Reel 1: Einheitlich!\n**Video:** `reel_01_Einheitlich.mp4`\n", encoding="utf-8")
        prev_dst = Path(preview_out) if preview_out else (work_dir / "preview.html")
        prev_dst.parent.mkdir(parents=True, exist_ok=True)
        prev_dst.write_text("<html>preview</html>", encoding="utf-8")
        corrected_json = work_dir / "transcription_corrected.json"
        corrected_json.write_text('{"segments": []}', encoding="utf-8")
        return {
            "spans_json": spans_json,
            "spans_md": None,
            "captions_md": cap_dst,
            "preview_html": prev_dst,
            "corrected_json": corrected_json,
            "sermon_srt": srt_input,
            "summary_md": None,
        }

    def fake_batch_render(jobs):
        created = []
        for j in jobs:
            j.out_file.parent.mkdir(parents=True, exist_ok=True)
            j.out_file.write_bytes(b"mp4-bytes")
            created.append(j.out_file)
        return created

    monkeypatch.setattr(pipeline, "generate_reel_spans", fake_generate_reel_spans)
    monkeypatch.setattr(pipeline, "probe_wh", lambda p: (1920, 1080))
    monkeypatch.setattr(pipeline, "probe_duration", lambda p: 60.0)
    monkeypatch.setattr(pipeline.settings, "blur_bg", True)
    monkeypatch.setattr(pipeline, "run_batch_render", fake_batch_render)

    pipeline.run_smart_pipeline(
        video_path=video_path,
        srt_input=srt_path,
        out_dir=out_root,
    )

    deliverable_names = sorted(p.name for p in ws_expected.deliverables_dir.iterdir())
    assert deliverable_names == ["reel_01_Einheitlich.mp4", "reels_content.md"]
    assert not stale_mp4.exists()
    assert ws_expected.preview_html_path.exists()
    assert ws_expected.render_plan_path.exists()
    assert ws_expected.manifest_path.exists()
    assert ws_expected.pipeline_log_path.exists()
