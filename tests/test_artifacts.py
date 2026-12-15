import pytest
from pathlib import Path
from core.artifacts import (
    ArtifactManager,
    ArtifactError,
    RunWorkspace,
    build_reel_filename,
    generate_review_preview_html,
    save_json,
    load_json,
    save_text,
    append_log,
    sanitize_filename,
    slugify_identifier,
)

def test_sanitize_filename():
    assert sanitize_filename("Video_File-Name 123.mp4") == "Video_File-Name_123.mp4"
    assert sanitize_filename("!@#$%^&*()_+-=") == "____________-_"

def test_save_and_load_json(tmp_path):
    file_path = tmp_path / "test.json"
    data = {"key": "value", "list": [1, 2, 3]}
    
    # Save
    saved_path = save_json(file_path, data)
    assert saved_path == file_path
    assert file_path.exists()
    
    # Load
    loaded_data = load_json(file_path)
    assert loaded_data == data

def test_save_json_overwrite(tmp_path):
    file_path = tmp_path / "test.json"
    save_json(file_path, {"a": 1})
    
    # Should overwrite
    save_json(file_path, {"b": 2})
    assert load_json(file_path) == {"b": 2}
    
    # Should NOT overwrite
    save_json(file_path, {"c": 3}, overwrite=False)
    assert load_json(file_path) == {"b": 2}

def test_load_json_invalid(tmp_path):
    file_path = tmp_path / "invalid.json"
    file_path.write_text("not a json string")
    
    with pytest.raises(ArtifactError, match="Invalid JSON format"):
        load_json(file_path)

def test_load_json_missing(tmp_path):
    with pytest.raises(ArtifactError, match="File not found"):
        load_json(tmp_path / "missing.json")

def test_save_text(tmp_path):
    file_path = tmp_path / "test.txt"
    save_text(file_path, "Hello World")
    
    assert file_path.read_text() == "Hello World"

def test_append_log(tmp_path):
    log_path = tmp_path / "test.log"
    append_log(log_path, "First line")
    append_log(log_path, "Second line")
    
    content = log_path.read_text()
    assert "First line" in content
    assert "Second line" in content

def test_artifact_manager_paths(tmp_path):
    video = Path("/some/path/my video file!.mp4")
    manager = ArtifactManager(base_work_dir=tmp_path, video_path=video)
    
    assert manager.stem == "my_video_file_"
    assert manager.work_dir == tmp_path / "my_video_file_"
    assert manager.get_path("data.json") == tmp_path / "my_video_file_" / "data.json"

def test_artifact_manager_exists_logic(tmp_path):
    manager = ArtifactManager(base_work_dir=tmp_path, video_path=Path("test.mp4"))
    test_file = manager.get_path("test.txt")
    
    assert not manager.exists("test.txt")
    
    save_text(test_file, "content")
    assert manager.exists("test.txt")
    
    # Force rebuild should ignore existing file
    manager.force_rebuild = True
    assert not manager.exists("test.txt")

def test_artifact_manager_logging(tmp_path):
    manager = ArtifactManager(base_work_dir=tmp_path, video_path=Path("test.mp4"))
    manager.log_step("TestStep", "SUCCESS", duration_sec=5.12, details="All good")
    
    log_path = manager.get_path("pipeline.log")
    assert log_path.exists()
    content = log_path.read_text()
    assert "STEP [TestStep] | STATUS: SUCCESS | DURATION: 5.12s | DETAILS: All good" in content


def test_slugify_identifier_transliterates_and_bounds_length():
    assert slugify_identifier("Erhebt eure Häupter! — Größe & Maß") == "Erhebt_eure_Haeupter_Groesse_Mass"

    long_a = "Dem Ziele zu Seht auf und erhebt eure Haeupter Gottesdienst am 06.12.2026 Teil A"
    long_b = "Dem Ziele zu Seht auf und erhebt eure Haeupter Gottesdienst am 06.12.2026 Teil B"
    slug_a = slugify_identifier(long_a, max_len=48)
    slug_b = slugify_identifier(long_b, max_len=48)

    assert len(slug_a) <= 48
    assert len(slug_b) <= 48
    assert slug_a != slug_b
    assert slugify_identifier("!!!   ") == "item"


def test_build_reel_filename_format():
    name = build_reel_filename(3, "Warum Stille alles verändert!")
    assert name == "reel_03_Warum_Stille_alles_veraendert.mp4"
    assert len(name) <= 64


def test_run_workspace_strict_deliverables_and_work_split(tmp_path):
    video = tmp_path / "input" / "Gottesdienst 06.12.2026 — Häupter.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"fake-video-payload")

    ws = RunWorkspace(out_root=tmp_path / "output", video_path=video)

    assert ws.deliverables_dir == ws.root_dir / "deliverables"
    assert ws.work_dir == ws.root_dir / "work"
    assert ws.transcription_dir == ws.work_dir / "01_transcription"
    assert ws.editorial_dir == ws.work_dir / "02_editorial"
    assert ws.render_dir == ws.work_dir / "03_render"
    assert ws.review_dir == ws.work_dir / "review"
    assert ws.logs_dir == ws.work_dir / "logs"
    assert ws.deliverables_dir.is_dir()
    assert ws.render_dir.is_dir()

    ws.log_step("Render", "SUCCESS", duration_sec=2.5, details="2 clips")
    assert "STEP [Render] | STATUS: SUCCESS | DURATION: 2.50s | DETAILS: 2 clips" in ws.pipeline_log_path.read_text(
        encoding="utf-8"
    )


def test_run_workspace_config_hash_invalidation_and_pruning(tmp_path):
    video = tmp_path / "sermon.mp4"
    video.write_bytes(b"video-v1")

    ws = RunWorkspace(out_root=tmp_path / "output", video_path=video)
    spans_file = ws.spans_json_path
    save_json(spans_file, [{"reel_id": "reel_01", "filename": "reel_01_A.mp4"}])

    hash_v1 = ws.compute_stage_hash({"target_count": 6, "span_max": 32})
    assert not ws.is_stage_fresh("editorial", hash_v1, [spans_file])

    ws.mark_stage_complete("editorial", hash_v1, outputs={"spans_json": spans_file.name})
    assert ws.is_stage_fresh("editorial", hash_v1, [spans_file])

    hash_v2 = ws.compute_stage_hash({"target_count": 4, "span_max": 32})
    assert not ws.is_stage_fresh("editorial", hash_v2, [spans_file])

    ws.force_rebuild = True
    assert not ws.is_stage_fresh("editorial", hash_v1, [spans_file])

    # Stale deliverable pruning keeps active clips and reels_content.md, removes old clips
    (ws.deliverables_dir / "reel_01_A.mp4").write_bytes(b"keep")
    (ws.deliverables_dir / "reel_02_Old.mp4").write_bytes(b"stale")
    (ws.deliverables_dir / ".reel_03.part.mp4").write_bytes(b"partial")
    ws.captions_md_path.write_text("### Reel 1\n", encoding="utf-8")

    removed = ws.prune_stale_deliverables(["reel_01_A.mp4"])
    removed_names = {p.name for p in removed}
    assert removed_names == {"reel_02_Old.mp4", ".reel_03.part.mp4"}
    assert (ws.deliverables_dir / "reel_01_A.mp4").exists()
    assert ws.captions_md_path.exists()


def test_run_workspace_run_tag_reuses_base_transcription(tmp_path):
    video = tmp_path / "sermon.mp4"
    video.write_bytes(b"video")

    base_ws = RunWorkspace(out_root=tmp_path / "output", video_path=video)
    (base_ws.transcription_dir / "sermon.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\nHi\n", encoding="utf-8")
    (base_ws.transcription_dir / "sermon.json").write_text('{"segments": []}', encoding="utf-8")

    tagged_ws = RunWorkspace(out_root=tmp_path / "output", video_path=video, run_tag="gemini-test")
    assert tagged_ws.root_dir.name == f"{base_ws.video_slug}__gemini-test"
    copied = tagged_ws.link_or_copy_transcription_from(base_ws)
    assert len(copied) == 2
    assert (tagged_ws.transcription_dir / "sermon.srt").exists()
    assert (tagged_ws.transcription_dir / "sermon.json").exists()


def test_review_preview_html_embeds_deliverable_video_player(tmp_path):
    out_html = tmp_path / "work" / "review" / "preview.html"
    spans = [
        {
            "reel_id": "reel_01",
            "filename": "reel_01_Test_Clip.mp4",
            "start": "00:00:05.000",
            "end": "00:00:25.000",
            "title": "Test Clip!",
            "monday": {"headline": "Mon", "body": "Body M"},
            "friday": {"headline": "Fri", "body": "Body F"},
            "finalized": True,
        }
    ]
    generate_review_preview_html(spans, out_html)
    html_text = out_html.read_text(encoding="utf-8")
    assert "../../deliverables/reel_01_Test_Clip.mp4" in html_text
    assert "<video" in html_text
