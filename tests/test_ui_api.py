import json
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from core.config import Settings
from core.service import PipelineService
from ui.app import create_app


def _make_seeded_env(tmp_path: Path):
    input_dir = tmp_path / "input"
    out_root = tmp_path / "output"
    input_dir.mkdir(parents=True)
    out_root.mkdir(parents=True)

    video = input_dir / "Predigt Hoffnung.mp4"
    video.write_bytes(b"0123456789abcdef" * 4)

    settings_obj = Settings(
        input_dir=input_dir,
        out_root=out_root,
        llm_provider="ollama",
        ollama_model="qwen2.5:14b-instruct-q6_K",
        blur_bg=True,
        span_min=15,
        max_window=60.0,
    )
    svc = PipelineService(settings_obj=settings_obj)
    ws = svc.open_workspace(video, out_root=out_root)
    svc.save_edited_spans(
        ws,
        [
            {
                "reel_id": "reel_01",
                "start": "00:00:05.000",
                "end": "00:00:25.000",
                "title": "Hoffnung trägt!",
                "monday": {"headline": "Montag", "body": "Text Montag #Mering"},
                "friday": {"headline": "Freitag", "body": "Text Freitag #Mering"},
                "finalized": True,
            }
        ],
    )
    clip_file = ws.deliverables_dir / "reel_01_Hoffnung_traegt.mp4"
    clip_file.write_bytes(b"ABCDEFGHIJKLMNOP")
    return input_dir, out_root, settings_obj, ws, clip_file


def test_index_serves_offline_html_and_preflight_masks_secrets(tmp_path):
    input_dir, out_root, settings_obj, _ws, _clip = _make_seeded_env(tmp_path)
    app = create_app(input_dir=input_dir, out_root=out_root, settings_obj=settings_obj)
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "cdn.jsdelivr.net" not in res.text
    assert "unpkg.com" not in res.text

    pf = client.get("/api/preflight")
    assert pf.status_code == 200
    data = pf.json()
    assert data["preflight"]["provider"] == "ollama"
    assert "api_key" not in json.dumps(data).lower().replace("api_key_configured", "").replace("api_key_source", "")


def test_list_videos_and_workspaces_and_load_workspace_detail(tmp_path):
    input_dir, out_root, settings_obj, ws, _clip = _make_seeded_env(tmp_path)
    app = create_app(input_dir=input_dir, out_root=out_root, settings_obj=settings_obj)
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    vids = client.get("/api/videos").json()
    assert len(vids["videos"]) == 1
    assert vids["videos"][0]["name"] == "Predigt Hoffnung.mp4"

    workspaces = client.get("/api/workspaces").json()
    assert len(workspaces["workspaces"]) == 1
    assert workspaces["workspaces"][0]["run_name"] == ws.run_name

    detail = client.get(f"/api/workspaces/{ws.run_name}").json()
    assert len(detail["spans"]) == 1
    assert detail["spans"][0]["filename"] == "reel_01_Hoffnung_traegt.mp4"
    assert detail["deliverables"][0]["url"] == f"/media/deliverables/{ws.run_name}/reel_01_Hoffnung_traegt.mp4"


def test_save_spans_endpoint_syncs_deliverables_and_rejects_invalid_overlap(tmp_path):
    input_dir, out_root, settings_obj, ws, _clip = _make_seeded_env(tmp_path)
    app = create_app(input_dir=input_dir, out_root=out_root, settings_obj=settings_obj)
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    payload = {
        "spans": [
            {
                "reel_id": "reel_01",
                "start": "00:00:10.000",
                "end": "00:00:32.000",
                "title": "Aktualisierter Titel!",
                "monday": {"headline": "Neu M", "body": "Body M #Mering"},
                "friday": {"headline": "Neu F", "body": "Body F #Mering"},
                "finalized": True,
            }
        ]
    }
    res = client.put(f"/api/workspaces/{ws.run_name}/spans", json=payload)
    assert res.status_code == 200
    updated = res.json()["spans"]
    assert updated[0]["filename"] == "reel_01_Aktualisierter_Titel.mp4"
    assert "**Video:** `reel_01_Aktualisierter_Titel.mp4`" in ws.captions_md_path.read_text(encoding="utf-8")

    # Overlapping spans must fail validation with HTTP 422
    bad = {
        "spans": [
            {"reel_id": "reel_01", "start": "00:00:10.000", "end": "00:00:30.000", "title": "A"},
            {"reel_id": "reel_02", "start": "00:00:25.000", "end": "00:00:45.000", "title": "B"},
        ]
    }
    bad_res = client.put(f"/api/workspaces/{ws.run_name}/spans", json=bad)
    assert bad_res.status_code == 422


def test_media_deliverable_supports_http_range_and_blocks_traversal(tmp_path):
    input_dir, out_root, settings_obj, ws, _clip = _make_seeded_env(tmp_path)
    app = create_app(input_dir=input_dir, out_root=out_root, settings_obj=settings_obj)
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    full = client.get(f"/media/deliverables/{ws.run_name}/reel_01_Hoffnung_traegt.mp4")
    assert full.status_code == 200
    assert full.headers.get("accept-ranges") == "bytes"
    assert full.content == b"ABCDEFGHIJKLMNOP"

    partial = client.get(
        f"/media/deliverables/{ws.run_name}/reel_01_Hoffnung_traegt.mp4",
        headers={"Range": "bytes=2-5"},
    )
    assert partial.status_code == 206
    assert partial.headers["content-range"] == "bytes 2-5/16"
    assert partial.content == b"CDEF"

    # Path traversal attempt must never return 200
    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")
    escaped = client.get(f"/media/deliverables/{ws.run_name}/..%2F..%2F..%2Fsecret.txt")
    assert escaped.status_code in (400, 404)


def test_job_launch_sse_stream_and_cancel_lifecycle(tmp_path):
    input_dir, out_root, settings_obj, ws, _clip = _make_seeded_env(tmp_path)
    started = threading.Event()
    release = threading.Event()

    def fake_worker(service: PipelineService, request_data: dict):
        service._emit("render", "start", "Start fake render", pct=0.0)
        started.set()
        for step in (25.0, 50.0, 100.0):
            service.cancel_token.raise_if_cancelled("fake worker")
            service._emit("render", "progress", f"Step {step}%", pct=step, reel_id="reel_01")
            if request_data.get("mode") == "render" and step == 25.0:
                release.wait(timeout=2.0)
                service.cancel_token.raise_if_cancelled("after wait")
        service._emit("render", "done", "Done", pct=100.0)
        return {"run_name": ws.run_name}

    app = create_app(
        input_dir=input_dir,
        out_root=out_root,
        settings_obj=settings_obj,
        job_runner=fake_worker,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    # 1. Start and stream SSE to completion
    release.set()
    launch = client.post(
        "/api/jobs/run",
        json={"video_name": "Predigt Hoffnung.mp4", "mode": "render", "reel_ids": ["reel_01"]},
    )
    assert launch.status_code == 202
    job_id = launch.json()["job_id"]

    with client.stream("GET", f"/api/jobs/{job_id}/events") as stream:
        assert stream.status_code == 200
        body = "".join(stream.iter_text())
    assert "data:" in body
    assert '"status": "done"' in body

    status = client.get(f"/api/jobs/{job_id}").json()
    assert status["status"] == "completed"

    # 2. Start a second job and cancel mid-flight
    started.clear()
    release.clear()
    launch2 = client.post(
        "/api/jobs/run",
        json={"video_name": "Predigt Hoffnung.mp4", "mode": "render", "reel_ids": ["reel_01"]},
    )
    assert launch2.status_code == 202
    job2 = launch2.json()["job_id"]
    assert started.wait(timeout=2.0)

    cancel_res = client.post(f"/api/jobs/{job2}/cancel")
    assert cancel_res.status_code == 200
    release.set()

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        st2 = client.get(f"/api/jobs/{job2}").json()
        if st2["status"] == "cancelled":
            break
        time.sleep(0.05)
    assert client.get(f"/api/jobs/{job2}").json()["status"] == "cancelled"


def test_rejects_untrusted_host_header(tmp_path):
    input_dir, out_root, settings_obj, _ws, _clip = _make_seeded_env(tmp_path)
    app = create_app(input_dir=input_dir, out_root=out_root, settings_obj=settings_obj)
    client = TestClient(app, base_url="http://evil.example")

    res = client.get("/api/videos")
    assert res.status_code == 400


def test_rejects_cross_origin_mutating_request(tmp_path):
    input_dir, out_root, settings_obj, ws, _clip = _make_seeded_env(tmp_path)
    app = create_app(input_dir=input_dir, out_root=out_root, settings_obj=settings_obj)
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    res = client.post(
        f"/api/workspaces/{ws.run_name}/open-folder",
        headers={"Origin": "https://evil.example"},
    )
    assert res.status_code == 403


def test_rejects_invalid_provider_and_target_count(tmp_path):
    input_dir, out_root, settings_obj, _ws, _clip = _make_seeded_env(tmp_path)
    app = create_app(input_dir=input_dir, out_root=out_root, settings_obj=settings_obj)
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    bad_provider = client.post(
        "/api/jobs/run",
        json={"video_name": "Predigt Hoffnung.mp4", "llm_provider": "bogus"},
    )
    assert bad_provider.status_code == 422

    bad_count = client.post(
        "/api/jobs/run",
        json={"video_name": "Predigt Hoffnung.mp4", "target_count": 0},
    )
    assert bad_count.status_code == 422


def test_rejects_concurrent_gpu_job_with_409(tmp_path):
    input_dir, out_root, settings_obj, ws, _clip = _make_seeded_env(tmp_path)
    started = threading.Event()
    release = threading.Event()

    def blocking_worker(_service: PipelineService, _req: dict):
        started.set()
        release.wait(timeout=3.0)
        return {"run_name": ws.run_name}

    app = create_app(
        input_dir=input_dir,
        out_root=out_root,
        settings_obj=settings_obj,
        job_runner=blocking_worker,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    first = client.post("/api/jobs/run", json={"video_name": "Predigt Hoffnung.mp4"})
    assert first.status_code == 202
    assert started.wait(timeout=2.0)

    try:
        second = client.post("/api/jobs/run", json={"video_name": "Predigt Hoffnung.mp4"})
        assert second.status_code == 409
    finally:
        release.set()
        job_id = first.json()["job_id"]
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if client.get(f"/api/jobs/{job_id}").json()["status"] != "running":
                break
            time.sleep(0.02)


def test_cli_refuses_non_loopback_host_without_allow_remote(tmp_path, monkeypatch):
    import pytest
    import uvicorn
    from ui import app as ui_app

    called = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: called.append((a, kw)))
    monkeypatch.setattr(ui_app, "load_dotenv_into_environ", lambda *a, **kw: {})

    with pytest.raises(SystemExit) as exc_info:
        ui_app.main(
            ["--host", "0.0.0.0", "--input-dir", str(tmp_path), "--out-root", str(tmp_path)]
        )
    assert exc_info.value.code != 0
    assert called == []


def test_allows_ipv6_loopback_host_header(tmp_path):
    input_dir, out_root, settings_obj, _ws, _clip = _make_seeded_env(tmp_path)
    app = create_app(input_dir=input_dir, out_root=out_root, settings_obj=settings_obj)
    client = TestClient(app, base_url="http://[::1]:8420")

    res = client.get("/api/videos")
    assert res.status_code == 200


def test_rejects_malformed_origin_with_403(tmp_path):
    input_dir, out_root, settings_obj, ws, _clip = _make_seeded_env(tmp_path)
    app = create_app(input_dir=input_dir, out_root=out_root, settings_obj=settings_obj)
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    res = client.post(
        f"/api/workspaces/{ws.run_name}/open-folder",
        headers={"Origin": "http://[bad"},
    )
    assert res.status_code == 403


def test_rejects_cross_port_origin_with_403(tmp_path):
    input_dir, out_root, settings_obj, ws, _clip = _make_seeded_env(tmp_path)
    app = create_app(input_dir=input_dir, out_root=out_root, settings_obj=settings_obj)
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    res = client.post(
        f"/api/workspaces/{ws.run_name}/open-folder",
        headers={"Origin": "http://127.0.0.1:9999"},
    )
    assert res.status_code == 403


def test_remote_mode_still_rejects_cross_origin_request(tmp_path):
    input_dir, out_root, settings_obj, ws, _clip = _make_seeded_env(tmp_path)
    app = create_app(
        input_dir=input_dir,
        out_root=out_root,
        settings_obj=settings_obj,
        allowed_hosts=["*"],
    )
    client = TestClient(app, base_url="http://192.168.1.50:8420")

    res = client.post(
        f"/api/workspaces/{ws.run_name}/open-folder",
        headers={"Origin": "https://evil.example"},
    )
    assert res.status_code == 403


def test_rejects_sec_fetch_site_cross_site_without_origin(tmp_path):
    input_dir, out_root, settings_obj, ws, _clip = _make_seeded_env(tmp_path)
    app = create_app(input_dir=input_dir, out_root=out_root, settings_obj=settings_obj)
    client = TestClient(app, base_url="http://127.0.0.1:8420")

    res = client.post(
        f"/api/workspaces/{ws.run_name}/open-folder",
        headers={"Sec-Fetch-Site": "cross-site"},
    )
    assert res.status_code == 403


def test_failed_thread_start_does_not_permanently_lock_job_manager(tmp_path, monkeypatch):
    import threading as th
    from ui.job_manager import JobManager

    input_dir = tmp_path / "input"
    out_root = tmp_path / "output"
    input_dir.mkdir()
    out_root.mkdir()

    mgr = JobManager(
        input_dir=input_dir,
        out_root=out_root,
        base_settings=Settings(),
        job_runner=lambda _svc, _req: {"run_name": "ok"},
    )

    real_start = th.Thread.start
    attempts = {"n": 0}

    def flaky_start(self):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("can't start new thread")
        return real_start(self)

    monkeypatch.setattr(th.Thread, "start", flaky_start)

    import pytest

    with pytest.raises(RuntimeError, match="can't start new thread"):
        mgr.start_job({"video_name": "a.mp4"})

    rec = mgr.start_job({"video_name": "a.mp4"})
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and rec.status == "running":
        time.sleep(0.02)
    assert rec.status == "completed"
