#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Local-only (127.0.0.1) FastAPI Web UI for PythonReels."""

import argparse
import json
import re
import subprocess
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from loguru import logger
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from core.artifacts import RunWorkspace, load_json, slugify_identifier
from core.config import Settings, load_dotenv_into_environ
from core.logging_setup import setup_logging
from core.service import PipelineService
from core.span_contract import SpanValidationError
from ui.job_manager import JobAlreadyRunningError, JobManager, JobWorkerFn

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".m4v", ".avi", ".webm"}
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1", "[::1]")
Provider = Literal["ollama", "openrouter", "gemini", "openai", "llama-server"]


def _parse_origin_host_port(origin: str) -> Optional[tuple[str, Optional[int]]]:
    try:
        parsed = urlparse(origin)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if not host:
        return None
    if port is None:
        port = 443 if parsed.scheme == "https" else 80 if parsed.scheme == "http" else None
    return host.strip("[]").lower(), port


def _parse_request_host_port(request: Request) -> Optional[tuple[str, Optional[int]]]:
    host_header = request.headers.get("host", "")
    if not host_header:
        return None
    scheme = request.url.scheme or "http"
    return _parse_origin_host_port(f"{scheme}://{host_header}")


class SaveSpansPayload(BaseModel):
    spans: List[Dict[str, Any]] = Field(..., min_length=1)


class RunJobPayload(BaseModel):
    video_name: Optional[str] = None
    run_name: Optional[str] = None
    mode: str = Field(default="full", pattern="^(full|transcribe|editorial|render)$")
    reel_ids: Optional[List[str]] = None
    run_tag: Optional[str] = None
    force: bool = False
    auto_sermon: bool = False
    llm_provider: Optional[Provider] = None
    blur_bg: Optional[bool] = None
    nvenc: Optional[bool] = None
    overlay_title: Optional[bool] = None
    target_count: Optional[int] = Field(default=None, ge=1, le=20)


def _safe_child(base_dir: Path, *parts: str) -> Path:
    """Resolve a path strictly inside ``base_dir`` and block traversal attempts."""
    root = base_dir.resolve()
    current = root
    for part in parts:
        raw = str(part or "").strip()
        if not raw or raw in (".", "..") or "/" in raw or "\\" in raw or "\x00" in raw:
            raise HTTPException(status_code=400, detail="Ungültiger Pfadparameter.")
        current = current / raw
    resolved = current.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Pfad liegt außerhalb des erlaubten Verzeichnisses.") from exc
    return resolved


def _stream_video_file(file_path: Path, range_header: Optional[str]) -> StreamingResponse:
    """Serve an MP4 file with HTTP 206 byte-range streaming for smooth HTML5 video scrubbing."""
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Videodatei nicht gefunden.")

    file_size = file_path.stat().st_size
    chunk_size = 256 * 1024

    def _iter_range(start: int, end: int):
        with open(file_path, "rb") as handle:
            handle.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = handle.read(min(chunk_size, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    if range_header:
        match = _RANGE_RE.match(range_header.strip())
        if not match:
            raise HTTPException(status_code=416, detail="Ungültiger Range-Header.")
        raw_start, raw_end = match.group(1), match.group(2)
        if raw_start == "" and raw_end == "":
            raise HTTPException(status_code=416, detail="Leerer Range-Header.")
        if raw_start == "":
            suffix_len = int(raw_end)
            start = max(0, file_size - suffix_len)
            end = file_size - 1
        else:
            start = int(raw_start)
            end = int(raw_end) if raw_end else (file_size - 1)
        if start >= file_size or end < start:
            raise HTTPException(status_code=416, detail="Range außerhalb der Dateigröße.")
        end = min(end, file_size - 1)
        content_length = end - start + 1
        headers = {
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(content_length),
        }
        return StreamingResponse(
            _iter_range(start, end),
            status_code=206,
            media_type="video/mp4",
            headers=headers,
        )

    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(file_size),
    }
    return StreamingResponse(
        _iter_range(0, max(0, file_size - 1)),
        status_code=200,
        media_type="video/mp4",
        headers=headers,
    )


def _open_existing_workspace(out_root: Path, run_name: str) -> RunWorkspace:
    ws_root = _safe_child(out_root, run_name)
    if not ws_root.is_dir() or not (ws_root / "work").is_dir():
        raise HTTPException(status_code=404, detail=f"Workspace '{run_name}' nicht gefunden.")
    manifest_path = ws_root / "work" / "manifest.json"
    source_name = f"{run_name}.mp4"
    if manifest_path.exists():
        try:
            manifest = load_json(manifest_path)
            if isinstance(manifest, dict):
                fp = manifest.get("source_fingerprint") or {}
                if fp.get("name"):
                    source_name = str(fp["name"])
        except Exception:
            pass
    ws = RunWorkspace.__new__(RunWorkspace)
    ws.out_root = out_root.resolve()
    ws.video_path = Path(source_name)
    ws.force_rebuild = False
    ws.video_slug = run_name.split("__", 1)[0]
    ws.stem = ws.video_slug
    ws.run_tag = run_name.split("__", 1)[1] if "__" in run_name else None
    ws.run_name = run_name
    ws.root_dir = ws_root
    ws.deliverables_dir = ws_root / "deliverables"
    ws.work_dir = ws_root / "work"
    ws.precut_dir = ws.work_dir / "00_precut"
    ws.transcription_dir = ws.work_dir / "01_transcription"
    ws.editorial_dir = ws.work_dir / "02_editorial"
    ws.render_dir = ws.work_dir / "03_render"
    ws.review_dir = ws.work_dir / "review"
    ws.logs_dir = ws.work_dir / "logs"
    ws.manifest_path = ws.work_dir / "manifest.json"
    ws.pipeline_log_path = ws.logs_dir / "pipeline.log"
    ws.captions_md_path = ws.deliverables_dir / "reels_content.md"
    ws.preview_html_path = ws.review_dir / "preview.html"
    ws.spans_json_path = ws.editorial_dir / "reel_spans.json"
    ws.spans_md_path = ws.editorial_dir / "highlight_spans.md"
    ws.highlights_json_path = ws.editorial_dir / "highlights.json"
    ws.render_plan_path = ws.render_dir / "render_plan.json"
    ws.ensure_directories()
    return ws


def create_app(
    *,
    input_dir: Optional[Path] = None,
    out_root: Optional[Path] = None,
    settings_obj: Optional[Settings] = None,
    job_runner: Optional[JobWorkerFn] = None,
    allowed_hosts: Sequence[str] = _LOOPBACK_HOSTS,
) -> FastAPI:
    """Create the local-only FastAPI application backed by PipelineService."""
    base_settings = (settings_obj or Settings.from_yaml()).model_copy(deep=True)
    eff_input = Path(input_dir or base_settings.input_dir or Path("input")).resolve()
    eff_out = Path(out_root or base_settings.out_root or Path("output")).resolve()
    eff_input.mkdir(parents=True, exist_ok=True)
    eff_out.mkdir(parents=True, exist_ok=True)

    templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))
    job_manager = JobManager(
        input_dir=eff_input,
        out_root=eff_out,
        base_settings=base_settings,
        job_runner=job_runner,
    )

    allowed_host_list = list(allowed_hosts)
    app = FastAPI(title="PythonReels Local Studio", version="0.1.0")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_host_list)

    @app.middleware("http")
    async def _reject_cross_origin(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            if request.headers.get("sec-fetch-site", "").strip().lower() == "cross-site":
                return JSONResponse(
                    {"detail": "Cross-Site-Anfrage abgelehnt."},
                    status_code=403,
                )
            origin = request.headers.get("origin")
            if origin is not None:
                parsed_origin = _parse_origin_host_port(origin)
                parsed_req = _parse_request_host_port(request)
                allowed_norm = {h.strip("[]").lower() for h in allowed_host_list}
                enforce_allowlist = "*" not in allowed_host_list
                if (
                    parsed_origin is None
                    or parsed_req is None
                    or (enforce_allowlist and parsed_origin[0] not in allowed_norm)
                    or parsed_origin != parsed_req
                ):
                    return JSONResponse(
                        {"detail": "Cross-Origin-Anfrage abgelehnt."},
                        status_code=403,
                    )
        return await call_next(request)

    app.state.input_dir = eff_input
    app.state.out_root = eff_out
    app.state.settings = base_settings
    app.state.job_manager = job_manager

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "input_dir": str(eff_input),
                "out_root": str(eff_out),
            },
        )

    @app.get("/api/preflight")
    def api_preflight():
        svc = PipelineService(settings_obj=base_settings)
        pf = svc.preflight()
        return {
            "preflight": pf,
            "config": {
                "input_dir": str(eff_input),
                "out_root": str(eff_out),
                "llm_provider": base_settings.llm_provider,
                "target_count": base_settings.target_count,
                "span_min": base_settings.span_min,
                "span_max": base_settings.span_max,
                "blur_bg": base_settings.blur_bg,
                "face_track": base_settings.face_track,
                "nvenc": base_settings.nvenc,
                "overlay_title": base_settings.overlay_title,
            },
        }

    @app.get("/api/videos")
    def api_videos():
        videos = []
        if eff_input.exists():
            for path in sorted(eff_input.iterdir()):
                if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
                    slug = slugify_identifier(path.stem, max_len=48)
                    ws_dir = eff_out / slug
                    videos.append(
                        {
                            "name": path.name,
                            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                            "video_slug": slug,
                            "has_workspace": (ws_dir / "work").is_dir(),
                        }
                    )
        return {"videos": videos}

    @app.get("/api/workspaces")
    def api_workspaces():
        items = []
        if eff_out.exists():
            for child in sorted(eff_out.iterdir()):
                if not child.is_dir() or child.name.startswith("_"):
                    continue
                if not (child / "work").is_dir():
                    continue
                deliv = child / "deliverables"
                mp4s = sorted(p.name for p in deliv.glob("*.mp4")) if deliv.exists() else []
                items.append(
                    {
                        "run_name": child.name,
                        "deliverables_count": len(mp4s),
                        "has_captions": (deliv / "reels_content.md").exists(),
                        "has_spans": (child / "work" / "02_editorial" / "reel_spans.json").exists(),
                    }
                )
        return {"workspaces": items}

    @app.get("/api/workspaces/{run_name}")
    def api_workspace_detail(run_name: str):
        ws = _open_existing_workspace(eff_out, run_name)
        svc = PipelineService(settings_obj=base_settings)
        spans = svc.load_spans(ws)
        deliverables = []
        if ws.deliverables_dir.exists():
            for mp4 in sorted(ws.deliverables_dir.glob("*.mp4")):
                deliverables.append(
                    {
                        "filename": mp4.name,
                        "size_mb": round(mp4.stat().st_size / (1024 * 1024), 2),
                        "url": f"/media/deliverables/{ws.run_name}/{mp4.name}",
                    }
                )
        captions_md = (
            ws.captions_md_path.read_text(encoding="utf-8")
            if ws.captions_md_path.exists()
            else ""
        )
        manifest = ws.load_manifest()
        return {
            "run_name": ws.run_name,
            "deliverables_dir": str(ws.deliverables_dir),
            "work_dir": str(ws.work_dir),
            "spans": spans,
            "deliverables": deliverables,
            "captions_md": captions_md,
            "manifest": manifest,
        }

    @app.put("/api/workspaces/{run_name}/spans")
    def api_save_spans(run_name: str, payload: SaveSpansPayload):
        ws = _open_existing_workspace(eff_out, run_name)
        svc = PipelineService(settings_obj=base_settings)
        try:
            paths = svc.save_edited_spans(ws, payload.spans)
        except (SpanValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "spans": svc.load_spans(ws),
            "paths": {k: str(v) for k, v in paths.items()},
        }

    @app.post("/api/workspaces/{run_name}/open-folder")
    def api_open_deliverables_folder(run_name: str):
        ws = _open_existing_workspace(eff_out, run_name)
        try:
            subprocess.Popen(["xdg-open", str(ws.deliverables_dir)])
            return {"opened": str(ws.deliverables_dir)}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"xdg-open fehlgeschlagen: {exc}") from exc

    @app.post("/api/jobs/run", status_code=202)
    def api_run_job(payload: RunJobPayload):
        video_name = payload.video_name
        if not video_name and payload.run_name:
            ws = _open_existing_workspace(eff_out, payload.run_name)
            manifest = ws.load_manifest()
            fp = manifest.get("source_fingerprint") or {}
            video_name = fp.get("name")
        if not video_name:
            raise HTTPException(status_code=400, detail="video_name ist erforderlich.")

        video_path = _safe_child(eff_input, video_name)
        if not video_path.exists():
            raise HTTPException(status_code=404, detail=f"Video nicht gefunden: {video_name}")

        req_dict = payload.model_dump()
        req_dict["video_name"] = video_name
        req_dict["video_path"] = str(video_path)
        try:
            record = job_manager.start_job(req_dict)
        except JobAlreadyRunningError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return record.snapshot()

    @app.get("/api/jobs")
    def api_list_jobs():
        return {"jobs": job_manager.list_jobs()}

    @app.get("/api/jobs/{job_id}")
    def api_get_job(job_id: str):
        record = job_manager.get_job(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Job nicht gefunden.")
        return record.snapshot()

    @app.post("/api/jobs/{job_id}/cancel")
    def api_cancel_job(job_id: str):
        record = job_manager.cancel_job(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Job nicht gefunden.")
        return {"job_id": job_id, "status": "cancelling"}

    @app.get("/api/jobs/{job_id}/events")
    def api_job_events(job_id: str):
        record = job_manager.get_job(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Job nicht gefunden.")

        def _sse_stream():
            for event in job_manager.subscribe(job_id):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            _sse_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/media/deliverables/{run_name}/{filename}")
    def media_deliverable(run_name: str, filename: str, request: Request):
        ws = _open_existing_workspace(eff_out, run_name)
        target = _safe_child(ws.deliverables_dir, filename)
        return _stream_video_file(target, request.headers.get("range"))

    @app.get("/media/source/{video_name}")
    def media_source(video_name: str, request: Request):
        target = _safe_child(eff_input, video_name)
        return _stream_video_file(target, request.headers.get("range"))

    return app


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="PythonReels Local Web Studio (strictly localhost 127.0.0.1)."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind-Adresse (Standard: 127.0.0.1).")
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Erlaubt Bind-Adressen außerhalb von Loopback (nur in vertrauenswürdigem LAN nutzen).",
    )
    parser.add_argument("--port", type=int, default=8420, help="Port (Standard: 8420).")
    parser.add_argument("--input-dir", default=None, help="Quellvideo-Verzeichnis.")
    parser.add_argument("--out-root", default=None, help="Ausgabe-Root-Verzeichnis.")
    parser.add_argument("--config", default="config.yaml", help="Pfad zur config.yaml.")
    parser.add_argument("--open", action="store_true", help="Browser automatisch öffnen.")
    parser.add_argument("--verbose", action="store_true", help="DEBUG Logging aktivieren.")
    args = parser.parse_args(argv)

    setup_logging(verbose=args.verbose, intercept_stdlib=True)
    load_dotenv_into_environ()

    if args.host not in _LOOPBACK_HOSTS and not args.allow_remote:
        logger.error(
            f"Unsichere Bind-Adresse '{args.host}' ohne --allow-remote abgelehnt. "
            "Nutze 127.0.0.1/localhost oder explizit --allow-remote."
        )
        raise SystemExit(2)

    cfg_path = Path(args.config)
    loaded_settings = Settings.from_yaml(cfg_path) if cfg_path.exists() else Settings()
    effective_hosts: Sequence[str] = ["*"] if args.allow_remote and args.host not in _LOOPBACK_HOSTS else _LOOPBACK_HOSTS
    app = create_app(
        input_dir=Path(args.input_dir) if args.input_dir else None,
        out_root=Path(args.out_root) if args.out_root else None,
        settings_obj=loaded_settings,
        allowed_hosts=effective_hosts,
    )

    url_host = f"[{args.host}]" if ":" in args.host and not args.host.startswith("[") else args.host
    url = f"http://{url_host}:{args.port}"
    logger.info(f"Starte PythonReels Local Studio auf {url}")
    if args.open:
        webbrowser.open(url)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
