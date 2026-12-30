#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Thread-safe background job runner and SSE event pub/sub for the local Web UI."""

import queue
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional

from loguru import logger

from core.commands import CancelledError, CancelToken
from core.config import Settings
from core.service import PipelineEvent, PipelineService

JobWorkerFn = Callable[[PipelineService, Dict[str, Any]], Dict[str, Any]]

_TERMINAL_STATUSES = {"completed", "cancelled", "failed"}
_MAX_BUFFERED_EVENTS = 500


class JobAlreadyRunningError(RuntimeError):
    """Raised when a new GPU pipeline job is requested while another job is still running."""


@dataclass
class JobRecord:
    """Live state and event buffer for a background pipeline run."""

    job_id: str
    mode: str
    video_name: str
    run_name: str = ""
    status: str = "running"
    stage: str = "init"
    pct: float = 0.0
    error: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    finished_at: Optional[str] = None
    events: List[Dict[str, Any]] = field(default_factory=list)
    service: Optional[PipelineService] = None
    subscribers: List[queue.Queue] = field(default_factory=list)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "mode": self.mode,
            "video_name": self.video_name,
            "run_name": self.run_name,
            "status": self.status,
            "stage": self.stage,
            "pct": self.pct,
            "error": self.error,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "recent_events": list(self.events[-50:]),
        }


class JobManager:
    """Manages background PipelineService executions, live SSE subscribers, and cancellation."""

    def __init__(
        self,
        *,
        input_dir: Path,
        out_root: Path,
        base_settings: Settings,
        job_runner: Optional[JobWorkerFn] = None,
    ):
        self.input_dir = Path(input_dir).resolve()
        self.out_root = Path(out_root).resolve()
        self.base_settings = base_settings
        self.job_runner = job_runner
        self._jobs: Dict[str, JobRecord] = {}
        self._lock = threading.Lock()

    def _publish(self, record: JobRecord, payload: Optional[Dict[str, Any]]) -> None:
        with self._lock:
            if payload is not None:
                record.events.append(payload)
                if len(record.events) > _MAX_BUFFERED_EVENTS:
                    record.events = record.events[-_MAX_BUFFERED_EVENTS:]
                if payload.get("stage"):
                    record.stage = str(payload["stage"])
                if payload.get("pct") is not None:
                    record.pct = float(payload["pct"])
            subs = list(record.subscribers)
        for q in subs:
            try:
                q.put_nowait(payload)
            except Exception:
                pass

    def _default_worker(self, service: PipelineService, req: Dict[str, Any]) -> Dict[str, Any]:
        video_path = Path(req["video_path"])
        mode = str(req.get("mode", "full")).lower()
        force = bool(req.get("force", False))
        run_tag = req.get("run_tag") or None
        if not run_tag and req.get("run_name") and "__" in str(req["run_name"]):
            run_tag = str(req["run_name"]).split("__", 1)[1]
        auto_sermon = bool(req.get("auto_sermon", False))
        reel_ids = req.get("reel_ids") or None

        ws = service.open_workspace(
            video_path,
            out_root=self.out_root,
            force_rebuild=force,
            run_tag=run_tag,
        )

        if mode == "transcribe":
            service.transcribe(video_path, ws, force=force)
        elif mode == "editorial":
            found = service._find_transcription(ws, video_path)
            if not found["srt"]:
                found = service.transcribe(video_path, ws, force=force)
            if not found["srt"]:
                raise RuntimeError("Transkription hat keine SRT-Datei erzeugt.")
            service.curate_and_cut(
                ws,
                srt_input=found["srt"],
                transcription_json=found["json"],
                auto_sermon=auto_sermon,
                force=force,
            )
        elif mode == "render":
            service.render_reels(
                video_path,
                ws,
                reel_ids=reel_ids,
                force=force,
            )
        else:
            service.run_full_pipeline(
                video_path,
                out_root=self.out_root,
                force=force,
                run_tag=run_tag,
                auto_sermon=auto_sermon,
            )
        return {"run_name": ws.run_name}

    def start_job(self, req: Dict[str, Any]) -> JobRecord:
        job_id = uuid.uuid4().hex[:12]
        mode = str(req.get("mode", "full"))
        video_name = str(req.get("video_name", ""))

        run_settings = self.base_settings.model_copy(deep=True)
        for override_key in ("llm_provider", "blur_bg", "nvenc", "target_count", "overlay_title"):
            val = req.get(override_key)
            if val is not None and hasattr(run_settings, override_key):
                setattr(run_settings, override_key, val)
                if override_key == "llm_provider":
                    run_settings.llm_provider_explicit = True

        record = JobRecord(
            job_id=job_id,
            mode=mode,
            video_name=video_name,
            run_name=str(req.get("run_name") or ""),
        )

        def on_event(evt: PipelineEvent) -> None:
            self._publish(record, evt.to_dict())

        token = CancelToken(run_id=job_id)
        service = PipelineService(
            settings_obj=run_settings,
            event_callback=on_event,
            cancel_token=token,
        )
        record.service = service

        with self._lock:
            if any(j.status == "running" for j in self._jobs.values()):
                raise JobAlreadyRunningError("Es läuft bereits ein Job.")
            self._jobs[job_id] = record

        worker_fn = self.job_runner or self._default_worker

        def _thread_target() -> None:
            try:
                result = worker_fn(service, req) or {}
                with self._lock:
                    if result.get("run_name"):
                        record.run_name = str(result["run_name"])
                    record.status = "completed"
                    record.pct = 100.0
                    record.finished_at = datetime.now().isoformat()
                self._publish(
                    record,
                    PipelineEvent(
                        stage="pipeline",
                        status="done",
                        message="Job abgeschlossen.",
                        pct=100.0,
                        data={"run_name": record.run_name},
                    ).to_dict(),
                )
            except CancelledError as exc:
                with self._lock:
                    record.status = "cancelled"
                    record.error = str(exc)
                    record.finished_at = datetime.now().isoformat()
                self._publish(
                    record,
                    PipelineEvent(
                        stage="pipeline",
                        status="cancelled",
                        message=str(exc) or "Job abgebrochen.",
                    ).to_dict(),
                )
            except Exception as exc:
                logger.exception(f"UI Job {job_id} fehlgeschlagen: {exc}")
                with self._lock:
                    record.status = "failed"
                    record.error = str(exc)
                    record.finished_at = datetime.now().isoformat()
                self._publish(
                    record,
                    PipelineEvent(
                        stage="pipeline",
                        status="error",
                        message=str(exc),
                    ).to_dict(),
                )
            finally:
                self._publish(record, None)

        thread = threading.Thread(target=_thread_target, name=f"reel-job-{job_id}", daemon=True)
        try:
            thread.start()
        except Exception:
            with self._lock:
                self._jobs.pop(job_id, None)
            raise
        return record

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            records = list(self._jobs.values())
        records.sort(key=lambda r: r.created_at, reverse=True)
        return [r.snapshot() for r in records]

    def cancel_job(self, job_id: str) -> Optional[JobRecord]:
        record = self.get_job(job_id)
        if record is None:
            return None
        if record.service is not None and record.status == "running":
            record.service.cancel()
        return record

    def subscribe(self, job_id: str) -> Generator[Dict[str, Any], None, None]:
        record = self.get_job(job_id)
        if record is None:
            return

        q: queue.Queue = queue.Queue()
        with self._lock:
            backlog = list(record.events)
            is_done = record.status in _TERMINAL_STATUSES
            if not is_done:
                record.subscribers.append(q)

        for item in backlog:
            yield item

        if is_done:
            return

        try:
            while True:
                try:
                    item = q.get(timeout=15.0)
                except queue.Empty:
                    with self._lock:
                        if record.status in _TERMINAL_STATUSES:
                            break
                    yield {"stage": "heartbeat", "status": "ping", "message": ""}
                    continue
                if item is None:
                    break
                yield item
        finally:
            with self._lock:
                if q in record.subscribers:
                    record.subscribers.remove(q)
