import hashlib
import html
import json
import os
import re
import shutil
import tempfile
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from loguru import logger

from core.time_utils import parse_time_to_seconds

_UMLAUT_TRANS = str.maketrans(
    {
        "ä": "ae",
        "ö": "oe",
        "ü": "ue",
        "ß": "ss",
        "Ä": "Ae",
        "Ö": "Oe",
        "Ü": "Ue",
    }
)


class ArtifactError(Exception):
    """Exception raised for errors in artifact management."""
    pass


def sanitize_filename(name: str) -> str:
    """Removes or replaces invalid characters for filenames."""
    return re.sub(r'[^\w\-_\.]', '_', name)


def slugify_identifier(name: str, max_len: int = 48) -> str:
    """Build a bounded, ASCII-safe, collision-resistant slug for folders and filenames."""
    raw = str(name or "").strip()
    transliterated = raw.translate(_UMLAUT_TRANS)
    normalized = unicodedata.normalize("NFKD", transliterated)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", ascii_only)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_-.")
    if not cleaned:
        cleaned = "item"
    if len(cleaned) <= max_len:
        return cleaned
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:6]
    head_len = max(1, max_len - 7)
    head = cleaned[:head_len].rstrip("_-.")
    if not head:
        head = "item"
    return f"{head}_{digest}"


def build_reel_filename(reel_index: int, title: str, max_title_len: int = 36) -> str:
    """Return the canonical deliverable MP4 filename for a validated reel."""
    title_slug = slugify_identifier(title, max_len=max_title_len)
    return f"reel_{int(reel_index):02d}_{title_slug}.mp4"


def save_json(path: Path, data: Union[Dict[str, Any], list], overwrite: bool = True) -> Path:
    """Saves a dictionary or list to a JSON file."""
    if path.exists() and not overwrite:
        logger.debug(f"File {path.name} already exists. Skipping save.")
        return path
        
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            raise
        logger.debug(f"Saved JSON artifact to {path}")
        return path
    except Exception as e:
        logger.error(f"Failed to save JSON to {path}: {e}")
        raise ArtifactError(f"IO Error saving JSON: {e}") from e


def load_json(path: Path) -> Union[Dict[str, Any], list]:
    """Loads a JSON file and returns its content."""
    if not path.exists():
        raise ArtifactError(f"File not found: {path}")
        
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in {path}: {e}")
        raise ArtifactError(f"Invalid JSON format: {e}") from e
    except Exception as e:
        logger.error(f"Failed to load JSON from {path}: {e}")
        raise ArtifactError(f"IO Error loading JSON: {e}") from e


def save_text(path: Path, content: str, overwrite: bool = True) -> Path:
    """Saves string content to a text file."""
    if path.exists() and not overwrite:
        logger.debug(f"File {path.name} already exists. Skipping save.")
        return path
        
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        logger.debug(f"Saved text artifact to {path}")
        return path
    except Exception as e:
        logger.error(f"Failed to save text to {path}: {e}")
        raise ArtifactError(f"IO Error saving text: {e}") from e


def append_log(path: Path, message: str) -> Path:
    """Appends a timestamped message to a log file."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().isoformat()
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] {message}\n")
        return path
    except Exception as e:
        logger.error(f"Failed to append to log {path}: {e}")
        raise ArtifactError(f"IO Error appending log: {e}") from e


class ArtifactManager:
    """
    Manages intermediate artifacts for a pipeline run to ensure reproducibility
    and support idempotent re-runs.
    """
    
    def __init__(self, base_work_dir: Path, video_path: Path, force_rebuild: bool = False):
        self.base_work_dir = Path(base_work_dir)
        self.video_path = Path(video_path)
        self.force_rebuild = force_rebuild
        
        self.stem = sanitize_filename(self.video_path.stem)
        self.work_dir = self.base_work_dir / self.stem
        self._ensure_directory_structure()
        
    def _ensure_directory_structure(self):
        """Creates the necessary directory structure."""
        self.work_dir.mkdir(parents=True, exist_ok=True)
        
    def get_path(self, artifact_name: str) -> Path:
        """Gets the absolute path for a specific artifact name."""
        return self.work_dir / artifact_name
        
    def exists(self, artifact_name: str) -> bool:
        """Checks if an artifact exists and we are not forced to rebuild."""
        path = self.get_path(artifact_name)
        return path.exists() and not self.force_rebuild

    def save_metadata(self, metadata: dict) -> None:
        """Saves run metadata for version tracking."""
        data = {
            "timestamp": datetime.now().isoformat(),
            "video_file": self.video_path.name,
            **metadata
        }
        save_json(self.get_path("metadata.json"), data)
        
    def log_step(self, step_name: str, status: str, duration_sec: Optional[float] = None, details: str = ""):
        """Logs the progress of a specific pipeline step."""
        msg = f"STEP [{step_name}] | STATUS: {status}"
        if duration_sec is not None:
            msg += f" | DURATION: {duration_sec:.2f}s"
        if details:
            msg += f" | DETAILS: {details}"
            
        append_log(self.get_path("pipeline.log"), msg)
        logger.info(msg)


class RunWorkspace:
    """Canonical per-video workspace splitting publish-ready deliverables from working files.

    Layout under ``<out_root>/<video_slug>[__<run_tag>]/``:
    - ``deliverables/``: Only final ``reel_XX_*.mp4`` files and consolidated ``reels_content.md``.
    - ``work/``: All intermediate artifacts, checkpoints, logs, render staging, and QA preview.
    """

    def __init__(
        self,
        out_root: Path,
        video_path: Path,
        *,
        force_rebuild: bool = False,
        run_tag: Optional[str] = None,
    ):
        self.out_root = Path(out_root)
        self.video_path = Path(video_path)
        self.force_rebuild = force_rebuild
        self.video_slug = slugify_identifier(self.video_path.stem, max_len=48)
        self.stem = self.video_slug
        self.run_tag = slugify_identifier(run_tag, max_len=24) if run_tag else None
        self.run_name = f"{self.video_slug}__{self.run_tag}" if self.run_tag else self.video_slug

        self.root_dir = self.out_root / self.run_name
        self.deliverables_dir = self.root_dir / "deliverables"
        self.work_dir = self.root_dir / "work"

        self.precut_dir = self.work_dir / "00_precut"
        self.transcription_dir = self.work_dir / "01_transcription"
        self.editorial_dir = self.work_dir / "02_editorial"
        self.render_dir = self.work_dir / "03_render"
        self.review_dir = self.work_dir / "review"
        self.logs_dir = self.work_dir / "logs"

        self.manifest_path = self.work_dir / "manifest.json"
        self.pipeline_log_path = self.logs_dir / "pipeline.log"

        self.captions_md_path = self.deliverables_dir / "reels_content.md"
        self.preview_html_path = self.review_dir / "preview.html"
        self.spans_json_path = self.editorial_dir / "reel_spans.json"
        self.spans_md_path = self.editorial_dir / "highlight_spans.md"
        self.highlights_json_path = self.editorial_dir / "highlights.json"
        self.render_plan_path = self.render_dir / "render_plan.json"

        self.ensure_directories()

    def ensure_directories(self) -> None:
        for directory in (
            self.deliverables_dir,
            self.transcription_dir,
            self.editorial_dir,
            self.render_dir,
            self.review_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_stage_hash(payload: Dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def source_fingerprint(self) -> Dict[str, Any]:
        fp: Dict[str, Any] = {"name": self.video_path.name}
        try:
            st = self.video_path.stat()
            fp["size"] = st.st_size
            fp["mtime_ns"] = st.st_mtime_ns
        except OSError:
            pass
        return fp

    def load_manifest(self) -> Dict[str, Any]:
        if not self.manifest_path.exists():
            return {}
        try:
            data = load_json(self.manifest_path)
            return data if isinstance(data, dict) else {}
        except ArtifactError:
            return {}

    def update_manifest(self, updates: Dict[str, Any]) -> Path:
        manifest = self.load_manifest()
        manifest.setdefault("video_slug", self.video_slug)
        manifest.setdefault("run_name", self.run_name)
        manifest["source_fingerprint"] = self.source_fingerprint()
        manifest["updated_at"] = datetime.now().isoformat()
        for key, value in updates.items():
            if key == "stages" and isinstance(value, dict):
                stages = manifest.setdefault("stages", {})
                if isinstance(stages, dict):
                    stages.update(value)
                else:
                    manifest["stages"] = dict(value)
            else:
                manifest[key] = value
        return save_json(self.manifest_path, manifest)

    def is_stage_fresh(
        self,
        stage: str,
        stage_hash: str,
        required_paths: Sequence[Path],
    ) -> bool:
        if self.force_rebuild:
            return False
        if not required_paths:
            return False
        for req in required_paths:
            path = Path(req)
            if not path.exists() or path.stat().st_size == 0:
                return False
        manifest = self.load_manifest()
        if manifest.get("source_fingerprint") != self.source_fingerprint():
            return False
        stage_info = (manifest.get("stages") or {}).get(stage)
        if not isinstance(stage_info, dict):
            return False
        return stage_info.get("config_hash") == stage_hash

    def mark_stage_complete(
        self,
        stage: str,
        stage_hash: str,
        outputs: Optional[Dict[str, Any]] = None,
    ) -> Path:
        return self.update_manifest(
            {
                "stages": {
                    stage: {
                        "config_hash": stage_hash,
                        "completed_at": datetime.now().isoformat(),
                        "outputs": outputs or {},
                    }
                }
            }
        )

    def sync_social_copy(self, source_md: Path) -> Path:
        src = Path(source_md)
        if not src.exists():
            raise ArtifactError(f"Social copy source not found: {src}")
        self.deliverables_dir.mkdir(parents=True, exist_ok=True)
        if src.resolve() != self.captions_md_path.resolve():
            content = src.read_text(encoding="utf-8")
            save_text(self.captions_md_path, content, overwrite=True)
        return self.captions_md_path

    def prune_stale_deliverables(self, expected_filenames: Sequence[str]) -> List[Path]:
        """Remove orphaned MP4 or stray .part.mp4 files from deliverables/."""
        keep = {str(name) for name in expected_filenames if name}
        removed: List[Path] = []
        if not self.deliverables_dir.exists():
            return removed
        for candidate in sorted(self.deliverables_dir.iterdir()):
            if not candidate.is_file():
                continue
            if candidate.suffix.lower() == ".mp4" and candidate.name not in keep:
                try:
                    candidate.unlink()
                    removed.append(candidate)
                except OSError as exc:
                    logger.warning(f"Konnte veraltetes Deliverable nicht entfernen ({candidate.name}): {exc}")
        return removed

    def link_or_copy_transcription_from(self, base_workspace: "RunWorkspace") -> List[Path]:
        """Reuse transcription artifacts from a base workspace (e.g. when using --run-tag)."""
        reused: List[Path] = []
        if not base_workspace.transcription_dir.exists():
            return reused
        self.transcription_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted(base_workspace.transcription_dir.iterdir()):
            if not src.is_file():
                continue
            dst = self.transcription_dir / src.name
            if dst.exists() or dst.resolve() == src.resolve():
                continue
            shutil.copy2(src, dst)
            reused.append(dst)
        return reused

    def log_step(
        self,
        step_name: str,
        status: str,
        duration_sec: Optional[float] = None,
        details: str = "",
    ) -> None:
        msg = f"STEP [{step_name}] | STATUS: {status}"
        if duration_sec is not None:
            msg += f" | DURATION: {duration_sec:.2f}s"
        if details:
            msg += f" | DETAILS: {details}"
        append_log(self.pipeline_log_path, msg)
        logger.info(msg)


def generate_review_preview_html(
    spans: List[Dict[str, Any]],
    out_html: Path,
    title: str = "Reel Review Preview",
    deliverables_rel_prefix: str = "../../deliverables",
) -> Path:
    """Generate a self-contained interactive HTML review dashboard for human-in-the-loop QA.

    Supports live editing of clip titles, start/end timestamps, and Monday/Friday
    captions, toggling individual clips, local 9:16 video playback when deliverable
    filenames are present, and one-click client-side export of ``reel_spans.json``
    and ``reels_content.md`` (works offline via ``file://``).
    """
    cards: List[str] = []
    initial_payload: List[Dict[str, Any]] = []
    for idx, span in enumerate(spans, 1):
        raw_title = str(span.get("title", f"Clip {idx}"))
        clip_title = html.escape(raw_title)
        start_raw = str(span.get("start", "00:00:00"))
        end_raw = str(span.get("end", "00:00:00"))
        reel_id = str(span.get("reel_id") or f"reel_{idx:02d}")
        filename = str(span.get("filename") or "").strip()
        dur_sec = max(
            0.0, parse_time_to_seconds(end_raw) - parse_time_to_seconds(start_raw)
        )
        monday = span.get("monday") or {}
        friday = span.get("friday") or {}
        m_head_raw = str(monday.get("headline", ""))
        m_body_raw = str(monday.get("body", ""))
        f_head_raw = str(friday.get("headline", ""))
        f_body_raw = str(friday.get("body", ""))
        m_head = html.escape(m_head_raw)
        m_body = html.escape(m_body_raw)
        f_head = html.escape(f_head_raw)
        f_body = html.escape(f_body_raw)

        entry_payload: Dict[str, Any] = {
            "enabled": True,
            "reel_id": reel_id,
            "start": start_raw,
            "end": end_raw,
            "title": raw_title,
            "monday": {"headline": m_head_raw, "body": m_body_raw},
            "friday": {"headline": f_head_raw, "body": f_body_raw},
            "finalized": bool(span.get("finalized", True)),
        }
        if filename:
            entry_payload["filename"] = filename
        initial_payload.append(entry_payload)

        if filename:
            video_src = html.escape(f"{deliverables_rel_prefix.rstrip('/')}/{filename}")
            media_block = (
                f'<div class="video-wrap">'
                f'<video class="reel-video" controls preload="metadata" src="{video_src}"></video>'
                f'<div class="file-tag">{html.escape(filename)}</div>'
                f"</div>"
            )
        else:
            media_block = (
                '<div class="mockup" aria-label="9:16 Safe-Zone Vorschau">'
                f'<div class="safe-title" data-preview-title>{clip_title}</div>'
                '<div class="safe-icons">♥<br/>💬<br/>↗</div>'
                '<div class="safe-sub">KARAOKE SUBTITLE ZONE</div>'
                "</div>"
            )

        cards.append(
            f"""
            <article class="card" data-index="{idx - 1}">
              {media_block}
              <div class="meta">
                <div class="card-header">
                  <h2>Reel {idx}: <span data-heading-title>{clip_title}</span></h2>
                  <label class="toggle"><input type="checkbox" data-field="enabled" checked /> Rendern</label>
                </div>
                <p class="timing" data-timing-summary>{html.escape(start_raw)} &rarr; {html.escape(end_raw)} ({dur_sec:.1f}s)</p>
                <div class="edit-row">
                  <label>Titel<input type="text" data-field="title" value="{clip_title}" /></label>
                  <label>Start<input type="text" data-field="start" value="{html.escape(start_raw)}" /></label>
                  <label>Ende<input type="text" data-field="end" value="{html.escape(end_raw)}" /></label>
                </div>
                <div class="caption-box">
                  <h3>Monday</h3>
                  <input type="text" data-field="monday.headline" value="{m_head}" placeholder="Headline" />
                  <textarea rows="4" data-field="monday.body">{m_body}</textarea>
                </div>
                <div class="caption-box">
                  <h3>Friday</h3>
                  <input type="text" data-field="friday.headline" value="{f_head}" placeholder="Headline" />
                  <textarea rows="4" data-field="friday.body">{f_body}</textarea>
                </div>
              </div>
            </article>
            """
        )

    safe_json_blob = json.dumps(initial_payload, ensure_ascii=False).replace("</", "<\\/")

    doc = f"""<!DOCTYPE html>
<html lang="de">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }}
    .topbar {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 16px; }}
    h1 {{ margin: 0; font-size: 22px; }}
    .actions {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    button {{ background: #2563eb; color: #fff; border: 0; border-radius: 8px; padding: 8px 14px; font-weight: 600; cursor: pointer; }}
    button.secondary {{ background: #334155; }}
    button:hover {{ filter: brightness(1.1); }}
    .status {{ font-size: 13px; color: #38bdf8; min-height: 18px; margin-bottom: 12px; }}
    .grid {{ display: grid; gap: 20px; }}
    .card {{ display: flex; gap: 20px; background: #1e293b; border-radius: 12px; padding: 16px; flex-wrap: wrap; border: 1px solid #334155; }}
    .card.disabled {{ opacity: 0.45; }}
    .card-header {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; }}
    .card-header h2 {{ margin: 0; font-size: 18px; }}
    .toggle {{ font-size: 13px; color: #cbd5e1; display: flex; align-items: center; gap: 6px; cursor: pointer; }}
    .video-wrap {{ width: 200px; flex-shrink: 0; display: flex; flex-direction: column; gap: 6px; }}
    .reel-video {{ width: 200px; height: 356px; border-radius: 10px; background: #020617; border: 1px solid #475569; object-fit: contain; }}
    .file-tag {{ font-size: 11px; color: #94a3b8; font-family: monospace; word-break: break-all; }}
    .mockup {{ width: 180px; height: 320px; background: linear-gradient(180deg, #334155, #0f172a); border-radius: 10px; position: relative; flex-shrink: 0; border: 1px solid #475569; overflow: hidden; }}
    .safe-title {{ position: absolute; top: 30px; left: 14px; right: 14px; text-align: center; font-weight: 700; font-size: 12px; color: #fff; background: rgba(0,0,0,0.55); padding: 5px 6px; border-radius: 6px; }}
    .safe-icons {{ position: absolute; right: 6px; bottom: 86px; text-align: center; font-size: 12px; color: rgba(255,255,255,0.55); line-height: 1.6; }}
    .safe-sub {{ position: absolute; bottom: 72px; left: 18px; right: 26px; text-align: center; font-weight: 700; font-size: 10px; color: #facc15; background: rgba(0,0,0,0.5); padding: 4px; border-radius: 4px; }}
    .meta {{ flex: 1; min-width: 280px; }}
    .timing {{ color: #94a3b8; font-family: monospace; margin: 6px 0 10px; }}
    .edit-row {{ display: grid; grid-template-columns: 2fr 1fr 1fr; gap: 8px; margin-bottom: 10px; }}
    .edit-row label {{ display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: #94a3b8; }}
    input[type="text"], textarea {{ width: 100%; box-sizing: border-box; background: #0f172a; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px; padding: 6px 8px; font-family: inherit; font-size: 13px; }}
    .caption-box {{ background: #0f172a; border-radius: 8px; padding: 10px; margin-top: 10px; display: flex; flex-direction: column; gap: 6px; }}
    .caption-box h3 {{ margin: 0; font-size: 13px; color: #94a3b8; }}
  </style>
</head>
<body>
  <header class="topbar">
    <h1>{html.escape(title)} ({len(spans)} Clips)</h1>
    <div class="actions">
      <button type="button" id="btn-export-json">reel_spans.json exportieren</button>
      <button type="button" id="btn-export-md" class="secondary">reels_content.md exportieren</button>
      <button type="button" id="btn-copy-json" class="secondary">JSON kopieren</button>
    </div>
  </header>
  <div class="status" id="export-status"></div>
  <section class="grid">
    {"".join(cards)}
  </section>
  <script id="initial-spans" type="application/json">{safe_json_blob}</script>
  <script>
    (function () {{
      const state = JSON.parse(document.getElementById("initial-spans").textContent || "[]");
      const statusEl = document.getElementById("export-status");

      function parseSec(val) {{
        const parts = String(val || "").trim().replace(",", ".").split(":").map(Number);
        if (parts.some((n) => !Number.isFinite(n))) return 0;
        if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
        if (parts.length === 2) return parts[0] * 60 + parts[1];
        return parts[0] || 0;
      }}

      function buildExportSpans() {{
        return state
          .filter((item) => item.enabled)
          .map(({{ enabled, ...rest }}) => ({{ ...rest, finalized: true }}));
      }}

      function buildExportMarkdown() {{
        return buildExportSpans()
          .map((item, i) => [
            `### Reel ${{i + 1}}: ${{item.title}}`,
            item.filename ? `**Video:** \\`${{item.filename}}\\`` : "",
            `**Clip:** ${{item.start}} - ${{item.end}}`,
            "",
            "#### 🗓️ MONDAY",
            `**Headline:** ${{item.monday.headline}}`,
            "",
            item.monday.body,
            "",
            "#### ⛪ FRIDAY",
            `**Headline:** ${{item.friday.headline}}`,
            "",
            item.friday.body,
            "",
            "---",
          ].filter((line, idx) => !(idx === 1 && line === "")).join("\\n"))
          .join("\\n\\n");
      }}

      function downloadFile(filename, content, mime) {{
        const blob = new Blob([content], {{ type: mime }});
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = filename;
        a.click();
        URL.revokeObjectURL(url);
        statusEl.textContent = `${{filename}} exportiert (${{buildExportSpans().length}} aktive Clips).`;
      }}

      document.querySelectorAll(".card").forEach((card) => {{
        const idx = Number(card.dataset.index);
        card.addEventListener("input", (ev) => {{
          const target = ev.target;
          const field = target.dataset.field;
          if (!field || !state[idx]) return;
          if (field === "enabled") {{
            state[idx].enabled = Boolean(target.checked);
            card.classList.toggle("disabled", !state[idx].enabled);
          }} else if (field.includes(".")) {{
            const [group, key] = field.split(".");
            state[idx][group][key] = target.value;
          }} else {{
            state[idx][field] = target.value;
            if (field === "title") {{
              const previewTitle = card.querySelector("[data-preview-title]");
              if (previewTitle) previewTitle.textContent = target.value;
              card.querySelector("[data-heading-title]").textContent = target.value;
            }}
            if (field === "start" || field === "end") {{
              const dur = Math.max(0, parseSec(state[idx].end) - parseSec(state[idx].start));
              card.querySelector("[data-timing-summary]").textContent =
                `${{state[idx].start}} -> ${{state[idx].end}} (${{dur.toFixed(1)}}s)`;
            }}
          }}
        }});
      }});

      document.getElementById("btn-export-json").addEventListener("click", () => {{
        downloadFile("reel_spans.json", JSON.stringify(buildExportSpans(), null, 2), "application/json;charset=utf-8");
      }});
      document.getElementById("btn-export-md").addEventListener("click", () => {{
        downloadFile("reels_content.md", buildExportMarkdown(), "text/markdown;charset=utf-8");
      }});
      document.getElementById("btn-copy-json").addEventListener("click", async () => {{
        const text = JSON.stringify(buildExportSpans(), null, 2);
        if (navigator.clipboard) {{
          await navigator.clipboard.writeText(text);
          statusEl.textContent = `JSON in Zwischenablage kopiert (${{buildExportSpans().length}} aktive Clips).`;
        }}
      }});
    }})();
  </script>
</body>
</html>
"""
    return save_text(out_html, doc, overwrite=True)
