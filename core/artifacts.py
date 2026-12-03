import html
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from datetime import datetime
from core.time_utils import parse_time_to_seconds

logger = logging.getLogger(__name__)

class ArtifactError(Exception):
    """Exception raised for errors in artifact management."""
    pass


def sanitize_filename(name: str) -> str:
    """Removes or replaces invalid characters for filenames."""
    return re.sub(r'[^\w\-_\.]', '_', name)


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


def generate_review_preview_html(
    spans: List[Dict[str, Any]],
    out_html: Path,
    title: str = "Reel Review Preview",
) -> Path:
    """Generate a self-contained static HTML review dashboard for human-in-the-loop QA."""
    cards: List[str] = []
    for idx, span in enumerate(spans, 1):
        clip_title = html.escape(str(span.get("title", f"Clip {idx}")))
        start_raw = str(span.get("start", "00:00:00"))
        end_raw = str(span.get("end", "00:00:00"))
        dur_sec = max(
            0.0, parse_time_to_seconds(end_raw) - parse_time_to_seconds(start_raw)
        )
        monday = span.get("monday") or {}
        friday = span.get("friday") or {}
        m_head = html.escape(str(monday.get("headline", "")))
        m_body = html.escape(str(monday.get("body", "")))
        f_head = html.escape(str(friday.get("headline", "")))
        f_body = html.escape(str(friday.get("body", "")))

        cards.append(
            f"""
            <article class="card">
              <div class="mockup">
                <div class="safe-title">{clip_title}</div>
                <div class="safe-sub">KARAOKE SUBTITLE ZONE</div>
              </div>
              <div class="meta">
                <h2>Reel {idx}: {clip_title}</h2>
                <p class="timing">{html.escape(start_raw)} &rarr; {html.escape(end_raw)} ({dur_sec:.1f}s)</p>
                <div class="caption-box">
                  <h3>Monday</h3>
                  <p><strong>{m_head}</strong></p>
                  <pre>{m_body}</pre>
                </div>
                <div class="caption-box">
                  <h3>Friday</h3>
                  <p><strong>{f_head}</strong></p>
                  <pre>{f_body}</pre>
                </div>
              </div>
            </article>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="de">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }}
    h1 {{ margin-bottom: 16px; }}
    .grid {{ display: grid; gap: 20px; }}
    .card {{ display: flex; gap: 20px; background: #1e293b; border-radius: 12px; padding: 16px; flex-wrap: wrap; }}
    .mockup {{ width: 180px; height: 320px; background: linear-gradient(180deg, #334155, #0f172a); border-radius: 10px; position: relative; flex-shrink: 0; border: 1px solid #475569; }}
    .safe-title {{ position: absolute; top: 24px; left: 10px; right: 10px; text-align: center; font-weight: 700; font-size: 13px; color: #fff; text-shadow: 0 1px 3px #000; }}
    .safe-sub {{ position: absolute; bottom: 42px; left: 10px; right: 10px; text-align: center; font-weight: 700; font-size: 11px; color: #facc15; background: rgba(0,0,0,0.45); padding: 4px; border-radius: 4px; }}
    .meta {{ flex: 1; min-width: 280px; }}
    .timing {{ color: #94a3b8; font-family: monospace; }}
    .caption-box {{ background: #0f172a; border-radius: 8px; padding: 10px; margin-top: 10px; }}
    pre {{ white-space: pre-wrap; font-family: inherit; margin: 4px 0 0; color: #cbd5e1; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)} ({len(spans)} Clips)</h1>
  <section class="grid">
    {"".join(cards)}
  </section>
</body>
</html>
"""
    return save_text(out_html, doc, overwrite=True)
