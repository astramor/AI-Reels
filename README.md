# PythonReels (`ai-reels`)

Automated video-highlight and 9:16 social reel pipeline built on WhisperX, multi-provider LLMs, MediaPipe tracking, and FFmpeg. It turns long-form 16:9 recordings (such as sermons, talks, or podcasts) into publish-ready vertical MP4 reels with word-level karaoke subtitles, EBU R128 speech normalization, background music ducking, and matched social media copy.

## Capabilities

- **Transcription & Word Alignment:** Runs WhisperX (`domains/transcription/whisperx_runner.py`) to generate `.srt` and word-timestamped `.json` transcripts, with optional CUDA/float16 acceleration, `--no-cudnn` fallback (`CT2_USE_CUDNN=0`), and optional speaker diarization.
- **Sermon Isolation & Highlight Curation:** Detects sermon boundaries (`--auto-sermon` with optional LLM verification via `verify_sermon_bounds` or explicit `sermon_windows.yaml` pre-cuts), extracts candidate highlights, scores and balances them across the timeline (`domains/highlights/scoring.py`), and cuts clean clip boundaries bidirectionally using LLM + prosodic cue rules (`domains/highlights/cutter.py`).
- **Social Media Copy & Review Preview:** Generates clip titles, Monday/Friday captions with configurable hashtags (`default_hashtags`), and next-Sunday church schedule details (`domains/social/captions.py`, `domains/social/church_schedule.py`), consolidated into `deliverables/reels_content.md` alongside an offline HTML review sheet (`work/review/preview.html`).
- **Smart 9:16 Video & Audio Rendering:** Supports both blurred-background framing (`blur_bg`) and MediaPipe face/pose tracking (`domains/vision/tracker.py`) with keyframe reduction for FFmpeg filter graphs, word-level ASS karaoke subtitles (`domains/transcription/processor.py`), optional title overlays, color grading, NVENC encoding with automatic CPU (`libx264`) fallback, EBU R128 speech processing (`-14 LUFS`, `-1.0 dB` true peak), and sidechain-ducked background music (`domains/video/renderer.py`).
- **Unified Workspace & Resumability:** Separates publish-ready outputs (`deliverables/`) from intermediate files (`work/`) per video, tracks stage config hashes and source fingerprints in `work/manifest.json`, prunes stale MP4 deliverables on re-render, and supports versioned runs via `--run-tag` that copy existing transcriptions from the base run.
- **Batch Orchestration & Local Web Studio:** Processes entire input folders with per-video failure isolation (`batch_reels.py`), provides a thread-safe headless service facade (`core/service.py`), and includes an optional localhost-only (`127.0.0.1`) FastAPI Web UI (`ui/`) for live SSE job monitoring, HTTP Range video playback, inline caption/timestamp editing, and selective per-reel re-rendering.

---

## Requirements & Setup

### System Prerequisites

- Linux with Python `>= 3.10`
- `uv` (recommended) or standard Python virtual environment
- `ffmpeg` and `ffprobe` on `PATH`
- Optional: NVIDIA GPU with CUDA drivers for WhisperX GPU transcription and `h264_nvenc` encoding (see [CUDNN_TROUBLESHOOTING.md](CUDNN_TROUBLESHOOTING.md) if `CT2_USE_CUDNN=0` / `--no-cudnn` is needed)
- Optional: local Ollama (`http://127.0.0.1:11434`) or `llama-server`, or API credentials for OpenRouter, Google Gemini, or OpenAI

### Installation

```bash
# Install core pipeline dependencies
uv sync

# Include optional local Web Studio dependencies (FastAPI, Uvicorn, Jinja2)
uv sync --extra gui

# Include dev/test dependencies (pytest)
uv sync --group dev
```

### Configuration & Secrets

Configuration is loaded by `core/config.py` (`Settings.from_yaml()`) with strict precedence:

```text
CLI / explicit overrides  >  Environment variables  >  .env  >  config.yaml  >  Settings defaults
```

1. Copy the environment template and set your provider credentials:

   ```bash
   cp example.env .env
   ```

2. Keep API keys strictly in `.env` or shell environment variables (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`). Never store plaintext API keys in `config.yaml`; empty YAML values never overwrite populated environment variables.
3. Adjust workflow defaults in `config.yaml` (paths, WhisperX options, span durations, rendering, face tracking, LLM providers, per-step `llm_steps` overrides, and `default_hashtags`).

> **Precedence note:** Because `.env` takes precedence over `config.yaml`, any uncommented non-empty key in `.env` (for example `WHISPER_MODEL`, `FFMPEG_CRF`, `FFMPEG_PRESET`, or `BLUR_BG`) overrides the corresponding value in `config.yaml`.

---

## Unified Output & Workspace Layout

Every single-video run, batch item, and Web Studio job writes into a deterministic workspace under `out_root` (default: `output/`):

```text
output/
├── <video_slug>[__<run_tag>]/
│   ├── deliverables/                         # Publish-ready files only
│   │   ├── reel_01_<Title_Slug>.mp4
│   │   ├── reel_02_<Title_Slug>.mp4
│   │   └── reels_content.md                  # Consolidated titles, timestamps & Monday/Friday captions
│   └── work/                                 # Intermediate artifacts, checkpoints & logs
│       ├── manifest.json                     # Source fingerprint & per-stage config hashes
│       ├── 01_transcription/                 # WhisperX .srt/.json and <slug>_predigt.srt
│       ├── 02_editorial/                     # summary.md, highlights.json, reel_spans.json,
│       │                                     # highlight_spans.md, checkpoints, transcription_corrected.json
│       ├── 03_render/                        # render_plan.json, per-clip .ass/.srt, atomic .part.mp4 staging
│       ├── review/
│       │   └── preview.html                  # Offline HTML review dashboard (links to ../../deliverables/)
│       └── logs/
│           └── pipeline.log                  # Per-video loguru + step log
└── _batch_logs/
    └── batch_YYYY-MM-DD_HH-MM-SS.json        # Per-video status summary written by batch_reels.py
```

- **Deliverable Naming Contract:** Each validated reel is assigned a deterministic `reel_id` (`reel_01`, `reel_02`, ...) and ASCII-safe filename (`reel_01_<Title_Slug>.mp4` via `build_reel_filename()` in `core/artifacts.py`). The exact filename is recorded in `reel_spans.json` and referenced in `deliverables/reels_content.md` (`**Video:** \`reel_01_...\``).
- **Atomic Writes & Stale Cleanup:** Clips render to `.part.mp4` inside `work/03_render/` and move atomically into `deliverables/` on success. After a full render pass, `RunWorkspace.prune_stale_deliverables()` removes orphaned `.mp4` files from `deliverables/` that are no longer part of the current span set.
- **Stage Caching & Invalidation:** `work/manifest.json` stores the source video fingerprint (`name`, `size`, `mtime_ns`) and SHA-256 config hashes per stage (`transcription`, `editorial`, `render`). Changing render settings (such as `blur_bg`, `overlay_title`, `ffmpeg_crf`, or `loudnorm`) automatically invalidates cached clips without requiring manual deletion; pass `--force` to rebuild all stages unconditionally.
- **Versioned Runs with `--run-tag`:** Passing `--run-tag v2` creates `output/<video_slug>__v2/` so you can test alternative prompts, LLM models, or visual settings without overwriting the base `deliverables/`. `RunWorkspace.link_or_copy_transcription_from()` automatically copies existing transcription artifacts from the base `output/<video_slug>/work/01_transcription/` workspace to avoid re-running WhisperX.

---

## Usage & Operations

### 1. Single-Video CLI (`main.py` / `pythonreels` / `run_reel.sh`)

Run the complete pipeline for one video (transcribes with WhisperX if no SRT/JSON is supplied, builds highlights/spans, and renders all reels):

```bash
.venv/bin/python main.py --video input/sermon.mp4
# or via the installed console script:
uv run pythonreels --video input/sermon.mp4
```

Helper shell wrapper (automatically forwards matching sibling `.srt` and `.json` files next to the input video and writes to `output/`):

```bash
./run_reel.sh input/sermon.mp4
./run_reel.sh input/sermon.mp4 --llm-provider openrouter --nvenc --run-tag v2
```

Common `main.py` flags:

- `--video PATH` (required): source 16:9 video.
- `--out_dir PATH` / `--out-root PATH`: output root directory (default from `settings.out_root`, `output`).
- `--run-tag TAG`: create a versioned workspace `<video_slug>__<tag>` sharing transcription from the base run.
- `--spans_json PATH`: skip editorial generation and render directly from an existing spans JSON.
- `--srt_input PATH`, `--transcription_json PATH`, `--subtitles PATH`: provide pre-existing transcripts/subtitles.
- `--music_dir PATH`: directory containing `.mp3`/`.wav` background tracks.
- `--config PATH`: load an alternate YAML configuration file.
- `--llm-provider`, `--llm-model`, `--openrouter-model`, `--gemini-model`, `--ollama-model`, `--llm-fallback-provider`: override LLM selection.
- `--blur-bg` / `--no-blur-bg` (alias `--blur_bg`), `--nvenc` / `--no-nvenc`: toggle blurred background or NVIDIA NVENC hardware encoding (falls back to `libx264` if `h264_nvenc` is unavailable).
- `--dry-run`: print redacted settings, run LLM preflight check, and preview planned paths/clips without executing.
- `--force`: regenerate all artifacts even if cached.
- `--verbose`: enable `DEBUG` logging.

### 2. Batch Processing (`batch_reels.py`)

Process every video (`.mp4`, `.mov`, `.mkv`, `.m4v`, `.avi`, `.webm`) in `input_dir` into individual workspaces under `out_root`:

```bash
.venv/bin/python batch_reels.py --input_dir input --out_root output
```

Useful operational patterns:

```bash
# Dry-run with LLM preflight across all configured workflow steps
.venv/bin/python batch_reels.py --input_dir input --out_root output --dry-run

# Non-interactive batch run with auto-sermon detection and version tag
.venv/bin/python batch_reels.py \
  --input_dir input \
  --out_root output \
  --run-tag experiment-1 \
  --auto-sermon \
  --no-confirm-spans \
  --no-confirm-subtitles

# Override LLM provider and per-step models
.venv/bin/python batch_reels.py \
  --llm-provider openrouter \
  --llm-model deepseek/deepseek-v4.1-flash \
  --title-model gemini-3.6-flash \
  --blur-bg \
  --nvenc
```

Key `batch_reels.py` behaviors:

- **Pre-cut Manifest (`sermon_windows.yaml`):** If `--manifest` (default: `sermon_windows.yaml`) exists and contains entries matching files in `--raw_dir` (default: `raw_videos/`), `process_pre_cuts()` performs frame-accurate `libx264` pre-cuts into `input_dir` before processing.
- **Interactive QA Pauses:** `confirm_spans: true` and `confirm_subtitles: true` (enabled in `config.yaml`) pause in interactive terminals (`isatty()`) so you can inspect `work/02_editorial/reel_spans.json` or temporary per-clip subtitle slices before rendering. In non-interactive shells, pauses are skipped automatically with a warning.
- **Per-Video Failure Isolation:** If one video fails, `batch_reels.py` logs the error, continues with the remaining videos, and records the full status list in `<out_root>/_batch_logs/batch_<timestamp>.json`.
- **Stage Toggles:** Any stage can be enabled/disabled via `--whisper`/`--no-whisper`, `--build-spans`/`--no-build-spans`, and `--render`/`--no-render`. Run `.venv/bin/python batch_reels.py --help` for the complete flag list.

### 3. Local Web Studio (`ui/`)

Launch the offline localhost Web UI (binds to `127.0.0.1:8420` by default, zero external CDN dependencies):

```bash
.venv/bin/python -m ui.app --open
# or via the installed entry point:
uv run --extra gui pythonreels-ui --open
```

Options: `--host`, `--port`, `--input-dir`, `--out-root`, `--config`, `--open`, `--verbose`.

Features exposed over `127.0.0.1`:
- Live LLM preflight indicator (API keys are masked).
- Source video selector and job launcher (`full`, `transcribe`, `editorial`, `render` modes, `run_tag`, `blur_bg`, `auto_sermon`, `force`).
- Real-time job progress bar, collapsible log stream via Server-Sent Events (`/api/jobs/{job_id}/events`), and run-scoped mid-flight cancellation (`/api/jobs/{job_id}/cancel`).
- Workspace review cards with HTTP `206` byte-range `<video>` playback, toggleable 9:16 safe-zone overlays, inline editing of clip titles, `start`/`end` timestamps, and Monday/Friday captions (validated for overlaps and synced back to both `work/02_editorial/reel_spans.json` and `deliverables/reels_content.md`), plus selective single-reel or full-workspace re-rendering and `xdg-open` shortcut to `deliverables/`.

### 4. Standalone Stage Scripts & Utilities

Individual pipeline stages can also be invoked directly:

```bash
# 1) Summarize an SRT transcript and extract highlight candidates
.venv/bin/python srt_summarizer_local.py \
  --srt output/sermon/work/01_transcription/sermon.srt \
  --out_dir output/sermon/work/02_editorial \
  --max-highlights 10 \
  --auto-sermon \
  --export-sermon-srt output/sermon/work/01_transcription/sermon_predigt.srt

# 2) Score candidates, cut clip spans, and generate titles + social copy
.venv/bin/python build_highlight_spans.py \
  --highlights output/sermon/work/02_editorial/highlights.json \
  --srt output/sermon/work/01_transcription/sermon_predigt.srt \
  --transcription-json output/sermon/work/01_transcription/sermon.json \
  --out-md output/sermon/work/02_editorial/highlight_spans.md \
  --out-json output/sermon/work/02_editorial/reel_spans.json \
  --captions-out output/sermon/deliverables/reels_content.md \
  --preview-out output/sermon/work/review/preview.html \
  --llm-titles

# 3) Render reels from an existing spans JSON
.venv/bin/python video_highlight_pipeline_smart.py \
  --video input/sermon.mp4 \
  --spans_json output/sermon/work/02_editorial/reel_spans.json \
  --out_dir output \
  --blur-bg \
  --nvenc

# 4) Discover or select available models for Ollama, Gemini, or OpenRouter
.venv/bin/python check_models.py --provider openrouter --search deepseek
```

---

## Configuration Overview

### Supported LLM Providers

Set `LLM_PROVIDER` (or `llm_provider` in `config.yaml`) to one of:

- `ollama` — local Ollama server (`OLLAMA_HOST`, `OLLAMA_MODEL`)
- `openrouter` — OpenRouter API (`OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL`, `OPENROUTER_MODEL`, `OPENROUTER_JSON_MODE`)
- `gemini` (or `gemini-api`) — native Google GenAI SDK (`GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_REQUEST_DELAY`)
- `openai` — OpenAI or any OpenAI-compatible endpoint such as vLLM/LM Studio (`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`)
- `llama-server` — local OpenAI-compatible `llama-server` (`LLAMA_SERVER_BASE_URL`, `LLAMA_SERVER_MODEL`)

Optional fallback and per-step routing:
- `llm_fallback_provider` (default: `ollama`) handles automatic failover on primary provider errors.
- `llm_steps` in `config.yaml` (or `*_LLM_PROVIDER` / `*_LLM_MODEL` in `.env`, e.g., `SCORING_LLM_MODEL`) lets you assign different providers/models/thinking budgets to individual workflow steps (`bounds`, `summarizer`, `scout`, `reduce`, `scoring`, `cutting`, `titles`, `captions`, `spelling`).

### Notable Settings (`core/config.py` / `config.yaml`)

| Area | Key Settings |
| --- | --- |
| Paths | `input_dir`, `raw_dir`, `out_root`, `manifest` (`manifest_path`), `music_dir` |
| WhisperX | `whisper_model`, `whisper_language`, `whisper_device`, `whisper_compute_type`, `whisper_batch_size`, `no_cudnn`, `enable_alignment`, `vad_method`, `diarization_enabled` |
| Editorial / Spans | `target_count`, `max_highlights`, `min_gap_sec`, `span_min`, `span_max`, `span_target_min`, `span_target_max`, `title_min`, `title_max`, `spelling_mode` (`off` \| `clips` \| `sermon`), `verify_sermon_bounds`, `default_hashtags`, `church_location` |
| Video / Audio | `nvenc`, `crf` (`ffmpeg_crf`), `preset` (`ffmpeg_preset`), `audio_bitrate` (`ffmpeg_audio_bitrate`), `blur_bg`, `color_grade`, `overlay_title`, `subtitle_style`, `loudnorm`, `audio_denoise`, `music_volume`, `ducking_*`, `max_parallel_renders` |
| Vision Tracking | `face_track`, `face_detect_on_start`, `face_first_robust`, `face_sample_rate`, `face_min_conf`, `face_smooth_sec`, `face_keys`, `face_use_pose_fallback` |

---

## Architecture

### Data Flow

```text
input/<video>.mp4  (or raw_videos/ + sermon_windows.yaml pre-cut)
        │
        ▼
[1. Transcription]   domains/transcription/whisperx_runner.py  ──► work/01_transcription/*.srt, *.json
        │
        ▼
[2. Summarizer]      srt_summarizer_local.py + domains/llm/    ──► work/02_editorial/summary.md, highlights.json
        │                                                          work/01_transcription/<slug>_predigt.srt
        ▼
[3. Span & Copy]     build_highlight_spans.py                  ──► work/02_editorial/reel_spans.json, highlight_spans.md
                     + domains/highlights/{scoring,cutter}.py  ──► deliverables/reels_content.md
                     + domains/social/{captions,church_schedule}.py
                                                               ──► work/review/preview.html
        │
        ▼
[4. Tracking &       video_highlight_pipeline_smart.py         ──► work/03_render/render_plan.json, *.ass, .part.mp4
    Rendering]       + domains/vision/tracker.py               ──► deliverables/reel_01_<Title>.mp4 ...
                     + domains/transcription/processor.py
                     + domains/video/{renderer,media,hardware}.py
```

### Module Layout

```text
.
├── main.py                              # Single-video CLI entry point (`pythonreels`)
├── batch_reels.py                       # Multi-video batch orchestrator + manifest pre-cuts
├── run_reel.sh                          # Convenience bash wrapper around main.py
├── srt_summarizer_local.py              # Transcript summarization, sermon bounds & highlight extraction
├── build_highlight_spans.py             # Span orchestration CLI delegating to domains/highlights & domains/social
├── video_highlight_pipeline_smart.py    # Core 9:16 rendering pipeline & single-pass batch renderer
├── check_models.py                      # On-demand LLM model catalog discovery & selection
├── config.yaml / example.env            # Default configuration & environment variable template
├── core/
│   ├── artifacts.py                     # RunWorkspace, slug/filename builders, manifest hashing, review HTML
│   ├── commands.py                      # Subprocess runner, secret redaction, ProcessRegistry, CancelToken, FFmpeg progress parser
│   ├── config.py                        # Pydantic BaseSettings + .env/YAML precedence loader
│   ├── llm_client.py                    # UnifiedLLM client (Ollama, OpenRouter, Gemini, OpenAI, llama-server) + fallback
│   ├── logging_setup.py                 # Loguru console/file setup + stdlib logging bridge
│   ├── model_catalog.py                 # Remote/local provider model discovery and cache
│   ├── prompts.py                       # Provider-aware prompts for summarization, scoring, cutting & copy
│   ├── schemas.py                       # Structured JSON schemas for LLM responses
│   ├── service.py                       # Headless, thread-safe PipelineService facade with PipelineEvent stream
│   ├── span_contract.py                 # ClipSpan validation, boundary rules & overlap checks
│   └── time_utils.py                    # Timestamp parsing and formatting helpers
├── domains/
│   ├── highlights/                      # parser.py, models.py, scoring.py, cutter.py, pipeline.py, errors.py
│   ├── llm/                             # summarizer.py, errors.py
│   ├── social/                          # captions.py, church_schedule.py
│   ├── transcription/                   # whisperx_runner.py, processor.py (karaoke ASS/SRT + spelling sync)
│   ├── video/                           # renderer.py (FFmpeg graphs & EBU R128), media.py (ffprobe), hardware.py (NVENC)
│   └── vision/                          # tracker.py (MediaPipe face/pose tracking & keyframe smoothing)
├── ui/
│   ├── app.py                           # Localhost FastAPI server (`pythonreels-ui`), API routes & HTTP Range streaming
│   ├── job_manager.py                   # Background PipelineService runner, SSE pub/sub & cancellation
│   └── templates/index.html             # Self-contained offline Studio UI
├── tests/                               # Pytest unit, contract, service, and Web UI API tests
└── old_files/                           # Deprecated legacy scripts (excluded from active architecture and linting)
```

---

## Logging & Verification

### Logs

- `core/logging_setup.py` configures `loguru` for console/file output and intercepts Python `stdlib` logging (`core.commands`, `domains.video.hardware`, etc.) via `_InterceptHandler`.
- **Per-video logs:** Written to `<out_root>/<run_name>/work/logs/pipeline.log` (50 MB rotation, 10-day retention).
- **Batch CLI logs:** `batch_reels.py` writes both global batch logs (`<out_root>/_batch_logs/batch_{time}.log`) and structured JSON summaries (`<out_root>/_batch_logs/batch_<timestamp>.json`) under `<out_root>/_batch_logs/`.
- **Secret redaction:** `core/commands.py` (`redact_command()`) masks sensitive CLI flags (`--gemini-api-key`, `--openrouter-api-key`, `--openai-api-key`, `--api-key`, `--token`) before logging commands or raising errors.

### Running Checks & Tests

```bash
# Syntax check
.venv/bin/python -m py_compile main.py batch_reels.py video_highlight_pipeline_smart.py build_highlight_spans.py srt_summarizer_local.py

# Linting (rules configured in pyproject.toml)
ruff check .

# Full test suite (no real API calls required)
OPENAI_API_KEY=testenv .venv/bin/python -m pytest -q
```

---

## License

BSD-2-Clause — see [LICENSE](LICENSE).
