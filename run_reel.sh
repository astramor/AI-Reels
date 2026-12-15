#!/usr/bin/env bash
set -euo pipefail

if [ "${1:-}" = "" ]; then
    echo "❌ Fehler: Bitte ein Video angeben."
    echo "👉 Nutzung: ./run_reel.sh input/mein_video.mp4 [--llm-provider openrouter --nvenc ...]"
    exit 1
fi

FILE="$1"
shift

VIDEO_DIR=$(dirname "$FILE")
VIDEO_NAME=$(basename "$FILE")
BASENAME="${VIDEO_NAME%.*}"
SRT_PATH="${VIDEO_DIR}/${BASENAME}.srt"
JSON_PATH="${VIDEO_DIR}/${BASENAME}.json"
OUT_DIR="output"

if [ -f ".venv/bin/python" ]; then
    PYTHON_CMD=".venv/bin/python"
else
    PYTHON_CMD="python3"
fi

EXTRA_ARGS=()
if [ -f "$SRT_PATH" ]; then
    EXTRA_ARGS+=(--srt_input "$SRT_PATH")
fi
if [ -f "$JSON_PATH" ]; then
    EXTRA_ARGS+=(--transcription_json "$JSON_PATH")
fi

echo "========================================"
echo "🚀 Verarbeite: $VIDEO_NAME"
echo "========================================"

"$PYTHON_CMD" main.py \
    --video "$FILE" \
    --out_dir "$OUT_DIR" \
    "${EXTRA_ARGS[@]}" \
    "$@"

echo "========================================"
echo "🏁 Fertig! Deliverables & Work liegen in: $OUT_DIR"
echo "========================================"
