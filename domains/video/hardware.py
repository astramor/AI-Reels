#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import logging
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional
from core.commands import resolve_venv_binary, run_command

# Standard Logger
logger = logging.getLogger(__name__)

def detect_available_nvenc_codecs() -> List[str]:
    """
    Scans FFmpeg for available NVIDIA NVENC encoders.
    Returns a list of found encoders (e.g. ['h264_nvenc', 'hevc_nvenc']).
    
    Raises:
        RuntimeError: If FFmpeg is not installed or the command fails critically.
    """
    try:
        # We use -hide_banner to reduce noise
        result = run_command(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True)
        
        # Log complete output only on DEBUG level
        logger.debug(f"FFmpeg encoders output:\n{result.stdout}")
        
        # Regex to find video encoders (starting with V) that contain 'nvenc'.
        # Modern FFmpeg capability flags can contain letters such as D:
        # Format: V....D h264_nvenc           NVIDIA NVENC H.264 encoder (codec h264)
        nvenc_pattern = re.compile(r"^\s*V\S*\s+(\S*nvenc\S*)", re.MULTILINE)
        codecs = nvenc_pattern.findall(result.stdout)
        
        logger.info(f"Detected NVENC codecs: {', '.join(codecs) if codecs else 'None'}")
        return codecs

    except FileNotFoundError:
        logger.error("FFmpeg not found in PATH. Please install FFmpeg.")
        raise RuntimeError("FFmpeg is not installed or not in PATH.")
    except Exception as e:
        logger.error(f"Failed to detect FFmpeg encoders: {e}")
        raise RuntimeError(f"FFmpeg encoder detection failed: {e}")

def assert_nvenc_available(codec: str) -> None:
    """
    Verifies that a specific NVENC codec is available.
    
    Args:
        codec: The name of the encoder (e.g. 'h264_nvenc')
        
    Raises:
        RuntimeError: If the codec is missing or FFmpeg fails.
    """
    available = detect_available_nvenc_codecs()
    if codec not in available:
        error_msg = (
            f"Requested NVENC encoder '{codec}' is not available in your FFmpeg installation. "
            "Ensure NVIDIA drivers and the correct FFmpeg build are installed."
        )
        logger.error(error_msg)
        raise RuntimeError(error_msg)
    
    logger.info(f"Verified NVENC encoder '{codec}' is available.")

def get_best_video_codec(prefer_nvenc: bool = True) -> str:
    """
    Helper to choose the best available video codec.
    Prefers h264_nvenc if available and requested, otherwise falls back to libx264.
    
    Args:
        prefer_nvenc: Whether to attempt using NVENC.
        
    Returns:
        The name of the best available codec.
    """
    if prefer_nvenc:
        try:
            available = detect_available_nvenc_codecs()
            if "h264_nvenc" in available:
                logger.info("Using 'h264_nvenc' for hardware acceleration.")
                return "h264_nvenc"
            logger.warning("NVENC requested but 'h264_nvenc' not found. Falling back to 'libx264'.")
        except Exception as e:
            logger.warning(f"Error checking NVENC, falling back to CPU: {e}")
            
    return "libx264"


def _probe_nvidia_gpu() -> Optional[Dict[str, Any]]:
    """Query the first NVIDIA GPU name and VRAM stats via nvidia-smi (best-effort)."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        res = run_command(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            timeout=5.0,
        )
        if not res.success or not res.stdout.strip():
            return None
        first_line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 3:
            return {"name": parts[0], "vram_free_mb": None, "vram_total_mb": None}
        return {
            "name": parts[0],
            "vram_free_mb": int(float(parts[1])),
            "vram_total_mb": int(float(parts[2])),
        }
    except Exception as exc:
        logger.debug(f"nvidia-smi probe failed: {exc}")
        return None


def probe_hardware_preflight(
    *,
    require_cuda: bool = False,
    require_nvenc: bool = False,
) -> Dict[str, Any]:
    """Check FFmpeg, WhisperX binary, NVIDIA GPU/VRAM, and NVENC without raising."""
    warnings: List[str] = []
    errors: List[str] = []

    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        errors.append("FFmpeg nicht im PATH gefunden.")

    whisperx_candidate = resolve_venv_binary("whisperx")
    whisperx_path: Optional[str] = None
    if whisperx_candidate and (
        Path(whisperx_candidate).is_file() or shutil.which(whisperx_candidate)
    ):
        whisperx_path = whisperx_candidate
    else:
        errors.append("WhisperX-Binary nicht gefunden (venv/PATH).")

    gpu = _probe_nvidia_gpu()
    if require_cuda and gpu is None:
        warnings.append(
            "CUDA angefordert, aber keine NVIDIA-GPU über nvidia-smi gefunden."
        )

    nvenc_codecs: List[str] = []
    if ffmpeg_path:
        try:
            nvenc_codecs = detect_available_nvenc_codecs()
        except Exception as exc:
            warnings.append(f"NVENC-Prüfung fehlgeschlagen: {exc}")
    if require_nvenc and "h264_nvenc" not in nvenc_codecs:
        warnings.append(
            "NVENC angefordert, aber 'h264_nvenc' ist nicht verfügbar (Fallback auf libx264)."
        )

    return {
        "ok": len(errors) == 0,
        "ffmpeg": ffmpeg_path,
        "whisperx": whisperx_path,
        "gpu": gpu,
        "nvenc_codecs": nvenc_codecs,
        "warnings": warnings,
        "errors": errors,
    }
