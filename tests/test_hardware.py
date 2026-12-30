import pytest
from unittest.mock import patch
from domains.video.hardware import detect_available_nvenc_codecs, assert_nvenc_available, get_best_video_codec
from core.commands import CommandResult

# Mock output for ffmpeg -encoders
MOCK_ENCODERS_NVENC = """
Encoders:
 V..... = Video
 ------
 V....D h264_nvenc           NVIDIA NVENC H.264 encoder (codec h264)
 V....D hevc_nvenc           NVIDIA NVENC hevc encoder (codec hevc)
 A..... aac                  AAC (Advanced Audio Coding)
"""

MOCK_ENCODERS_NO_NVENC = """
Encoders:
 V..... = Video
 ------
 V..... libx265              libx265 H.265 / HEVC / MPEG-H Part 2 / ICTCP
 A..... aac                  AAC (Advanced Audio Coding)
"""

@patch("domains.video.hardware.run_command")
def test_detect_available_nvenc_codecs_success(mock_run):
    mock_run.return_value = CommandResult(
        command=["ffmpeg", "-encoders"],
        returncode=0,
        stdout=MOCK_ENCODERS_NVENC,
        stderr=""
    )
    
    codecs = detect_available_nvenc_codecs()
    assert "h264_nvenc" in codecs
    assert "hevc_nvenc" in codecs
    assert len(codecs) == 2

@patch("domains.video.hardware.run_command")
def test_detect_available_nvenc_codecs_none(mock_run):
    mock_run.return_value = CommandResult(
        command=["ffmpeg", "-encoders"],
        returncode=0,
        stdout=MOCK_ENCODERS_NO_NVENC,
        stderr=""
    )
    
    codecs = detect_available_nvenc_codecs()
    assert len(codecs) == 0

@patch("domains.video.hardware.run_command")
def test_detect_available_nvenc_codecs_ffmpeg_missing(mock_run):
    mock_run.side_effect = FileNotFoundError()
    
    with pytest.raises(RuntimeError, match="FFmpeg is not installed"):
        detect_available_nvenc_codecs()

@patch("domains.video.hardware.detect_available_nvenc_codecs")
def test_assert_nvenc_available_ok(mock_detect):
    mock_detect.return_value = ["h264_nvenc"]
    # Should not raise
    assert_nvenc_available("h264_nvenc")

@patch("domains.video.hardware.detect_available_nvenc_codecs")
def test_assert_nvenc_available_fail(mock_detect):
    mock_detect.return_value = []
    with pytest.raises(RuntimeError, match="h264_nvenc' is not available"):
        assert_nvenc_available("h264_nvenc")

@patch("domains.video.hardware.detect_available_nvenc_codecs")
def test_get_best_video_codec_nvenc(mock_detect):
    mock_detect.return_value = ["h264_nvenc"]
    assert get_best_video_codec(prefer_nvenc=True) == "h264_nvenc"

@patch("domains.video.hardware.detect_available_nvenc_codecs")
def test_get_best_video_codec_fallback(mock_detect):
    mock_detect.return_value = []
    assert get_best_video_codec(prefer_nvenc=True) == "libx264"

def test_get_best_video_codec_no_prefer():
    assert get_best_video_codec(prefer_nvenc=False) == "libx264"


def test_probe_hardware_preflight_all_available(monkeypatch):
    from domains.video import hardware

    monkeypatch.setattr(
        hardware.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in ("ffmpeg", "nvidia-smi") else None,
    )
    monkeypatch.setattr(
        hardware,
        "resolve_venv_binary",
        lambda name: "/venv/bin/whisperx" if name == "whisperx" else name,
    )
    monkeypatch.setattr(hardware.Path, "is_file", lambda _self: True)

    def fake_run(cmd, **_kwargs):
        if cmd[0] == "nvidia-smi":
            return CommandResult(cmd, 0, "NVIDIA RTX 4090, 20000, 24564\n", "")
        return CommandResult(cmd, 0, MOCK_ENCODERS_NVENC, "")

    monkeypatch.setattr(hardware, "run_command", fake_run)

    report = hardware.probe_hardware_preflight(require_cuda=True, require_nvenc=True)
    assert report["ok"] is True
    assert report["ffmpeg"] == "/usr/bin/ffmpeg"
    assert report["whisperx"] == "/venv/bin/whisperx"
    assert report["gpu"]["name"] == "NVIDIA RTX 4090"
    assert report["gpu"]["vram_free_mb"] == 20000
    assert report["gpu"]["vram_total_mb"] == 24564
    assert "h264_nvenc" in report["nvenc_codecs"]
    assert report["errors"] == []


def test_probe_hardware_preflight_reports_missing_tools_and_gpu(monkeypatch):
    from domains.video import hardware

    monkeypatch.setattr(hardware.shutil, "which", lambda _name: None)
    monkeypatch.setattr(hardware, "resolve_venv_binary", lambda name: name)

    report = hardware.probe_hardware_preflight(require_cuda=True, require_nvenc=True)
    assert report["ok"] is False
    assert report["ffmpeg"] is None
    assert report["whisperx"] is None
    assert report["gpu"] is None
    assert any("ffmpeg" in e.lower() for e in report["errors"])
    assert any("whisperx" in e.lower() for e in report["errors"])
    assert any("cuda" in w.lower() or "gpu" in w.lower() for w in report["warnings"])
    assert any("nvenc" in w.lower() for w in report["warnings"])


def test_pipeline_service_preflight_includes_hardware(monkeypatch):
    from core.config import Settings
    from core.service import PipelineService

    fake_hw = {
        "ok": True,
        "ffmpeg": "/usr/bin/ffmpeg",
        "whisperx": "/venv/bin/whisperx",
        "gpu": None,
        "nvenc_codecs": [],
        "warnings": [],
        "errors": [],
    }
    monkeypatch.setattr("core.service.probe_hardware_preflight", lambda **_kw: fake_hw)
    svc = PipelineService(settings_obj=Settings(llm_provider="ollama"))
    pf = svc.preflight()
    assert pf["hardware"] == fake_hw
