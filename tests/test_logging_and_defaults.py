import logging
from pathlib import Path

from loguru import logger

import batch_reels
from core.config import Settings
from core.logging_setup import attach_file_log_sink, setup_logging


def test_stdlib_logging_is_intercepted_by_loguru(tmp_path):
    log_file = tmp_path / "work" / "logs" / "pipeline.log"
    setup_logging(verbose=True, log_file=log_file)

    std_logger = logging.getLogger("core.commands")
    std_logger.warning("bridged stdlib warning message")

    text = log_file.read_text(encoding="utf-8")
    assert "bridged stdlib warning message" in text


def test_attach_and_detach_per_video_log_sink(tmp_path):
    log_file = tmp_path / "video_a.log"
    sink_id = attach_file_log_sink(log_file, level="INFO")
    try:
        logger.info("inside video A")
    finally:
        logger.remove(sink_id)

    logger.info("after video A")
    content = log_file.read_text(encoding="utf-8")
    assert "inside video A" in content
    assert "after video A" not in content


def test_settings_and_batch_argparse_defaults_are_aligned(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for env_key in ("WHISPER_MODEL", "OUT_ROOT", "FFMPEG_CRF", "FFMPEG_PRESET", "FACE_KEYS"):
        monkeypatch.delenv(env_key, raising=False)

    defaults = Settings()
    parsed = batch_reels.setup_argparse({}).parse_args([])

    assert defaults.whisper_model == "large-v3"
    assert parsed.whisper_model == defaults.whisper_model
    assert defaults.out_root == Path("output")
    assert Path(parsed.out_root) == defaults.out_root
    assert parsed.crf == defaults.ffmpeg_crf
    assert parsed.preset == defaults.ffmpeg_preset
    assert parsed.audio_bitrate == defaults.ffmpeg_audio_bitrate
    assert parsed.face_keys == defaults.face_keys
    assert parsed.face_sample_rate == defaults.face_sample_rate
    assert parsed.face_smooth_sec == defaults.face_smooth_sec


def test_example_env_does_not_uncomment_tuning_overrides():
    from core.config import load_dotenv_into_environ

    parsed = load_dotenv_into_environ(Path("example.env"))
    assert parsed == {}


def test_main_cli_supports_negatable_blur_and_nvenc_and_out_root_alias(tmp_path, monkeypatch):
    import main as main_cli
    from core.config import settings

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    out_root = tmp_path / "custom_out"

    monkeypatch.setattr(settings, "blur_bg", True)
    monkeypatch.setattr(settings, "nvenc", True)

    rc = main_cli.main(
        [
            "--video",
            str(video),
            "--out-root",
            str(out_root),
            "--no-blur-bg",
            "--no-nvenc",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert settings.blur_bg is False
    assert settings.nvenc is False


def test_batch_configure_logging_writes_batch_log_in_target_dir(tmp_path):
    batch_log_dir = tmp_path / "_batch_logs"
    batch_reels.configure_logging(log_dir=batch_log_dir, verbose=False)
    logger.info("batch log target test")
    files = list(batch_log_dir.glob("batch_*.log"))
    assert len(files) == 1
    assert "batch log target test" in files[0].read_text(encoding="utf-8")
