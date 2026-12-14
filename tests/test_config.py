import pytest
from pydantic import ValidationError
from core.config import Settings

def test_default_settings():
    """Prüft, ob die Default-Settings gültig sind."""
    s = Settings()
    assert s.ffmpeg_crf == 20
    assert s.music_volume == 0.15

def test_invalid_crf():
    """Prüft, ob ungültige CRF-Werte abgelehnt werden."""
    with pytest.raises(ValidationError):
        Settings(ffmpeg_crf=-1)
    with pytest.raises(ValidationError):
        Settings(ffmpeg_crf=52)

def test_invalid_music_volume():
    """Prüft, ob ungültige Lautstärken abgelehnt werden."""
    with pytest.raises(ValidationError):
        Settings(music_volume=-0.1)
    with pytest.raises(ValidationError):
        Settings(music_volume=1.1)

def test_invalid_face_sample_rate():
    """Prüft, ob face_sample_rate > 0 sein muss."""
    with pytest.raises(ValidationError):
        Settings(face_sample_rate=0)
    with pytest.raises(ValidationError):
        Settings(face_sample_rate=-1.0)

def test_invalid_max_window():
    """Prüft, ob max_window > 0 sein muss."""
    with pytest.raises(ValidationError):
        Settings(max_window=0)
    with pytest.raises(ValidationError):
        Settings(max_window=-10.0)

def test_invalid_face_keys():
    """Prüft, ob face_keys >= 1 sein muss."""
    with pytest.raises(ValidationError):
        Settings(face_keys=0)


def test_settings_from_yaml_precedence_env_and_dotenv_win_over_yaml(tmp_path, monkeypatch):
    """Prüft echte Priorität: Overrides > Env > .env > YAML > Defaults."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text(
        "crf: 17\n"
        "llm_provider: ollama\n"
        "face_track: false\n"
        "preset: slow\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text(
        "FFMPEG_CRF=22\n"
        "FFMPEG_PRESET=medium\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("FFMPEG_CRF", "19")
    monkeypatch.delenv("FACE_TRACK", raising=False)
    monkeypatch.delenv("FFMPEG_PRESET", raising=False)

    s = Settings.from_yaml(tmp_path / "config.yaml", face_track=True)
    assert s.face_track is True          # explizites Override schlägt YAML
    assert s.llm_provider == "openrouter"  # Env schlägt YAML
    assert s.ffmpeg_crf == 19            # Env schlägt .env und YAML
    assert s.ffmpeg_preset == "medium"   # .env schlägt YAML


def test_openai_base_url_defaults_to_openai_api(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    s = Settings()
    assert s.openai_base_url == "https://api.openai.com/v1"


def test_import_batch_reels_has_no_logging_side_effect(tmp_path):
    """Import von batch_reels darf weder logs/ noch Logdateien anlegen."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    res = subprocess.run(
        [sys.executable, "-c", "import batch_reels"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
    assert not (tmp_path / "logs").exists()
