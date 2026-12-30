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


def test_load_yaml_defaults_raises_on_invalid_yaml(tmp_path):
    """Kaputte config.yaml darf nicht stillschweigend zu {} führen."""
    import yaml
    from core.config import load_yaml_defaults

    bad_yaml = tmp_path / "config.yaml"
    bad_yaml.write_text("crf: [unclosed\n", encoding="utf-8")

    with pytest.raises(yaml.YAMLError):
        load_yaml_defaults(bad_yaml)


def test_explicit_cli_args_ignores_defaults_and_captures_flags():
    """Nur explizit übergebene CLI-Flags dürfen im Ergebnis auftauchen."""
    import batch_reels

    parsed = batch_reels.explicit_cli_args(["--input_dir", "input"])
    assert parsed == {"input_dir": "input"}
    assert "crf" not in parsed
    assert "whisper_compute_type" not in parsed
    assert "face_track" not in parsed

    with_flag = batch_reels.explicit_cli_args(
        ["--input_dir", "input", "--crf", "18", "--no-face-track"]
    )
    assert with_flag == {
        "input_dir": "input",
        "crf": 18,
        "face_track": False,
    }


def test_env_beats_yaml_in_batch_cli(tmp_path, monkeypatch):
    """In batch_reels.main() muss Env vor config.yaml und vor Argparse-Defaults gewinnen."""
    import sys
    import batch_reels

    input_dir = tmp_path / "input"
    out_root = tmp_path / "output"
    input_dir.mkdir()
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "crf: 17\n"
        "face_track: false\n"
        "whisper_compute_type: float16\n"
        "preset: slow\n"
        "manifest: ''\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FFMPEG_CRF", "30")
    monkeypatch.setenv("FACE_TRACK", "true")
    monkeypatch.setenv("WHISPER_COMPUTE_TYPE", "int8")
    monkeypatch.delenv("FFMPEG_PRESET", raising=False)

    monkeypatch.setattr(batch_reels, "register_signal_handlers", lambda: None)
    monkeypatch.setattr(batch_reels, "configure_logging", lambda *a, **kw: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "batch_reels.py",
            "--config",
            str(cfg),
            "--input_dir",
            str(input_dir),
            "--out_root",
            str(out_root),
            "--dry-run",
        ],
    )

    # Restore global settings afterwards so other tests are unaffected
    orig_snapshot = batch_reels.settings.model_dump()
    try:
        batch_reels.main()
        assert batch_reels.settings.ffmpeg_crf == 30
        assert batch_reels.settings.face_track is True
        assert batch_reels.settings.whisper_compute_type == "int8"
        assert batch_reels.settings.ffmpeg_preset == "slow"
    finally:
        for k, v in orig_snapshot.items():
            setattr(batch_reels.settings, k, v)


def test_sync_render_settings_from_args_respects_explicit_keys():
    """_sync_render_settings_from_args darf nicht-explizite Defaults nicht über Env schreiben."""
    from types import SimpleNamespace
    import batch_reels

    orig_crf = batch_reels.settings.ffmpeg_crf
    orig_preset = batch_reels.settings.ffmpeg_preset
    try:
        batch_reels.settings.ffmpeg_crf = 30
        batch_reels.settings.ffmpeg_preset = "slow"
        args = SimpleNamespace(
            crf=17,
            preset="fast",
            _explicit_keys={"preset"},
        )
        batch_reels._sync_render_settings_from_args(args)
        assert batch_reels.settings.ffmpeg_crf == 30
        assert batch_reels.settings.ffmpeg_preset == "fast"
    finally:
        batch_reels.settings.ffmpeg_crf = orig_crf
        batch_reels.settings.ffmpeg_preset = orig_preset


def test_env_beats_yaml_for_batch_orchestration_and_subprocess_flags(tmp_path, monkeypatch):
    """Env-Variablen müssen auch bei Orchestrierungs-Flags und Subprozess-Übergabe über YAML gewinnen."""
    import sys
    import batch_reels

    input_dir = tmp_path / "input"
    out_root = tmp_path / "output"
    input_dir.mkdir()
    video = input_dir / "predigt.mp4"
    video.write_bytes(b"fake")
    ws_trans = out_root / "predigt" / "work" / "01_transcription"
    ws_trans.mkdir(parents=True)
    (ws_trans / "predigt.srt").write_text("1\n00:00:00,000 --> 00:00:05,000\nHallo.\n", encoding="utf-8")
    (ws_trans / "predigt.json").write_text("{}", encoding="utf-8")

    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "whisper: true\n"
        "build_spans: true\n"
        "render: true\n"
        "max_highlights: 10\n"
        "summarizer_preset: reel\n"
        "target_count: 6\n"
        "manifest: ''\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WHISPER", "false")
    monkeypatch.setenv("RENDER", "false")
    monkeypatch.setenv("MAX_HIGHLIGHTS", "3")
    monkeypatch.setenv("SUMMARIZER_PRESET", "sermon")
    monkeypatch.setenv("TARGET_COUNT", "2")

    captured_cmds = []

    def fake_run(cmd, **_kwargs):
        captured_cmds.append([str(part) for part in cmd])
        return 0

    monkeypatch.setattr(batch_reels, "register_signal_handlers", lambda: None)
    monkeypatch.setattr(batch_reels, "configure_logging", lambda *a, **kw: None)
    monkeypatch.setattr(batch_reels, "run", fake_run)
    monkeypatch.setattr(batch_reels, "execute_transcription", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("whisper must not run")))
    monkeypatch.setattr(batch_reels, "execute_render_orchestration", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("render must not run")))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "batch_reels.py",
            "--config",
            str(cfg),
            "--input_dir",
            str(input_dir),
            "--out_root",
            str(out_root),
            "--dry-run",
        ],
    )

    orig_snapshot = batch_reels.settings.model_dump()
    try:
        batch_reels.main()
        assert len(captured_cmds) == 2
        summ_cmd, span_cmd = captured_cmds
        assert summ_cmd[summ_cmd.index("--max-highlights") + 1] == "3"
        assert summ_cmd[summ_cmd.index("--preset") + 1] == "sermon"
        assert span_cmd[span_cmd.index("--target-count") + 1] == "2"
    finally:
        for k, v in orig_snapshot.items():
            setattr(batch_reels.settings, k, v)


def test_invalid_llm_provider_rejected():
    with pytest.raises(ValidationError):
        Settings(llm_provider="unknown-provider")


def test_llm_provider_case_insensitive_and_alias():
    assert Settings(llm_provider="  Gemini  ").llm_provider == "gemini"
    assert Settings(llm_provider="gemini-api").llm_provider == "gemini-api"
    assert Settings(llm_provider="LLAMA-SERVER").llm_provider == "llama-server"


@pytest.mark.parametrize("bad_count", [0, -1, 21])
def test_invalid_target_count_rejected(bad_count):
    with pytest.raises(ValidationError):
        Settings(target_count=bad_count)


def test_openai_api_key_is_secret_str():
    s = Settings(openai_api_key="sk-secret-openai-999")
    assert "sk-secret-openai-999" not in repr(s)
    assert s.openai_api_key is not None
    assert s.openai_api_key.get_secret_value() == "sk-secret-openai-999"
