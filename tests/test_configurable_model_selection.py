import json
from types import SimpleNamespace

import pytest

import batch_reels
import check_models
import core.llm_client as llm_client
import main as cli_main
from build_highlight_spans import apply_cli_model_overrides
from core.config import Settings, load_dotenv_into_environ
from core.llm_client import UnifiedLLM, set_step_llm_override


def test_load_dotenv_into_environ_populates_missing_only(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "OPENROUTER_API_KEY='dotenv-or-key'\n"
        'GEMINI_API_KEY="dotenv-gem-key"\n'
        "export LLM_PROVIDER=openrouter\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "shell-wins")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    load_dotenv_into_environ(env_file)

    assert os_getenv("OPENROUTER_API_KEY") == "shell-wins"
    assert os_getenv("GEMINI_API_KEY") == "dotenv-gem-key"
    assert os_getenv("LLM_PROVIDER") == "openrouter"


def os_getenv(name: str) -> str:
    import os

    return os.getenv(name, "")


def test_unified_llm_for_step_and_explicit_cli_precedence():
    base_cfg = {
        "llm_provider": "ollama",
        "ollama_model": "qwen2.5:14b-instruct-q6_K",
        "openrouter_api_key": "fake-or",
        "gemini_api_key": "fake-gem",
        "llm_steps": {
            "titles": {
                "provider": "openrouter",
                "model": "deepseek/deepseek-v4.1-flash",
            },
            "captions": {
                "provider": "gemini",
                "model": "gemini-2.5-flash",
            },
        },
    }
    llm = UnifiedLLM(base_cfg)
    assert llm.provider == "ollama"
    assert llm.for_step("summarizer") is llm
    titles_llm = llm.for_step("titles")
    assert titles_llm.provider == "openrouter"
    assert titles_llm.model == "deepseek/deepseek-v4.1-flash"
    captions_llm = llm.for_step("captions")
    assert captions_llm.provider == "gemini"
    assert captions_llm.model == "gemini-2.5-flash"

    # Global explicit CLI override overrides non-explicit YAML step entries
    cli_cfg = dict(base_cfg)
    cli_cfg["llm_provider"] = "openrouter"
    cli_cfg["llm_provider_explicit"] = True
    cli_cfg["openrouter_model"] = "anthropic/claude-sonnet-4"
    cli_cfg["model_explicit"] = True
    set_step_llm_override(cli_cfg, "titles", model="deepseek/deepseek-v4.1-flash", explicit=True)

    explicit_llm = UnifiedLLM(cli_cfg)
    assert explicit_llm.for_step("captions") is explicit_llm
    assert explicit_llm.for_step("titles").model == "deepseek/deepseek-v4.1-flash"


def test_local_openai_base_url_allows_no_key_while_remote_requires_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    constructed = []

    class DummyOpenAI:
        def __init__(self, base_url, api_key, timeout=None):
            constructed.append((base_url, api_key))
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: None)
            )

    monkeypatch.setattr(llm_client, "OpenAI", DummyOpenAI)

    local_llm = UnifiedLLM(
        {
            "llm_provider": "openai",
            "openai_base_url": "http://127.0.0.1:18080/v1",
            "openai_api_key": "",
        }
    )
    local_llm._init_provider("openai")
    assert constructed == [("http://127.0.0.1:18080/v1", "not-needed")]

    remote_llm = UnifiedLLM(
        {
            "llm_provider": "openai",
            "openai_base_url": "https://api.openai.com/v1",
            "openai_api_key": "",
        }
    )
    with pytest.raises(ValueError, match="OPENAI_API_KEY fehlt"):
        remote_llm._init_provider("openai")


def test_openai_retries_without_unsupported_temperature(monkeypatch):
    calls = []

    class TempRejectingClient:
        def __init__(self, base_url, api_key, timeout=None):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self.create)
            )

        def create(self, **kwargs):
            calls.append(dict(kwargs))
            if "temperature" in kwargs:
                raise RuntimeError("Unsupported value: temperature is not supported")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
            )

    monkeypatch.setattr(llm_client, "OpenAI", TempRejectingClient)
    llm = UnifiedLLM(
        {
            "llm_provider": "openai",
            "openai_api_key": "fake-key",
            "openai_base_url": "https://api.openai.com/v1",
            "openai_model": "o3-mini",
        }
    )
    assert llm.chat("sys", "usr", temp=0.3) == "ok"
    assert len(calls) == 2
    assert "temperature" in calls[0]
    assert "temperature" not in calls[1]


def test_preflight_check_reports_missing_key_and_step_overrides(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm = UnifiedLLM(
        {
            "llm_provider": "openrouter",
            "openrouter_api_key": "",
            "llm_steps": {
                "titles": {"provider": "ollama", "model": "qwen2.5:14b-instruct-q6_K"}
            },
        }
    )
    report = llm.preflight_check()
    assert report["ready"] is False
    assert report["api_key_source"] == "missing"
    assert any("OPENROUTER_API_KEY" in err for err in report["errors"])
    assert report["steps"]["titles"]["provider"] == "ollama"
    assert report["steps"]["titles"]["api_key_configured"] is True


def test_apply_cli_model_overrides_wires_step_models():
    args = SimpleNamespace(
        llm_provider="ollama",
        llm_model=None,
        gemini_model=None,
        gemini_api_key=None,
        openrouter_api_key=None,
        openai_api_key=None,
        title_model="qwen2.5:32b",
        scoring_model="deepseek/deepseek-v4.1-flash",
        cutting_model=None,
        caption_model=None,
    )
    cfg = apply_cli_model_overrides({}, args)
    assert cfg["llm_steps"]["titles"]["model"] == "qwen2.5:32b"
    assert cfg["llm_steps"]["scoring"]["model"] == "deepseek/deepseek-v4.1-flash"


def test_main_dry_run_supports_llm_provider_and_model_flags(monkeypatch, tmp_path):
    video = tmp_path / "sermon.mp4"
    video.write_bytes(b"fake")
    cfg = tmp_path / "custom.yaml"
    cfg.write_text('llm_provider: "ollama"\n', encoding="utf-8")

    exit_code = cli_main.main(
        [
            "--video",
            str(video),
            "--out_dir",
            str(tmp_path),
            "--config",
            str(cfg),
            "--llm-provider",
            "openrouter",
            "--llm-model",
            "deepseek/deepseek-v4.1-flash",
            "--dry-run",
        ]
    )
    assert exit_code == 0


def test_check_models_offline_check_command(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        'llm_provider: "openrouter"\nopenrouter_model: "deepseek/deepseek-v4.1-flash"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
    rc = check_models.main(["--check", "--config", str(cfg), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["provider"] == "openrouter"
    assert payload["model"] == "deepseek/deepseek-v4.1-flash"
    assert payload["api_key_source"] == "env"
    assert "test-or-key" not in json.dumps(payload)


def test_unified_llm_from_settings_preserves_step_config():
    s = Settings(
        llm_provider="ollama",
        ollama_model="qwen2.5:14b-instruct-q6_K",
        llm_steps={"titles": {"provider": "openrouter", "model": "deepseek/deepseek-v4.1-flash"}},
    )
    llm = UnifiedLLM.from_settings(s, step="titles")
    assert llm.provider == "openrouter"
    assert llm.model == "deepseek/deepseek-v4.1-flash"


def test_batch_reels_forwards_step_models_and_endpoints(monkeypatch, tmp_path):
    captured = []

    def fake_run(cmd, **kwargs):
        captured.append(([str(p) for p in cmd], kwargs.get("env") or {}))
        return 0

    monkeypatch.setattr(batch_reels, "run", fake_run)
    args = SimpleNamespace(
        config="config.yaml",
        spans_script="build_highlight_spans.py",
        target_count=6,
        span_min=15,
        span_max=30,
        title_min=3,
        title_max=10,
        min_gap_sec=12,
        llm_provider="openrouter",
        llm_model="deepseek/deepseek-v4.1-flash",
        gemini_model=None,
        gemini_api_key=None,
        openrouter_api_key="or-secret",
        openai_api_key=None,
        openai_base_url=None,
        openrouter_base_url="https://openrouter.ai/api/v1",
        ollama_host=None,
        llm_fallback_provider="ollama",
        title_model="anthropic/claude-sonnet-4",
        scoring_model=None,
        cutting_model=None,
        caption_model=None,
        llm_titles=True,
        church_yaml=None,
        dry_run=True,
    )
    batch_reels.execute_span_builder(
        tmp_path / "highlights.json",
        tmp_path / "predigt.srt",
        tmp_path / "spans.md",
        tmp_path / "spans.json",
        args,
    )
    cmd, env = captured[0]
    assert "--title-model" in cmd
    assert cmd[cmd.index("--title-model") + 1] == "anthropic/claude-sonnet-4"
    assert env["OPENROUTER_API_KEY"] == "or-secret"
    assert env["OPENROUTER_BASE_URL"] == "https://openrouter.ai/api/v1"
    assert env["LLM_FALLBACK_PROVIDER"] == "ollama"
