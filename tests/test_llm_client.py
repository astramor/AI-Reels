from types import SimpleNamespace

import pytest

import core.llm_client as llm_client
from core.llm_client import UnifiedLLM


@pytest.mark.parametrize(
    "provider,expected",
    [
        ("openai", True),
        ("openrouter", True),
        ("gemini", True),
        ("gemini-api", True),
        ("ollama", False),
        ("llama-server", False),
    ],
)
def test_is_cloud_llm(provider, expected):
    llm = UnifiedLLM({"llm_provider": provider})
    assert llm.is_cloud_llm is expected


class FailingPrimaryLLM(UnifiedLLM):
    def _chat_with_provider(
        self,
        provider,
        sys_p,
        user_p,
        temp=0.1,
        json_mode=False,
        max_tokens=None,
    ):
        if provider == self.provider:
            raise RuntimeError("primary provider failed")
        return "fallback response"


def test_chat_uses_fallback_provider_on_error():
    llm = FailingPrimaryLLM(
        {
            "llm_provider": "openai",
            "llm_fallback_provider": "ollama",
            "openai_api_key": "testenv",
            "ollama_model": "test-model",
        }
    )
    assert llm.chat("system", "user") == "fallback response"


def test_empty_yaml_openai_key_uses_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "testenv")
    llm = UnifiedLLM(
        {
            "llm_provider": "openai",
            "openai_api_key": "",
            "openai_base_url": "http://127.0.0.1:18080/v1",
        }
    )
    assert llm.openai_key == "testenv"


def test_empty_yaml_openrouter_key_uses_env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "testenv")
    llm = UnifiedLLM(
        {
            "llm_provider": "openrouter",
            "openrouter_api_key": "",
            "openai_api_key": "",
        }
    )
    assert llm.openrouter_key == "testenv"


def test_empty_yaml_gemini_key_uses_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "testenv")
    llm = UnifiedLLM(
        {
            "llm_provider": "gemini",
            "gemini_api_key": "",
        }
    )
    assert llm.gemini_key == "testenv"


def test_env_key_wins_over_non_empty_yaml(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    llm = UnifiedLLM(
        {
            "llm_provider": "openai",
            "openai_api_key": "yaml-key",
        }
    )
    assert llm.openai_key == "env-key"


def test_non_empty_yaml_key_is_used_when_env_absent(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm = UnifiedLLM(
        {
            "llm_provider": "openai",
            "openai_api_key": "yaml-key",
        }
    )
    assert llm.openai_key == "yaml-key"


def test_explicit_config_key_wins_over_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    llm = UnifiedLLM(
        {
            "llm_provider": "openai",
            "openai_api_key": "cli-key",
            "openai_api_key_explicit": True,
        }
    )
    assert llm.openai_key == "cli-key"


class FakeOpenAIClient:
    def __init__(self, base_url, api_key):
        self.base_url = base_url
        self.api_key = api_key
        self.calls = []
        self.response = '{"ok": true}'
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create)
        )

    def create(self, **kwargs):
        self.calls.append(dict(kwargs))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.response))]
        )


class RetryOpenAIClient(FakeOpenAIClient):
    def create(self, **kwargs):
        self.calls.append(dict(kwargs))
        if len(self.calls) == 1:
            raise RuntimeError("Unsupported parameter: response_format")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))]
        )


class InvalidJSONOpenAIClient(FakeOpenAIClient):
    def __init__(self, base_url, api_key):
        super().__init__(base_url, api_key)
        self.response = "not json"


def make_error_client(error):
    class ErrorOpenAIClient(FakeOpenAIClient):
        def create(self, **kwargs):
            self.calls.append(dict(kwargs))
            raise error

    return ErrorOpenAIClient


def test_openai_key_alone_does_not_authenticate_openrouter(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    constructed = []

    class IsolationClient:
        def __init__(self, base_url, api_key):
            constructed.append((base_url, api_key))
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: None)
            )

    monkeypatch.setattr(llm_client, "OpenAI", IsolationClient)
    llm = UnifiedLLM(
        {
            "llm_provider": "openrouter",
            "openrouter_api_key": "",
            "openrouter_model": "deepseek/deepseek-v4.1-flash",
        }
    )
    assert llm.openrouter_key == ""
    assert llm.openai_key == "fake-openai-key"

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        llm._init_provider("openrouter")

    assert constructed == []


def test_openai_provider_still_uses_openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    constructed = []

    class OpenAIClient:
        def __init__(self, base_url, api_key):
            constructed.append((base_url, api_key))
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: None)
            )

    monkeypatch.setattr(llm_client, "OpenAI", OpenAIClient)
    llm = UnifiedLLM(
        {
            "llm_provider": "openai",
            "openai_api_key": "",
            "openai_base_url": "https://api.openai.com/v1",
        }
    )
    llm._init_provider("openai")

    assert constructed == [("https://api.openai.com/v1", "fake-openai-key")]


def test_openrouter_supported_json_mode_sends_response_format(monkeypatch):
    monkeypatch.setattr(llm_client, "OpenAI", FakeOpenAIClient)
    llm = UnifiedLLM(
        {
            "llm_provider": "openrouter",
            "openrouter_api_key": "fake-key",
            "openrouter_json_mode": "supported",
        }
    )

    raw = llm.chat_json("system", "user")
    assert raw == '{"ok": true}'
    client = llm._clients["openrouter"]
    assert client.calls[0]["response_format"] == {"type": "json_object"}


def test_openrouter_chat_json_explicit_selection_uses_selected_model(monkeypatch):
    monkeypatch.setattr(llm_client, "OpenAI", FakeOpenAIClient)
    llm = UnifiedLLM(
        {
            "llm_provider": "openrouter",
            "openrouter_model": "deepseek/deepseek-v4.1-flash-1017",
            "openrouter_api_key": "fake-key",
            "openrouter_json_mode": "supported",
            "llm_fallback_provider": "ollama",
            "llm_provider_explicit": True,
            "model_explicit": True,
        }
    )

    raw = llm.chat_json("system", "user")
    assert raw == '{"ok": true}'
    client = llm._clients["openrouter"]
    assert client.calls[0]["model"] == "deepseek/deepseek-v4.1-flash-1017"
    assert client.calls[0]["response_format"] == {"type": "json_object"}


def test_openrouter_unsupported_json_mode_omits_response_format(monkeypatch):
    monkeypatch.setattr(llm_client, "OpenAI", FakeOpenAIClient)
    llm = UnifiedLLM(
        {
            "llm_provider": "openrouter",
            "openrouter_api_key": "fake-key",
            "openrouter_json_mode": "unsupported",
        }
    )

    raw = llm.chat_json("system", "user")
    assert raw == '{"ok": true}'
    client = llm._clients["openrouter"]
    assert "response_format" not in client.calls[0]


def test_openrouter_unknown_json_mode_omits_response_format(monkeypatch):
    monkeypatch.setattr(llm_client, "OpenAI", FakeOpenAIClient)
    llm = UnifiedLLM(
        {
            "llm_provider": "openrouter",
            "openrouter_api_key": "fake-key",
        }
    )

    raw = llm.chat_json("system", "user")
    assert raw == '{"ok": true}'
    client = llm._clients["openrouter"]
    assert "response_format" not in client.calls[0]


def test_openrouter_supported_parameters_metadata_enables_json_mode(monkeypatch):
    monkeypatch.setattr(llm_client, "OpenAI", FakeOpenAIClient)
    llm = UnifiedLLM(
        {
            "llm_provider": "openrouter",
            "openrouter_api_key": "fake-key",
            "openrouter_supported_parameters": ["response_format", "temperature"],
        }
    )

    raw = llm.chat_json("system", "user")
    assert raw == '{"ok": true}'
    client = llm._clients["openrouter"]
    assert client.calls[0]["response_format"] == {"type": "json_object"}


def test_openrouter_unsupported_parameters_metadata_omits_json_mode(monkeypatch):
    monkeypatch.setattr(llm_client, "OpenAI", FakeOpenAIClient)
    llm = UnifiedLLM(
        {
            "llm_provider": "openrouter",
            "openrouter_api_key": "fake-key",
            "openrouter_supported_parameters": ["temperature"],
        }
    )

    raw = llm.chat_json("system", "user")
    assert raw == '{"ok": true}'
    client = llm._clients["openrouter"]
    assert "response_format" not in client.calls[0]


def test_openrouter_retries_once_without_response_format(monkeypatch):
    monkeypatch.setattr(llm_client, "OpenAI", RetryOpenAIClient)
    llm = UnifiedLLM(
        {
            "llm_provider": "openrouter",
            "openrouter_api_key": "fake-key",
            "openrouter_json_mode": "supported",
        }
    )

    raw = llm.chat_json("system", "user")
    assert raw == '{"ok": true}'
    client = llm._clients["openrouter"]
    assert len(client.calls) == 2
    assert client.calls[0]["response_format"] == {"type": "json_object"}
    assert "response_format" not in client.calls[1]
    assert client.calls[0]["model"] == client.calls[1]["model"]


@pytest.mark.parametrize(
    "error,expected_kind",
    [
        ("401 authentication failed", "auth"),
        ("402 billing error", "billing"),
        ("unrelated provider error", "error"),
    ],
)
def test_openrouter_non_unsupported_errors_do_not_retry(monkeypatch, error, expected_kind):
    from domains.llm.errors import LLMProviderError

    monkeypatch.setattr(llm_client, "OpenAI", make_error_client(RuntimeError(error)))
    llm = UnifiedLLM(
        {
            "llm_provider": "openrouter",
            "openrouter_api_key": "fake-key",
            "openrouter_json_mode": "supported",
            "llm_fallback_provider": "openrouter",
        }
    )

    with pytest.raises(LLMProviderError) as exc_info:
        llm.chat_json("system", "user")
    assert exc_info.value.kind == expected_kind
    assert exc_info.value.provider == "openrouter"
    client = llm._clients["openrouter"]
    assert len(client.calls) == 1


def test_openrouter_invalid_json_output_raises_clear_error(monkeypatch):
    monkeypatch.setattr(llm_client, "OpenAI", InvalidJSONOpenAIClient)
    llm = UnifiedLLM(
        {
            "llm_provider": "openrouter",
            "openrouter_api_key": "fake-key",
        }
    )

    with pytest.raises(ValueError, match="Invalid JSON output"):
        llm.chat_json("system", "user")


def test_gemini_passes_max_output_tokens_thinking_config_and_no_default_sleep(monkeypatch):
    from pydantic import BaseModel

    class SampleSchema(BaseModel):
        answer: str

    calls = []
    sleep_calls = []

    class FakeGeminiModels:
        def generate_content(self, model, contents, config):
            calls.append({"model": model, "contents": contents, "config": config})
            return SimpleNamespace(text='{"answer": "ok"}')

    class FakeGeminiClient:
        def __init__(self, api_key, http_options=None):
            self.models = FakeGeminiModels()

    monkeypatch.setattr(llm_client.genai, "Client", FakeGeminiClient)
    monkeypatch.setattr(llm_client.time, "sleep", lambda sec: sleep_calls.append(sec))

    llm = UnifiedLLM(
        {
            "llm_provider": "gemini",
            "gemini_api_key": "fake-gem-key",
            "gemini_model": "gemini-3.6-flash",
        }
    )
    raw = llm.chat_json(
        "sys",
        "usr",
        json_schema=SampleSchema,
        max_tokens=512,
        thinking_budget=1024,
    )
    assert raw == '{"answer": "ok"}'
    assert sleep_calls == []
    assert len(calls) == 1
    cfg = calls[0]["config"]
    assert cfg.max_output_tokens == 512
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_schema is SampleSchema
    assert cfg.thinking_config is not None
    assert cfg.thinking_config.thinking_budget == 1024


def test_gemini_retries_without_thinking_config_when_unsupported(monkeypatch):
    calls = []

    class RejectThinkingModels:
        def generate_content(self, model, contents, config):
            calls.append(config)
            if getattr(config, "thinking_config", None) is not None:
                raise RuntimeError("400 INVALID_ARGUMENT: thinking_config is not supported for this model")
            return SimpleNamespace(text="plain ok")

    class FakeGeminiClient:
        def __init__(self, api_key, http_options=None):
            self.models = RejectThinkingModels()

    monkeypatch.setattr(llm_client.genai, "Client", FakeGeminiClient)
    llm = UnifiedLLM(
        {
            "llm_provider": "gemini",
            "gemini_api_key": "fake-gem-key",
            "gemini_model": "gemini-legacy",
        }
    )
    assert llm.chat("sys", "usr", thinking_budget=512) == "plain ok"
    assert len(calls) == 2
    assert calls[0].thinking_config is not None
    assert calls[1].thinking_config is None


def test_openrouter_auto_json_schema_and_three_step_fallback(monkeypatch):
    from pydantic import BaseModel

    class ClipOut(BaseModel):
        start: str
        end: str

    class CascadeClient:
        def __init__(self, base_url, api_key, timeout=None):
            self.calls = []
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            self.calls.append(dict(kwargs))
            rf = kwargs.get("response_format")
            if isinstance(rf, dict) and rf.get("type") == "json_schema":
                raise RuntimeError("Unsupported parameter: json_schema not supported")
            if rf == {"type": "json_object"}:
                raise RuntimeError("Unsupported parameter: response_format invalid")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"start": "00:00:01", "end": "00:00:25"}'))]
            )

    monkeypatch.setattr(llm_client, "OpenAI", CascadeClient)
    llm = UnifiedLLM(
        {
            "llm_provider": "openrouter",
            "openrouter_api_key": "fake-or-key",
            "openrouter_model": "deepseek/deepseek-v4.1-flash",
            "openrouter_json_mode": "auto",
        }
    )
    raw = llm.chat_json("sys", "usr", json_schema=ClipOut, max_tokens=512)
    assert raw == '{"start": "00:00:01", "end": "00:00:25"}'
    client = llm._clients["openrouter"]
    assert len(client.calls) == 3
    assert client.calls[0]["response_format"]["type"] == "json_schema"
    assert client.calls[0]["response_format"]["json_schema"]["strict"] is True
    assert client.calls[0]["response_format"]["json_schema"]["schema"]["additionalProperties"] is False
    assert client.calls[1]["response_format"] == {"type": "json_object"}
    assert "response_format" not in client.calls[2]


def test_openai_provider_defaults_to_openai_api_not_openrouter(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
    constructed = []

    class CaptureOpenAI:
        def __init__(self, base_url, api_key, timeout=None):
            constructed.append((base_url, api_key))
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: None)
            )

    monkeypatch.setattr(llm_client, "OpenAI", CaptureOpenAI)
    llm = UnifiedLLM({"llm_provider": "openai"})
    llm._init_provider("openai")
    assert llm.openai_base_url == "https://api.openai.com/v1"
    assert constructed == [("https://api.openai.com/v1", "fake-openai-key")]


def test_unified_llm_records_and_aggregates_token_and_latency_telemetry(monkeypatch):
    class UsageOpenAIClient:
        def __init__(self, base_url, api_key, timeout=None):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
                usage=SimpleNamespace(prompt_tokens=120, completion_tokens=45, total_tokens=165),
            )

    monkeypatch.setattr(llm_client, "OpenAI", UsageOpenAIClient)
    llm = UnifiedLLM(
        {
            "llm_provider": "openrouter",
            "openrouter_api_key": "fake-key",
            "openrouter_model": "deepseek/deepseek-v4.1-flash-1017",
            "llm_steps": {
                "titles": {
                    "provider": "openrouter",
                    "model": "deepseek/deepseek-v4.1-flash-1017",
                }
            },
        }
    )
    assert llm.chat("sys", "user") == '{"ok": true}'
    assert llm.for_step("titles").chat("sys", "title") == '{"ok": true}'

    summary = llm.get_usage_summary()
    assert summary["calls"] == 2
    assert summary["prompt_tokens"] == 240
    assert summary["completion_tokens"] == 90
    assert summary["total_tokens"] == 330
    assert summary["total_latency_sec"] >= 0.0
    assert "openrouter/deepseek/deepseek-v4.1-flash-1017" in summary["by_provider"]


def test_local_to_cloud_fallback_blocked_by_default():
    llm = FailingPrimaryLLM(
        {
            "llm_provider": "ollama",
            "llm_fallback_provider": "gemini",
            "gemini_api_key": "fake-key",
        }
    )
    with pytest.raises(RuntimeError, match="primary provider failed"):
        llm.chat("system", "user")


def test_local_to_cloud_fallback_allowed_with_opt_in():
    llm = FailingPrimaryLLM(
        {
            "llm_provider": "ollama",
            "llm_fallback_provider": "gemini",
            "gemini_api_key": "fake-key",
            "allow_cloud_fallback": True,
        }
    )
    assert llm.chat("system", "user") == "fallback response"


def test_openai_client_disables_sdk_retries(monkeypatch):
    captured = {}

    class RecordingOpenAI:
        def __init__(self, base_url, api_key, timeout=None, max_retries=None):
            captured["base_url"] = base_url
            captured["api_key"] = api_key
            captured["timeout"] = timeout
            captured["max_retries"] = max_retries

    monkeypatch.setattr(llm_client, "OpenAI", RecordingOpenAI)
    llm = UnifiedLLM({"llm_provider": "openai", "openai_api_key": "fake-key", "llm_timeout": 45.0})
    llm._create_openai_client("https://api.openai.com/v1", "fake-key")
    assert captured["timeout"] == 45.0
    assert captured["max_retries"] == 0


def test_openai_loopback_to_cloud_fallback_blocked_by_default():
    llm = FailingPrimaryLLM(
        {
            "llm_provider": "openai",
            "openai_base_url": "http://127.0.0.1:18080/v1",
            "openai_api_key": "local",
            "llm_fallback_provider": "gemini",
            "gemini_api_key": "fake-key",
        }
    )
    with pytest.raises(RuntimeError, match="primary provider failed"):
        llm.chat("system", "user")


def test_chat_raises_llm_provider_error_with_metadata(monkeypatch):
    from domains.llm.errors import LLMApiError, LLMProviderError

    monkeypatch.setattr(llm_client, "OpenAI", make_error_client(RuntimeError("401 unauthorized")))
    llm = UnifiedLLM(
        {
            "llm_provider": "openai",
            "openai_api_key": "bad-key",
            "openai_model": "gpt-4o-mini",
            "llm_fallback_provider": "openai",
        }
    )
    with pytest.raises(LLMProviderError) as exc_info:
        llm.chat("sys", "user")
    err = exc_info.value
    assert isinstance(err, LLMApiError)
    assert isinstance(err, RuntimeError)
    assert err.kind == "auth"
    assert err.provider == "openai"
    assert err.model == "gpt-4o-mini"
    assert "openai/gpt-4o-mini (auth)" in str(err)
