#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import re
import time
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from loguru import logger

from domains.llm.errors import LLMProviderError

try:
    from ollama import Client as OllamaClient
except ImportError:
    OllamaClient = None

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


DEFAULT_MODEL = "qwen2.5:14b-instruct-q6_K"
DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"
DEFAULT_OPENROUTER_MODEL = "deepseek/deepseek-v4.1-flash"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_LLAMA_SERVER_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"

WORKFLOW_STEPS = (
    "bounds",
    "summarizer",
    "scout",
    "reduce",
    "scoring",
    "cutting",
    "titles",
    "captions",
    "spelling",
)

STEP_FALLBACK_PARENT = {
    "bounds": "summarizer",
    "scout": "summarizer",
    "reduce": "summarizer",
}

DEFAULT_GEMINI_THINKING_BUDGETS = {
    "bounds": 1024,
    "summarizer": 1024,
    "scout": 1024,
    "reduce": 1024,
    "scoring": 1024,
    "cutting": 1024,
    "titles": 0,
    "captions": 0,
    "spelling": 0,
}


def clean_thinking(text: str) -> str:
    if not text:
        return ""
    text = re.sub(
        r"<think\b[^>]*>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE
    )
    text = re.sub(r"<think\b[^>]*>.*", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip()


def clean_json_text(text: str) -> str:
    if not text:
        return ""
    stripped = text.strip()
    try:
        json.loads(stripped)
        return stripped
    except json.JSONDecodeError:
        pass

    fence_match = re.search(
        r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL | re.IGNORECASE
    )
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start_idx = stripped.find(open_ch)
        end_idx = stripped.rfind(close_ch)
        if start_idx != -1 and end_idx > start_idx:
            candidate = stripped[start_idx : end_idx + 1].strip()
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                pass

    stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def _is_unsupported_response_format_error(exc: Exception) -> bool:
    """Detect a narrow, explicit unsupported-response_format/json_schema error."""
    message = str(exc).lower()
    return ("response_format" in message or "json_schema" in message or "structured_outputs" in message) and any(
        token in message
        for token in ("unsupported", "not supported", "invalid parameter", "unknown parameter", "not allowed", "invalid")
    )


def _is_unsupported_temperature_error(exc: Exception) -> bool:
    """Detect models (e.g. reasoning models) that reject the temperature parameter."""
    message = str(exc).lower()
    return "temperature" in message and any(
        token in message
        for token in ("unsupported", "not supported", "invalid parameter", "does not support")
    )


def _is_unsupported_thinking_error(exc: Exception) -> bool:
    """Detect Gemini models that reject thinking_config / thinking_budget / thinking_level."""
    message = str(exc).lower()
    return any(
        token in message
        for token in ("thinking_config", "thinking_budget", "thinking_level", "thinking")
    ) and any(
        token in message
        for token in (
            "unsupported",
            "not supported",
            "invalid",
            "unknown",
            "does not support",
            "cannot be",
            "400",
        )
    )


def _is_pydantic_model_class(obj: Any) -> bool:
    return isinstance(obj, type) and hasattr(obj, "model_json_schema") and hasattr(obj, "model_validate")


def _normalize_strict_schema_node(node: Any) -> Any:
    """Recursively enforce OpenAI/OpenRouter strict JSON-schema rules on object nodes."""
    if isinstance(node, list):
        return [_normalize_strict_schema_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    out = {k: _normalize_strict_schema_node(v) for k, v in node.items()}
    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties")
        if isinstance(props, dict):
            out["required"] = list(props.keys())
        out["additionalProperties"] = False
    return out


def to_strict_json_schema(schema_or_model: Any) -> Dict[str, Any]:
    """Convert a Pydantic v2 BaseModel subclass or schema dict into a strict JSON schema dict."""
    if _is_pydantic_model_class(schema_or_model):
        raw = schema_or_model.model_json_schema()
    elif isinstance(schema_or_model, dict):
        raw = json.loads(json.dumps(schema_or_model))
    else:
        raise TypeError(f"Unsupported json_schema type: {type(schema_or_model)!r}")
    return _normalize_strict_schema_node(raw)


def _schema_name(schema_or_model: Any) -> str:
    if _is_pydantic_model_class(schema_or_model):
        return schema_or_model.__name__
    if isinstance(schema_or_model, dict) and schema_or_model.get("title"):
        return str(schema_or_model["title"])
    return "structured_output"


def _is_local_base_url(url: str) -> bool:
    """Return True if an OpenAI-compatible base URL points to loopback/localhost."""
    if not url:
        return False
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "0.0.0.0", "::1")


def _normalize_provider(raw: Any) -> str:
    value = str(raw or "ollama").strip().lower()
    if value == "gemini-api":
        return "gemini"
    return value


def _classify_provider_error(exc: Exception) -> str:
    status_code = getattr(exc, "status_code", None)
    msg = str(exc).lower()
    if status_code in (401, 403) or any(
        t in msg for t in ("401", "403", "unauthorized", "invalid api key", "invalid_api_key", "authentication")
    ):
        return "auth"
    if status_code == 402 or any(
        t in msg for t in ("402", "insufficient", "quota", "billing", "credits", "resource_exhausted")
    ):
        return "billing"
    if status_code == 404 or "model" in msg and "not found" in msg:
        return "model_not_found"
    if _is_transient_error(exc):
        return "transient"
    return "error"


def _is_transient_error(exc: Exception) -> bool:
    """Detect transient network, timeout, or rate-limit errors safe to retry."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code in (429, 500, 502, 503, 504):
        return True
    message = str(exc).lower()
    return any(
        token in message
        for token in (
            "429",
            "rate limit",
            "too many requests",
            "timeout",
            "timed out",
            "502",
            "503",
            "504",
            "bad gateway",
            "service unavailable",
            "temporarily unavailable",
            "connection reset",
            "connection error",
            "overloaded",
        )
    )


def _get_config_value(config: Dict[str, Any], key: str, env_name: str) -> str:
    # Explicit CLI overrides are marked in the config and take precedence.
    if config.get(f"{key}_explicit"):
        value = config.get(key)
        if value:
            return value

    env_value = os.getenv(env_name, "").strip()
    if env_value:
        return env_value

    value = config.get(key)
    if not value and key == "openrouter_api_key":
        nested = config.get("openrouter")
        if isinstance(nested, dict):
            value = nested.get("api_key")
    return value or ""


def _get_model_for_provider(config: Dict[str, Any], provider: str) -> str:
    """Resolve the model name for the active provider.

    Provider-specific fields win. ``llm_model`` remains a legacy fallback only
    for OpenAI/llama-server, so switching to OpenRouter, Gemini, or Ollama does
    not silently reuse a model configured for another provider.
    """
    provider = _normalize_provider(provider)

    if provider == "gemini":
        return (
            config.get("gemini_model")
            or os.getenv("GEMINI_MODEL", "").strip()
            or DEFAULT_GEMINI_MODEL
        )

    if provider == "openrouter":
        nested = config.get("openrouter")
        if isinstance(nested, dict) and nested.get("model"):
            return nested["model"]
        return (
            config.get("openrouter_model")
            or os.getenv("OPENROUTER_MODEL", "").strip()
            or DEFAULT_OPENROUTER_MODEL
        )

    if provider == "openai":
        return (
            config.get("openai_model")
            or config.get("llm_model")
            or os.getenv("OPENAI_MODEL", "").strip()
            or DEFAULT_MODEL
        )

    if provider == "ollama":
        return (
            config.get("ollama_model")
            or os.getenv("OLLAMA_MODEL", "").strip()
            or DEFAULT_MODEL
        )

    if provider == "llama-server":
        return (
            config.get("llama_server_model")
            or config.get("llm_model")
            or os.getenv("LLAMA_SERVER_MODEL", "").strip()
            or DEFAULT_MODEL
        )

    return config.get("llm_model") or DEFAULT_MODEL


def set_step_llm_override(
    config: Dict[str, Any],
    step_name: str,
    *,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    explicit: bool = True,
) -> Dict[str, Any]:
    """Attach a per-workflow-step provider/model override to a config dict."""
    if not provider and not model:
        return config
    steps = config.setdefault("llm_steps", {})
    if not isinstance(steps, dict):
        steps = {}
        config["llm_steps"] = steps
    entry = dict(steps.get(step_name) or {})
    if provider:
        entry["provider"] = provider
    if model:
        entry["model"] = model
    if explicit:
        entry["explicit"] = True
    steps[step_name] = entry
    return config


def resolve_step_llm_config(
    config: Dict[str, Any], step_name: str
) -> Optional[Dict[str, Any]]:
    """Build an effective config dict for a specific workflow step, or None if unconfigured."""
    step_key = str(step_name or "").strip().lower()
    if not step_key:
        return None

    steps = config.get("llm_steps")
    raw_entry = steps.get(step_key) if isinstance(steps, dict) else None
    if raw_entry is None and step_key in STEP_FALLBACK_PARENT and isinstance(steps, dict):
        raw_entry = steps.get(STEP_FALLBACK_PARENT[step_key])
    entry = dict(raw_entry) if isinstance(raw_entry, dict) else {}

    env_prefix = step_key.upper()
    env_provider = os.getenv(f"{env_prefix}_LLM_PROVIDER", "").strip()
    env_model = os.getenv(f"{env_prefix}_LLM_MODEL", "").strip()
    if not env_provider and not env_model and step_key in STEP_FALLBACK_PARENT:
        parent_prefix = STEP_FALLBACK_PARENT[step_key].upper()
        env_provider = os.getenv(f"{parent_prefix}_LLM_PROVIDER", "").strip()
        env_model = os.getenv(f"{parent_prefix}_LLM_MODEL", "").strip()

    step_explicit = bool(entry.get("explicit"))
    global_explicit = bool(
        config.get("llm_provider_explicit") or config.get("model_explicit")
    )
    if global_explicit and not step_explicit:
        return None

    step_provider = entry.get("provider") or env_provider
    step_model = entry.get("model") or env_model
    step_thinking_budget = entry.get("thinking_budget")
    step_thinking_level = entry.get("thinking_level")
    if (
        not step_provider
        and not step_model
        and step_thinking_budget is None
        and step_thinking_level is None
    ):
        return None

    merged = dict(config)
    effective_provider = _normalize_provider(
        step_provider or merged.get("llm_provider", "ollama")
    )
    merged["llm_provider"] = effective_provider
    if step_provider:
        merged["llm_provider_explicit"] = bool(step_explicit)
    if step_thinking_budget is not None:
        merged["gemini_thinking_budget"] = step_thinking_budget
    if step_thinking_level is not None:
        merged["gemini_thinking_level"] = step_thinking_level

    if step_model:
        provider_field = {
            "gemini": "gemini_model",
            "openrouter": "openrouter_model",
            "openai": "openai_model",
            "ollama": "ollama_model",
            "llama-server": "llama_server_model",
        }.get(effective_provider, "llm_model")
        merged[provider_field] = step_model
        if effective_provider == "openrouter" and isinstance(merged.get("openrouter"), dict):
            nested = dict(merged["openrouter"])
            nested["model"] = step_model
            merged["openrouter"] = nested
        merged["llm_model"] = step_model
        merged["model_explicit"] = bool(step_explicit)
    return merged


class UnifiedLLM:
    def __init__(self, config: Dict[str, Any]):
        self.config = config or {}
        self.provider_explicit = bool(self.config.get("llm_provider_explicit"))
        self.model_explicit = bool(self.config.get("model_explicit"))
        raw_provider = str(self.config.get("llm_provider", "ollama")).lower()
        if raw_provider == "gemini-api":
            self.provider = "gemini"
        elif raw_provider == "openai":
            self.provider = "openai"
        elif raw_provider == "openrouter":
            self.provider = "openrouter"
        elif raw_provider == "llama-server":
            self.provider = "llama-server"
        elif raw_provider == "ollama":
            self.provider = "ollama"
        else:
            self.provider = raw_provider

        fallback = str(self.config.get("llm_fallback_provider", "ollama")).lower()
        self.fallback_provider = "gemini" if fallback == "gemini-api" else fallback
        self.allow_cloud_fallback = bool(self.config.get("allow_cloud_fallback", False))

        self.is_gemini = self.provider == "gemini"
        self.is_openai = self.provider in ("openai", "openrouter", "llama-server")
        self.is_openrouter = self.provider == "openrouter"

        self.gemini_key = _get_config_value(
            self.config, "gemini_api_key", "GEMINI_API_KEY"
        )
        self.openai_key = _get_config_value(
            self.config, "openai_api_key", "OPENAI_API_KEY"
        )
        self.openrouter_key = _get_config_value(
            self.config, "openrouter_api_key", "OPENROUTER_API_KEY"
        )

        self.gemini_model = _get_model_for_provider(self.config, "gemini")
        self.model = _get_model_for_provider(self.config, self.provider)
        self.openrouter_base_url = (
            self.config.get("openrouter_base_url")
            or os.getenv("OPENROUTER_BASE_URL", DEFAULT_OPENROUTER_BASE_URL)
        )
        self.openai_base_url = (
            self.config.get("openai_base_url")
            or os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)
        )
        self.llama_server_base_url = (
            self.config.get("llama_server_base_url")
            or os.getenv("LLAMA_SERVER_BASE_URL", DEFAULT_LLAMA_SERVER_BASE_URL)
        )
        self.ollama_host = (
            self.config.get("ollama_host")
            or os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
        )
        self.timeout = float(self.config.get("llm_timeout", 120.0))
        self.max_retries = max(0, int(self.config.get("llm_max_retries", 2)))
        self.retry_base_delay = max(
            0.0, float(self.config.get("llm_retry_base_delay", 1.0))
        )
        raw_delay = self.config.get("gemini_request_delay")
        if raw_delay is None:
            raw_delay = os.getenv("GEMINI_REQUEST_DELAY", "0.0")
        try:
            self.gemini_request_delay = max(0.0, float(raw_delay))
        except (TypeError, ValueError):
            self.gemini_request_delay = 0.0
        self.gemini_thinking_budget = self.config.get("gemini_thinking_budget")
        self.gemini_thinking_level = self.config.get("gemini_thinking_level")
        self.gemini_thinking_steps = (
            dict(self.config.get("gemini_thinking"))
            if isinstance(self.config.get("gemini_thinking"), dict)
            else {}
        )

        self._clients: Dict[str, Any] = {}
        self._models: Dict[str, str] = {}
        self._step_clients: Dict[str, "UnifiedLLM"] = {}
        self.last_error: Optional[str] = None
        self.usage_stats: Dict[str, Any] = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "total_latency_sec": 0.0,
            "by_provider": {},
        }

    def _record_usage(
        self, provider: str, model: str, latency_sec: float, response_obj: Any
    ) -> None:
        """Record actually measured latency and token usage from provider responses."""
        prompt_tok = 0
        comp_tok = 0
        total_tok = 0

        if response_obj is not None:
            # OpenAI / OpenRouter / llama-server
            usage = getattr(response_obj, "usage", None)
            if usage is not None:
                prompt_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                comp_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                total_tok = int(getattr(usage, "total_tokens", 0) or (prompt_tok + comp_tok))
            # Google Gemini (google-genai)
            elif getattr(response_obj, "usage_metadata", None) is not None:
                um = response_obj.usage_metadata
                prompt_tok = int(getattr(um, "prompt_token_count", 0) or 0)
                comp_tok = int(getattr(um, "candidates_token_count", 0) or 0)
                total_tok = int(getattr(um, "total_token_count", 0) or (prompt_tok + comp_tok))
            # Ollama dict response
            elif isinstance(response_obj, dict):
                prompt_tok = int(response_obj.get("prompt_eval_count") or 0)
                comp_tok = int(response_obj.get("eval_count") or 0)
                total_tok = prompt_tok + comp_tok

        self.usage_stats["calls"] += 1
        self.usage_stats["prompt_tokens"] += prompt_tok
        self.usage_stats["completion_tokens"] += comp_tok
        self.usage_stats["total_tokens"] += total_tok
        self.usage_stats["total_latency_sec"] = round(
            self.usage_stats["total_latency_sec"] + max(0.0, float(latency_sec)), 4
        )
        key = f"{provider}/{model}"
        bucket = self.usage_stats["by_provider"].setdefault(
            key,
            {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "total_latency_sec": 0.0,
            },
        )
        bucket["calls"] += 1
        bucket["prompt_tokens"] += prompt_tok
        bucket["completion_tokens"] += comp_tok
        bucket["total_tokens"] += total_tok
        bucket["total_latency_sec"] = round(
            bucket["total_latency_sec"] + max(0.0, float(latency_sec)), 4
        )

    def get_usage_summary(self) -> Dict[str, Any]:
        """Aggregate measured calls, tokens, and latency across self and all step clients."""
        agg: Dict[str, Any] = {
            "calls": self.usage_stats["calls"],
            "prompt_tokens": self.usage_stats["prompt_tokens"],
            "completion_tokens": self.usage_stats["completion_tokens"],
            "total_tokens": self.usage_stats["total_tokens"],
            "total_latency_sec": self.usage_stats["total_latency_sec"],
            "by_provider": {k: dict(v) for k, v in self.usage_stats["by_provider"].items()},
        }
        seen = {id(self)}
        for child in self._step_clients.values():
            if id(child) in seen:
                continue
            seen.add(id(child))
            cs = child.usage_stats
            agg["calls"] += cs["calls"]
            agg["prompt_tokens"] += cs["prompt_tokens"]
            agg["completion_tokens"] += cs["completion_tokens"]
            agg["total_tokens"] += cs["total_tokens"]
            agg["total_latency_sec"] = round(
                agg["total_latency_sec"] + cs["total_latency_sec"], 4
            )
            for k, v in cs["by_provider"].items():
                b = agg["by_provider"].setdefault(
                    k,
                    {
                        "calls": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "total_latency_sec": 0.0,
                    },
                )
                b["calls"] += v["calls"]
                b["prompt_tokens"] += v["prompt_tokens"]
                b["completion_tokens"] += v["completion_tokens"]
                b["total_tokens"] += v["total_tokens"]
                b["total_latency_sec"] = round(
                    b["total_latency_sec"] + v["total_latency_sec"], 4
                )
        return agg

    @classmethod
    def from_settings(cls, settings_obj: Any, step: Optional[str] = None) -> "UnifiedLLM":
        """Build a UnifiedLLM instance directly from core.config.Settings."""
        gemini_key = getattr(settings_obj, "gemini_api_key", None)
        openai_key = getattr(settings_obj, "openai_api_key", None)
        openrouter_key = getattr(settings_obj, "openrouter_api_key", None)
        openai_key_val = (
            openai_key.get_secret_value()
            if hasattr(openai_key, "get_secret_value")
            else (openai_key or "")
        )
        config: Dict[str, Any] = {
            "llm_provider": getattr(settings_obj, "llm_provider", "ollama"),
            "llm_model": getattr(settings_obj, "llm_model", DEFAULT_MODEL),
            "gemini_model": getattr(settings_obj, "gemini_model", DEFAULT_GEMINI_MODEL),
            "openrouter_model": getattr(settings_obj, "openrouter_model", None),
            "openai_model": getattr(settings_obj, "openai_model", None),
            "ollama_model": getattr(settings_obj, "ollama_model", None),
            "llama_server_model": getattr(settings_obj, "llama_server_model", None),
            "gemini_api_key": gemini_key.get_secret_value() if gemini_key else "",
            "openai_api_key": openai_key_val,
            "openai_base_url": getattr(settings_obj, "openai_base_url", DEFAULT_OPENAI_BASE_URL),
            "openrouter_api_key": openrouter_key.get_secret_value() if openrouter_key else "",
            "openrouter_base_url": getattr(settings_obj, "openrouter_base_url", DEFAULT_OPENROUTER_BASE_URL),
            "openrouter_json_mode": getattr(settings_obj, "openrouter_json_mode", "unknown"),
            "llama_server_base_url": getattr(settings_obj, "llama_server_base_url", DEFAULT_LLAMA_SERVER_BASE_URL),
            "ollama_host": getattr(settings_obj, "ollama_host", DEFAULT_OLLAMA_HOST),
            "llm_fallback_provider": getattr(settings_obj, "llm_fallback_provider", "ollama"),
            "allow_cloud_fallback": bool(getattr(settings_obj, "allow_cloud_fallback", False)),
            "llm_timeout": getattr(settings_obj, "llm_timeout", 120.0),
            "llm_max_retries": getattr(settings_obj, "llm_max_retries", 2),
            "gemini_request_delay": getattr(settings_obj, "gemini_request_delay", 0.0),
            "gemini_thinking": getattr(settings_obj, "gemini_thinking", {}) or {},
            "llm_steps": getattr(settings_obj, "llm_steps", {}) or {},
            "llm_provider_explicit": bool(getattr(settings_obj, "llm_provider_explicit", False)),
            "model_explicit": bool(getattr(settings_obj, "model_explicit", False)),
        }
        client = cls(config)
        return client.for_step(step) if step else client

    def for_step(self, step_name: Optional[str]) -> "UnifiedLLM":
        """Return a step-specific UnifiedLLM if configured, otherwise reuse self."""
        if not step_name:
            return self
        key = str(step_name).strip().lower()
        if key in self._step_clients:
            return self._step_clients[key]
        step_config = resolve_step_llm_config(self.config, key)
        if step_config is None:
            return self
        step_client = UnifiedLLM(step_config)
        self._step_clients[key] = step_client
        return step_client

    def _base_url_for_provider(self, provider: str) -> str:
        p = _normalize_provider(provider)
        if p == "openrouter":
            return self.openrouter_base_url
        if p == "openai":
            return self.openai_base_url
        if p == "llama-server":
            return self.llama_server_base_url
        if p == "ollama":
            return self.ollama_host
        if p == "gemini":
            return "https://generativelanguage.googleapis.com"
        return ""

    def _credential_status_for_provider(self, provider: str) -> tuple[bool, str]:
        p = _normalize_provider(provider)
        if p == "gemini":
            if self.gemini_key:
                src = "cli" if self.config.get("gemini_api_key_explicit") else (
                    "env" if os.getenv("GEMINI_API_KEY", "").strip() else "config"
                )
                return True, src
            return False, "missing"
        if p == "openrouter":
            if self.openrouter_key:
                src = "cli" if self.config.get("openrouter_api_key_explicit") else (
                    "env" if os.getenv("OPENROUTER_API_KEY", "").strip() else "config"
                )
                return True, src
            return False, "missing"
        if p == "openai":
            if self.openai_key:
                src = "cli" if self.config.get("openai_api_key_explicit") else (
                    "env" if os.getenv("OPENAI_API_KEY", "").strip() else "config"
                )
                return True, src
            if _is_local_base_url(self.openai_base_url):
                return True, "local-no-key"
            return False, "missing"
        if p in ("ollama", "llama-server"):
            return True, "local-no-key"
        return False, "unknown-provider"

    def preflight_check(self) -> Dict[str, Any]:
        """Validate provider/model/credential wiring without making network calls."""
        p = self.provider
        key_ok, key_source = self._credential_status_for_provider(p)
        sdk_ok = True
        errors = []
        if p == "gemini" and genai is None:
            sdk_ok = False
            errors.append("google-genai SDK nicht installiert")
        elif p in ("openrouter", "openai", "llama-server") and OpenAI is None:
            sdk_ok = False
            errors.append("openai SDK nicht installiert")
        elif p == "ollama" and OllamaClient is None:
            sdk_ok = False
            errors.append("ollama SDK nicht installiert")

        if not key_ok:
            env_hint = {
                "gemini": "GEMINI_API_KEY",
                "openrouter": "OPENROUTER_API_KEY",
                "openai": "OPENAI_API_KEY",
            }.get(p, "API_KEY")
            errors.append(f"{env_hint} fehlt für Provider '{p}'")

        step_summary: Dict[str, Dict[str, Any]] = {}
        for step in WORKFLOW_STEPS:
            step_client = self.for_step(step)
            if step_client is not self:
                s_ok, s_src = step_client._credential_status_for_provider(step_client.provider)
                step_summary[step] = {
                    "provider": step_client.provider,
                    "model": step_client.model,
                    "base_url": step_client._base_url_for_provider(step_client.provider),
                    "api_key_configured": s_ok,
                    "api_key_source": s_src,
                }

        return {
            "provider": p,
            "model": self.model,
            "base_url": self._base_url_for_provider(p),
            "is_cloud": self.is_cloud_llm,
            "api_key_configured": key_ok,
            "api_key_source": key_source,
            "sdk_installed": sdk_ok,
            "fallback_provider": self.fallback_provider,
            "steps": step_summary,
            "ready": key_ok and sdk_ok,
            "errors": errors,
        }

    def _call_with_retry(self, fn):
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except Exception as exc:
                if attempt >= self.max_retries or not _is_transient_error(exc):
                    raise
                delay = self.retry_base_delay * (2 ** attempt)
                if delay > 0:
                    time.sleep(delay)

    def _create_openai_client(self, base_url: str, api_key: str) -> Any:
        try:
            return OpenAI(
                base_url=base_url,
                api_key=api_key,
                timeout=self.timeout,
                max_retries=0,
            )
        except TypeError:
            try:
                return OpenAI(base_url=base_url, api_key=api_key, timeout=self.timeout)
            except TypeError:
                return OpenAI(base_url=base_url, api_key=api_key)

    def _can_use_fallback(self, primary: str) -> bool:
        if not self.fallback_provider or self.fallback_provider == primary:
            return False
        primary_is_local = primary in ("ollama", "llama-server") or (
            primary == "openai" and _is_local_base_url(self.openai_base_url)
        )
        fallback_is_cloud = self.fallback_provider in ("openrouter", "openai", "gemini")
        if primary_is_local and fallback_is_cloud and not self.allow_cloud_fallback:
            logger.warning(
                f"Cloud-Fallback von lokalem Provider '{primary}' auf "
                f"'{self.fallback_provider}' ist deaktiviert (allow_cloud_fallback=False)."
            )
            return False
        return True

    @property
    def is_cloud_llm(self) -> bool:
        return self.provider in ("openrouter", "openai", "gemini", "gemini-api")

    def _init_provider(self, provider: str) -> None:
        provider = provider.lower()
        if provider == "gemini-api":
            provider = "gemini"
        if provider in self._clients:
            return

        if provider == "gemini":
            if not genai:
                raise ImportError("Bitte `pip install google-genai` für Gemini-Support.")
            if not self.gemini_key:
                raise ValueError("GEMINI_API_KEY fehlt.")
            try:
                http_options = types.HttpOptions(timeout=int(self.timeout * 1000))
                self._clients[provider] = genai.Client(
                    api_key=self.gemini_key, http_options=http_options
                )
            except Exception:
                self._clients[provider] = genai.Client(api_key=self.gemini_key)
            self._models[provider] = _get_model_for_provider(self.config, provider)
        elif provider == "openrouter":
            if not OpenAI:
                raise ImportError("Bitte `pip install openai` für OpenRouter-Support.")
            key = self.openrouter_key
            if not key:
                raise ValueError(
                    "OPENROUTER_API_KEY fehlt (set --openrouter-api-key, "
                    "OPENROUTER_API_KEY, or openrouter_api_key/openrouter.api_key "
                    "in config.yaml)."
                )
            self._clients[provider] = self._create_openai_client(
                base_url=self.openrouter_base_url,
                api_key=key,
            )
            self._models[provider] = _get_model_for_provider(self.config, provider)
        elif provider == "openai":
            if not OpenAI:
                raise ImportError("Bitte `pip install openai` für OpenAI-Support.")
            key = self.openai_key
            if not key:
                if _is_local_base_url(self.openai_base_url):
                    key = "not-needed"
                else:
                    raise ValueError(
                        "OPENAI_API_KEY fehlt (set OPENAI_API_KEY or openai_api_key "
                        "in config.yaml)."
                    )
            self._clients[provider] = self._create_openai_client(
                base_url=self.openai_base_url,
                api_key=key,
            )
            self._models[provider] = _get_model_for_provider(self.config, provider)
        elif provider == "llama-server":
            if not OpenAI:
                raise ImportError("Bitte `pip install openai` für llama-server-Support.")
            key = self.openai_key or "not-needed"
            self._clients[provider] = self._create_openai_client(
                base_url=self.llama_server_base_url,
                api_key=key,
            )
            self._models[provider] = _get_model_for_provider(self.config, provider)
        elif provider == "ollama":
            if not OllamaClient:
                raise ImportError("Bitte `pip install ollama` für Ollama-Support.")
            try:
                self._clients[provider] = OllamaClient(
                    host=self.ollama_host, timeout=self.timeout
                )
            except TypeError:
                self._clients[provider] = OllamaClient(host=self.ollama_host)
            self._models[provider] = _get_model_for_provider(self.config, provider)
        else:
            raise ValueError(f"Unbekannter LLM-Provider: {provider}")

    def _openrouter_json_mode_supported(self) -> Optional[bool]:
        """Resolve OpenRouter response_format support without catalog access.

        ``openrouter_json_mode`` is an explicit capability override. If absent,
        ``openrouter_supported_parameters`` may be supplied from catalog metadata.
        Missing metadata means unknown, and unknown is treated as unsupported.
        """
        explicit = self.config.get("openrouter_json_mode")
        if explicit is not None:
            value = str(explicit).strip().lower()
            if value in ("supported", "auto", "schema", "true", "yes", "1"):
                return True
            if value in ("unsupported", "false", "no", "0"):
                return False
            return None

        params = self.config.get("openrouter_supported_parameters")
        if isinstance(params, (list, tuple, set)):
            return "response_format" in params or "structured_outputs" in params
        if isinstance(params, str):
            parsed = [p.strip() for p in params.split(",")]
            return "response_format" in parsed or "structured_outputs" in parsed
        return None

    def _openrouter_schema_mode_supported(self) -> bool:
        """Return True when OpenRouter should attempt strict json_schema mode."""
        explicit = self.config.get("openrouter_json_mode")
        if explicit is not None:
            value = str(explicit).strip().lower()
            if value in ("auto", "schema"):
                return True
            if value in ("unsupported", "false", "no", "0", "unknown", "supported"):
                return False

        params = self.config.get("openrouter_supported_parameters")
        if isinstance(params, (list, tuple, set)):
            return "structured_outputs" in params
        if isinstance(params, str):
            return "structured_outputs" in [p.strip() for p in params.split(",")]
        return False

    def thinking_budget_for_step(self, step_name: Optional[str]) -> Optional[int]:
        """Resolve the Gemini thinking budget for a given workflow step."""
        if self.gemini_thinking_budget is not None:
            return int(self.gemini_thinking_budget)
        if not step_name:
            return None
        key = str(step_name).strip().lower()
        if key in self.gemini_thinking_steps:
            val = self.gemini_thinking_steps[key]
            return None if val is None else int(val)
        return DEFAULT_GEMINI_THINKING_BUDGETS.get(key)

    def _build_gemini_thinking_config(
        self,
        thinking_budget: Optional[int] = None,
        thinking_level: Optional[str] = None,
    ) -> Any:
        if types is None or not hasattr(types, "ThinkingConfig"):
            return None
        eff_level = thinking_level if thinking_level is not None else self.gemini_thinking_level
        eff_budget = thinking_budget if thinking_budget is not None else self.gemini_thinking_budget
        if eff_level is not None:
            try:
                level_val = (
                    getattr(types.ThinkingLevel, str(eff_level).upper(), eff_level)
                    if hasattr(types, "ThinkingLevel")
                    else eff_level
                )
                return types.ThinkingConfig(thinking_level=level_val)
            except Exception:
                return None
        if eff_budget is not None:
            try:
                return types.ThinkingConfig(thinking_budget=int(eff_budget))
            except Exception:
                return None
        return None

    def _chat_with_provider(
        self,
        provider: str,
        sys_p: str,
        user_p: str,
        temp: float = 0.1,
        json_mode: bool = False,
        max_tokens: Optional[int] = None,
        json_schema: Optional[Any] = None,
        thinking_budget: Optional[int] = None,
        thinking_level: Optional[str] = None,
    ) -> str:
        provider = provider.lower()
        if provider == "gemini-api":
            provider = "gemini"
        self._init_provider(provider)
        client = self._clients[provider]
        model = self._models[provider]

        if provider == "gemini":
            try:
                if self.gemini_request_delay > 0:
                    time.sleep(self.gemini_request_delay)
                config_kwargs: Dict[str, Any] = {
                    "system_instruction": sys_p,
                    "temperature": temp,
                }
                if max_tokens:
                    config_kwargs["max_output_tokens"] = int(max_tokens)
                if json_mode:
                    config_kwargs["response_mime_type"] = "application/json"
                    if json_schema is not None:
                        config_kwargs["response_schema"] = json_schema
                thinking_cfg = self._build_gemini_thinking_config(
                    thinking_budget=thinking_budget,
                    thinking_level=thinking_level,
                )
                if thinking_cfg is not None:
                    config_kwargs["thinking_config"] = thinking_cfg
                t_req = time.monotonic()
                try:
                    res = self._call_with_retry(
                        lambda: client.models.generate_content(
                            model=model,
                            contents=user_p,
                            config=types.GenerateContentConfig(**config_kwargs),
                        )
                    )
                except Exception as first_err:
                    if "thinking_config" in config_kwargs and _is_unsupported_thinking_error(first_err):
                        retry_cfg = dict(config_kwargs)
                        retry_cfg.pop("thinking_config", None)
                        res = self._call_with_retry(
                            lambda: client.models.generate_content(
                                model=model,
                                contents=user_p,
                                config=types.GenerateContentConfig(**retry_cfg),
                            )
                        )
                    else:
                        raise
                self._record_usage(provider, model, time.monotonic() - t_req, res)
                self.last_error = None
                return clean_thinking(res.text)
            except Exception as e:
                err_kind = _classify_provider_error(e)
                err = LLMProviderError(provider, model, err_kind, str(e))
                self.last_error = str(err)
                logger.error(f"❌ Gemini Error [{err_kind}]: {e}")
                raise err from e
        elif provider in ("openrouter", "openai", "llama-server"):
            try:
                kwargs: Dict[str, Any] = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": user_p},
                    ],
                    "temperature": temp,
                }
                if json_mode:
                    if provider == "openrouter":
                        if json_schema is not None and self._openrouter_schema_mode_supported():
                            kwargs["response_format"] = {
                                "type": "json_schema",
                                "json_schema": {
                                    "name": _schema_name(json_schema),
                                    "strict": True,
                                    "schema": to_strict_json_schema(json_schema),
                                },
                            }
                        elif self._openrouter_json_mode_supported() is True:
                            kwargs["response_format"] = {"type": "json_object"}
                    elif json_schema is not None:
                        kwargs["response_format"] = {
                            "type": "json_schema",
                            "json_schema": {
                                "name": _schema_name(json_schema),
                                "schema": to_strict_json_schema(json_schema),
                            },
                        }
                    else:
                        kwargs["response_format"] = {"type": "json_object"}
                if max_tokens:
                    kwargs["max_tokens"] = max_tokens
                t_req = time.monotonic()
                res = self._call_with_retry(
                    lambda: client.chat.completions.create(**kwargs)
                )
                self._record_usage(provider, model, time.monotonic() - t_req, res)
                self.last_error = None
                return clean_thinking(res.choices[0].message.content)
            except Exception as e:
                retry_kwargs = dict(kwargs)
                should_retry_compat = False
                if (
                    json_mode
                    and "response_format" in retry_kwargs
                    and _is_unsupported_response_format_error(e)
                ):
                    should_retry_compat = True
                    if (
                        isinstance(retry_kwargs.get("response_format"), dict)
                        and retry_kwargs["response_format"].get("type") == "json_schema"
                    ):
                        retry_kwargs["response_format"] = {"type": "json_object"}
                    else:
                        retry_kwargs.pop("response_format", None)
                elif "temperature" in retry_kwargs and _is_unsupported_temperature_error(e):
                    should_retry_compat = True
                    retry_kwargs.pop("temperature", None)

                if should_retry_compat:
                    try:
                        res = self._call_with_retry(
                            lambda: client.chat.completions.create(**retry_kwargs)
                        )
                        self.last_error = None
                        return clean_thinking(res.choices[0].message.content)
                    except Exception as retry_e:
                        if (
                            json_mode
                            and retry_kwargs.get("response_format") == {"type": "json_object"}
                            and _is_unsupported_response_format_error(retry_e)
                        ):
                            plain_kwargs = dict(retry_kwargs)
                            plain_kwargs.pop("response_format", None)
                            try:
                                res = self._call_with_retry(
                                    lambda: client.chat.completions.create(**plain_kwargs)
                                )
                                self.last_error = None
                                return clean_thinking(res.choices[0].message.content)
                            except Exception as final_e:
                                retry_e = final_e
                        err_kind = _classify_provider_error(retry_e)
                        err = LLMProviderError(provider, model, err_kind, str(retry_e))
                        self.last_error = str(err)
                        logger.error(
                            f"❌ {provider} Error [{err_kind}] after compatibility retry: {retry_e}"
                        )
                        raise err from retry_e
                err_kind = _classify_provider_error(e)
                err = LLMProviderError(provider, model, err_kind, str(e))
                self.last_error = str(err)
                logger.error(f"❌ {provider} Error [{err_kind}]: {e}")
                raise err from e
        else:
            try:
                num_ctx = int(self.config.get("ollama_num_ctx", 16384))
                keep_alive = str(self.config.get("ollama_keep_alive", "5m"))
                options = {"temperature": temp, "num_ctx": num_ctx}
                if max_tokens:
                    options["num_predict"] = max_tokens
                kwargs = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": user_p},
                    ],
                    "options": options,
                    "keep_alive": keep_alive,
                }
                if json_mode:
                    if json_schema is not None:
                        kwargs["format"] = (
                            json_schema.model_json_schema()
                            if _is_pydantic_model_class(json_schema)
                            else json_schema
                        )
                    else:
                        kwargs["format"] = "json"
                t_req = time.monotonic()
                resp = self._call_with_retry(lambda: client.chat(**kwargs))
                self._record_usage(provider, model, time.monotonic() - t_req, resp)
                self.last_error = None
                return clean_thinking(resp["message"]["content"])
            except Exception as e:
                err_kind = _classify_provider_error(e)
                err = LLMProviderError(provider, model, err_kind, str(e))
                self.last_error = str(err)
                logger.error(f"❌ Ollama Error [{err_kind}]: {e}")
                raise err from e

    def chat(
        self,
        sys_p: str,
        user_p: str,
        temp: float = 0.1,
        max_tokens: Optional[int] = None,
        thinking_budget: Optional[int] = None,
        thinking_level: Optional[str] = None,
    ) -> str:
        primary = self.provider
        extra_kwargs: Dict[str, Any] = {}
        if thinking_budget is not None:
            extra_kwargs["thinking_budget"] = thinking_budget
        if thinking_level is not None:
            extra_kwargs["thinking_level"] = thinking_level
        primary_error: Optional[Exception] = None
        try:
            text = self._chat_with_provider(
                primary, sys_p, user_p, temp=temp, max_tokens=max_tokens, **extra_kwargs
            )
        except Exception as e:
            primary_error = e
            logger.error(f"❌ Provider {primary} nicht verfügbar: {e}")
            text = ""

        if not text and (self.provider_explicit or self.model_explicit):
            raise RuntimeError(
                f"Provider/model explicitly selected ({primary} / {self.model}); "
                "fallback disabled."
            ) from primary_error

        if not text and self._can_use_fallback(primary):
            if self.fallback_provider in ("openrouter", "openai", "gemini"):
                logger.warning(
                    f"⚠️ Switching to cloud fallback provider: {self.fallback_provider}"
                )
            try:
                text = self._chat_with_provider(
                    self.fallback_provider,
                    sys_p,
                    user_p,
                    temp=temp,
                    max_tokens=max_tokens,
                    **extra_kwargs,
                )
            except Exception as e:
                logger.error(
                    f"❌ Fallback-Provider {self.fallback_provider} nicht verfügbar: {e}"
                )
                raise
        if not text and primary_error is not None:
            raise primary_error
        return text

    def chat_json(
        self,
        sys_p: str,
        user_p: str,
        temp: float = 0.2,
        json_schema: Optional[Any] = None,
        max_tokens: Optional[int] = None,
        thinking_budget: Optional[int] = None,
        thinking_level: Optional[str] = None,
    ) -> Optional[str]:
        primary = self.provider
        call_kwargs: Dict[str, Any] = {"temp": temp, "json_mode": True}
        if json_schema is not None:
            call_kwargs["json_schema"] = json_schema
        if max_tokens is not None:
            call_kwargs["max_tokens"] = max_tokens
        if thinking_budget is not None:
            call_kwargs["thinking_budget"] = thinking_budget
        if thinking_level is not None:
            call_kwargs["thinking_level"] = thinking_level
        primary_error: Optional[Exception] = None
        try:
            text = self._chat_with_provider(primary, sys_p, user_p, **call_kwargs)
        except Exception as e:
            primary_error = e
            logger.error(f"❌ Provider {primary} nicht verfügbar: {e}")
            text = ""

        if not text and (self.provider_explicit or self.model_explicit):
            raise RuntimeError(
                f"Provider/model explicitly selected ({primary} / {self.model}); "
                "fallback disabled."
            ) from primary_error

        if not text and self._can_use_fallback(primary):
            if self.fallback_provider in ("openrouter", "openai", "gemini"):
                logger.warning(
                    f"⚠️ Switching to cloud fallback provider: {self.fallback_provider}"
                )
            try:
                text = self._chat_with_provider(
                    self.fallback_provider,
                    sys_p,
                    user_p,
                    **call_kwargs,
                )
            except Exception as e:
                logger.error(
                    f"❌ Fallback-Provider {self.fallback_provider} nicht verfügbar: {e}"
                )
                raise
        if not text and primary_error is not None:
            raise primary_error
        cleaned = clean_json_text(text)
        if not cleaned:
            return None
        try:
            json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON output from {primary}/{self.model}: {exc}"
            ) from exc
        return cleaned

    def unload(self) -> None:
        if self.provider in ("gemini", "openrouter", "openai", "llama-server"):
            return
        if self.provider == "ollama":
            client = self._clients.get("ollama")
            if client:
                try:
                    client.generate(model=self.model, keep_alive="0")
                except Exception as e:
                    logger.warning(f"❌ Modell-Entladen fehlgeschlagen: {e}")
