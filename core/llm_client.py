#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import re
import time
from typing import Any, Dict, Optional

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
DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"
DEFAULT_OPENROUTER_MODEL = "deepseek/deepseek-v4.1-flash"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLAMA_SERVER_BASE_URL = "http://127.0.0.1:8080/v1"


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
    """Detect a narrow, explicit unsupported-response_format error."""
    message = str(exc).lower()
    return "response_format" in message and any(
        token in message
        for token in ("unsupported", "not supported", "invalid parameter", "unknown parameter")
    )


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
    provider = provider.lower()
    if provider == "gemini-api":
        provider = "gemini"

    if provider == "gemini":
        return config.get("gemini_model") or DEFAULT_GEMINI_MODEL

    if provider == "openrouter":
        nested = config.get("openrouter")
        if isinstance(nested, dict) and nested.get("model"):
            return nested["model"]
        return config.get("openrouter_model") or DEFAULT_OPENROUTER_MODEL

    if provider == "openai":
        return config.get("openai_model") or config.get("llm_model") or DEFAULT_MODEL

    if provider == "ollama":
        return config.get("ollama_model") or DEFAULT_MODEL

    if provider == "llama-server":
        return (
            config.get("llama_server_model")
            or config.get("llm_model")
            or DEFAULT_MODEL
        )

    return config.get("llm_model") or DEFAULT_MODEL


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
            or os.getenv("OPENAI_BASE_URL", DEFAULT_OPENROUTER_BASE_URL)
        )
        self.llama_server_base_url = (
            self.config.get("llama_server_base_url")
            or os.getenv("LLAMA_SERVER_BASE_URL", DEFAULT_LLAMA_SERVER_BASE_URL)
        )
        self.ollama_host = (
            self.config.get("ollama_host")
            or os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
        )
        self.timeout = float(self.config.get("llm_timeout", 120.0))
        self.max_retries = max(0, int(self.config.get("llm_max_retries", 2)))
        self.retry_base_delay = max(
            0.0, float(self.config.get("llm_retry_base_delay", 1.0))
        )

        self._clients: Dict[str, Any] = {}
        self._models: Dict[str, str] = {}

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
            return OpenAI(base_url=base_url, api_key=api_key, timeout=self.timeout)
        except TypeError:
            return OpenAI(base_url=base_url, api_key=api_key)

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
            if value in ("supported", "true", "yes", "1"):
                return True
            if value in ("unsupported", "false", "no", "0"):
                return False
            return None

        params = self.config.get("openrouter_supported_parameters")
        if isinstance(params, (list, tuple, set)):
            return "response_format" in params
        if isinstance(params, str):
            return "response_format" in [p.strip() for p in params.split(",")]
        return None

    def _chat_with_provider(
        self,
        provider: str,
        sys_p: str,
        user_p: str,
        temp: float = 0.1,
        json_mode: bool = False,
        max_tokens: Optional[int] = None,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> str:
        provider = provider.lower()
        if provider == "gemini-api":
            provider = "gemini"
        self._init_provider(provider)
        client = self._clients[provider]
        model = self._models[provider]

        if provider == "gemini":
            try:
                time.sleep(1)
                config_kwargs = {
                    "system_instruction": sys_p,
                    "temperature": temp,
                }
                if json_mode:
                    config_kwargs["response_mime_type"] = "application/json"
                    if json_schema is not None:
                        config_kwargs["response_schema"] = json_schema
                res = self._call_with_retry(
                    lambda: client.models.generate_content(
                        model=model,
                        contents=user_p,
                        config=types.GenerateContentConfig(**config_kwargs),
                    )
                )
                return clean_thinking(res.text)
            except Exception as e:
                print(f"❌ Gemini Error: {e}")
                return ""
        elif provider in ("openrouter", "openai", "llama-server"):
            try:
                kwargs = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": user_p},
                    ],
                    "temperature": temp,
                }
                if json_mode:
                    if provider == "openrouter":
                        if self._openrouter_json_mode_supported() is True:
                            kwargs["response_format"] = {"type": "json_object"}
                    elif json_schema is not None:
                        kwargs["response_format"] = {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "structured_output",
                                "schema": json_schema,
                            },
                        }
                    else:
                        kwargs["response_format"] = {"type": "json_object"}
                if max_tokens:
                    kwargs["max_tokens"] = max_tokens
                res = self._call_with_retry(
                    lambda: client.chat.completions.create(**kwargs)
                )
                return clean_thinking(res.choices[0].message.content)
            except Exception as e:
                if (
                    json_mode
                    and "response_format" in kwargs
                    and _is_unsupported_response_format_error(e)
                ):
                    retry_kwargs = dict(kwargs)
                    if (
                        provider != "openrouter"
                        and isinstance(kwargs.get("response_format"), dict)
                        and kwargs["response_format"].get("type") == "json_schema"
                    ):
                        retry_kwargs["response_format"] = {"type": "json_object"}
                    else:
                        retry_kwargs.pop("response_format", None)
                    try:
                        res = self._call_with_retry(
                            lambda: client.chat.completions.create(**retry_kwargs)
                        )
                        return clean_thinking(res.choices[0].message.content)
                    except Exception as retry_e:
                        print(
                            f"❌ {provider} Error after retry without "
                            f"response_format: {retry_e}"
                        )
                        return ""
                print(f"❌ {provider} Error: {e}")
                return ""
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
                    kwargs["format"] = json_schema if json_schema is not None else "json"
                resp = self._call_with_retry(lambda: client.chat(**kwargs))
                return clean_thinking(resp["message"]["content"])
            except Exception as e:
                print(f"❌ Ollama Error: {e}")
                return ""

    def chat(
        self,
        sys_p: str,
        user_p: str,
        temp: float = 0.1,
        max_tokens: Optional[int] = None,
    ) -> str:
        primary = self.provider
        try:
            text = self._chat_with_provider(
                primary, sys_p, user_p, temp=temp, max_tokens=max_tokens
            )
        except Exception as e:
            print(f"❌ Provider {primary} nicht verfügbar: {e}")
            text = ""

        if not text and (self.provider_explicit or self.model_explicit):
            raise RuntimeError(
                f"Provider/model explicitly selected ({primary} / {self.model}); "
                "fallback disabled."
            )

        if not text and self.fallback_provider and self.fallback_provider != primary:
            if self.fallback_provider in ("openrouter", "openai", "gemini"):
                print(
                    f"⚠️ Switching to cloud fallback provider: {self.fallback_provider}"
                )
            try:
                text = self._chat_with_provider(
                    self.fallback_provider,
                    sys_p,
                    user_p,
                    temp=temp,
                    max_tokens=max_tokens,
                )
            except Exception as e:
                print(
                    f"❌ Fallback-Provider {self.fallback_provider} nicht verfügbar: {e}"
                )
                text = ""
        return text

    def chat_json(
        self,
        sys_p: str,
        user_p: str,
        temp: float = 0.2,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        primary = self.provider
        try:
            call_kwargs: Dict[str, Any] = {"temp": temp, "json_mode": True}
            if json_schema is not None:
                call_kwargs["json_schema"] = json_schema
            text = self._chat_with_provider(primary, sys_p, user_p, **call_kwargs)
        except Exception as e:
            print(f"❌ Provider {primary} nicht verfügbar: {e}")
            text = ""

        if not text and (self.provider_explicit or self.model_explicit):
            raise RuntimeError(
                f"Provider/model explicitly selected ({primary} / {self.model}); "
                "fallback disabled."
            )

        if not text and self.fallback_provider and self.fallback_provider != primary:
            if self.fallback_provider in ("openrouter", "openai", "gemini"):
                print(
                    f"⚠️ Switching to cloud fallback provider: {self.fallback_provider}"
                )
            try:
                fb_kwargs: Dict[str, Any] = {"temp": temp, "json_mode": True}
                if json_schema is not None:
                    fb_kwargs["json_schema"] = json_schema
                text = self._chat_with_provider(
                    self.fallback_provider,
                    sys_p,
                    user_p,
                    **fb_kwargs,
                )
            except Exception as e:
                print(
                    f"❌ Fallback-Provider {self.fallback_provider} nicht verfügbar: {e}"
                )
                text = ""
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
                    print(f"❌ Modell-Entladen fehlgeschlagen: {e}")
