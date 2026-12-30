class LLMApiError(Exception):
    """Geworfen bei Fehlern in der Kommunikation mit der LLM-API (Ollama/Gemini)."""
    pass


class LLMProviderError(LLMApiError, RuntimeError):
    """Strukturierter Provider-Fehler mit Fehlertyp (auth, billing, model_not_found, transient, error)."""

    def __init__(self, provider: str, model: str, kind: str, detail: str):
        self.provider = str(provider)
        self.model = str(model)
        self.kind = str(kind)
        self.detail = str(detail)
        super().__init__(f"{self.provider}/{self.model} ({self.kind}): {self.detail}")


class LLMInvalidJsonError(Exception):
    """Geworfen, wenn die LLM-Ausgabe kein valides JSON enthält."""
    pass
