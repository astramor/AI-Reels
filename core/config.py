from contextvars import ContextVar
from pydantic import Field, SecretStr, field_validator
from pydantic.fields import FieldInfo
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Type
import os
import shutil
import yaml
from loguru import logger

SETTINGS_ALIASES = {
    "manifest": "manifest_path",
    "crf": "ffmpeg_crf",
    "preset": "ffmpeg_preset",
    "audio_bitrate": "ffmpeg_audio_bitrate",
    "ducking_threshold": "ffmpeg_ducking_threshold",
    "ducking_ratio": "ffmpeg_ducking_ratio",
    "ducking_attack": "ffmpeg_ducking_attack",
    "ducking_release": "ffmpeg_ducking_release",
    "openai_base_url": "openai_base_url",
    "openai_api_key": "openai_api_key",
    "openrouter_base_url": "openrouter_base_url",
    "openrouter_api_key": "openrouter_api_key",
    "openrouter_json_mode": "openrouter_json_mode",
}


def load_dotenv_into_environ(dotenv_path: Path = Path(".env")) -> Dict[str, str]:
    """Load key=value pairs from .env into os.environ without overwriting existing env vars."""
    path = Path(dotenv_path)
    if not path.exists():
        return {}
    loaded: Dict[str, str] = {}
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return {}

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        loaded[key] = val
        if not os.environ.get(key):
            os.environ[key] = val
    return loaded


def load_yaml_defaults(yaml_path: Path = Path("config.yaml")) -> dict:
    """Load config.yaml and map its keys to Settings field names."""
    yaml_path = Path(yaml_path)
    if not yaml_path.exists():
        return {}
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except (yaml.YAMLError, OSError) as exc:
        logger.error(f"Fehler beim Laden von {yaml_path}: {exc}")
        raise
    if not isinstance(data, dict):
        return {}
    mapped = {SETTINGS_ALIASES.get(key, key): value for key, value in data.items()}
    # API keys and all other settings are environment-first: empty/null API
    # keys and any YAML value shadowed by a set environment variable are omitted.
    api_key_fields = ("openai_api_key", "gemini_api_key", "openrouter_api_key")
    for key in api_key_fields:
        if mapped.get(key) in ("", None):
            mapped.pop(key, None)

    for field_name, field_info in Settings.model_fields.items():
        if field_name not in mapped:
            continue
        alias = field_info.validation_alias
        env_name = alias if isinstance(alias, str) else field_name.upper()
        if os.getenv(env_name, "").strip():
            mapped.pop(field_name, None)
    return mapped


class _YamlConfigSettingsSource(PydanticBaseSettingsSource):
    """Low-priority YAML settings source evaluated after init, env, and .env."""

    def __init__(self, settings_cls: Type[BaseSettings], yaml_path: Path):
        super().__init__(settings_cls)
        self.yaml_path = Path(yaml_path)
        self._data = load_yaml_defaults(self.yaml_path)

    def get_field_value(
        self, field: FieldInfo, field_name: str
    ) -> Tuple[Any, str, bool]:
        if field_name in self._data:
            return self._data[field_name], field_name, False
        return None, field_name, False

    def __call__(self) -> Dict[str, Any]:
        return {
            field_name: self._data[field_name]
            for field_name in self.settings_cls.model_fields
            if field_name in self._data
        }


_ACTIVE_YAML_PATH: ContextVar[Optional[Path]] = ContextVar(
    "_ACTIVE_YAML_PATH", default=None
)

def get_default_device() -> str:
    return "cuda" if shutil.which("nvidia-smi") else "cpu"

def get_default_compute_type() -> str:
    return "float16" if shutil.which("nvidia-smi") else "int8"

LLMProvider = Literal[
    "ollama",
    "openrouter",
    "gemini",
    "gemini-api",
    "openai",
    "llama-server",
]


class Settings(BaseSettings):
    """
    Zentrale Konfigurationsklasse für die gesamte Anwendung.
    Lädt Einstellungen aus der Umgebungsvariable oder der .env Datei.
    """

    # --- API Keys & Provider ---
    gemini_api_key: Optional[SecretStr] = Field(default=None, validation_alias="GEMINI_API_KEY")
    llm_provider: LLMProvider = Field(default="ollama", validation_alias="LLM_PROVIDER")
    llm_model: str = Field(default="qwen2.5:14b-instruct-q6_K", validation_alias="LLM_MODEL")
    gemini_model: str = Field(default="gemini-3.6-flash", validation_alias="GEMINI_MODEL")
    openrouter_model: Optional[str] = Field(default=None, validation_alias="OPENROUTER_MODEL")
    openai_model: Optional[str] = Field(default=None, validation_alias="OPENAI_MODEL")
    ollama_model: Optional[str] = Field(default=None, validation_alias="OLLAMA_MODEL")
    llama_server_model: Optional[str] = Field(default=None, validation_alias="LLAMA_SERVER_MODEL")

    # --- OpenAI-compatible providers (OpenRouter, llama-server, etc.) ---
    openai_base_url: str = Field(default="https://api.openai.com/v1", validation_alias="OPENAI_BASE_URL")
    openai_api_key: Optional[SecretStr] = Field(default=None, validation_alias="OPENAI_API_KEY")
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1", validation_alias="OPENROUTER_BASE_URL")
    openrouter_api_key: Optional[SecretStr] = Field(default=None, validation_alias="OPENROUTER_API_KEY")
    openrouter_json_mode: str = Field(default="unknown", validation_alias="OPENROUTER_JSON_MODE")
    llama_server_base_url: str = Field(default="http://127.0.0.1:8080/v1", validation_alias="LLAMA_SERVER_BASE_URL")
    ollama_host: str = Field(default="http://127.0.0.1:11434", validation_alias="OLLAMA_HOST")
    llm_fallback_provider: str = Field(default="ollama", validation_alias="LLM_FALLBACK_PROVIDER")
    allow_cloud_fallback: bool = Field(default=False, validation_alias="ALLOW_CLOUD_FALLBACK")
    llm_provider_explicit: bool = False
    model_explicit: bool = False
    llm_timeout: float = Field(default=120.0, validation_alias="LLM_TIMEOUT", gt=0.0)
    llm_max_retries: int = Field(default=2, validation_alias="LLM_MAX_RETRIES", ge=0)
    gemini_request_delay: float = Field(default=0.0, validation_alias="GEMINI_REQUEST_DELAY", ge=0.0)
    gemini_thinking: Dict[str, Any] = Field(default_factory=dict)
    cloud_chunk_chars: int = Field(default=250000, validation_alias="CLOUD_CHUNK_CHARS", gt=0)
    llm_steps: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

    # --- WhisperX / Transcription ---
    whisper_model: str = Field(default="large-v3", validation_alias="WHISPER_MODEL")
    whisper_language: Optional[str] = Field(default="de", validation_alias="WHISPER_LANGUAGE")
    
    # --- CUDA / Device ---
    whisper_device: str = Field(default_factory=get_default_device, validation_alias="WHISPER_DEVICE")
    whisper_device_index: int = Field(default=0, validation_alias="WHISPER_DEVICE_INDEX")
    
    # --- Compute ---
    whisper_compute_type: str = Field(default_factory=get_default_compute_type, validation_alias="WHISPER_COMPUTE_TYPE")
    
    # --- Performance ---
    whisper_batch_size: int = Field(default=16, validation_alias="WHISPER_BATCH_SIZE")
    whisper_threads: int = Field(default=4, validation_alias="WHISPER_THREADS")
    whisper_chunk_size: int = Field(default=30, validation_alias="WHISPER_CHUNK_SIZE")
    max_parallel_renders: int = Field(default=2, validation_alias="MAX_PARALLEL_RENDERS", gt=0)
    
    # --- Alignment ---
    align_model: Optional[str] = Field(default=None, validation_alias="ALIGN_MODEL")
    enable_alignment: bool = Field(default=True, validation_alias="ENABLE_ALIGNMENT")
    return_char_alignments: bool = Field(default=False, validation_alias="RETURN_CHAR_ALIGNMENTS")
    
    # --- VAD ---
    vad_method: str = Field(default="pyannote", validation_alias="VAD_METHOD")
    vad_onset: float = Field(default=0.500, validation_alias="VAD_ONSET")
    vad_offset: float = Field(default=0.363, validation_alias="VAD_OFFSET")
    
    # --- Optional: Diarization ---
    diarization_enabled: bool = Field(default=False, validation_alias="DIARIZATION_ENABLED")
    min_speakers: Optional[int] = Field(default=None, validation_alias="MIN_SPEAKERS")
    max_speakers: Optional[int] = Field(default=None, validation_alias="MAX_SPEAKERS")

    # --- Pfade ---
    raw_dir: Path = Field(default=Path("raw_videos"), validation_alias="RAW_DIR")
    out_dir: Path = Field(default=Path("output"), validation_alias="OUT_DIR")

    # --- FFmpeg & Video Encoding ---
    ffmpeg_crf: int = Field(default=20, validation_alias="FFMPEG_CRF", ge=0, le=51)
    ffmpeg_preset: str = Field(default="veryfast", validation_alias="FFMPEG_PRESET")
    ffmpeg_audio_bitrate: str = Field(default="192k", validation_alias="FFMPEG_AUDIO_BITRATE")

    # --- Audio Ducking (Musik) ---
    ffmpeg_ducking_threshold: float = Field(
        default=0.08, validation_alias="FFMPEG_DUCKING_THRESHOLD", ge=0.0
    )
    ffmpeg_ducking_ratio: float = Field(default=5.0, validation_alias="FFMPEG_DUCKING_RATIO", gt=0.0)
    ffmpeg_ducking_attack: float = Field(default=50.0, validation_alias="FFMPEG_DUCKING_ATTACK", ge=0.0)
    ffmpeg_ducking_release: float = Field(default=1200.0, validation_alias="FFMPEG_DUCKING_RELEASE", ge=0.0)

    # --- Allgemeine Pfad-Einstellungen ---
    manifest_path: Path = Field(default=Path("sermon_windows.yaml"), validation_alias="MANIFEST_PATH")
    input_dir: Optional[Path] = Field(default=None, validation_alias="INPUT_DIR")
    out_root: Path = Field(default=Path("output"), validation_alias="OUT_ROOT")
    music_dir: Optional[Path] = Field(default=None, validation_alias="MUSIC_DIR")

    # --- Batch / Workflow Flags ---
    whisper: bool = Field(default=True, validation_alias="WHISPER")
    whisper_vad: bool = Field(default=False, validation_alias="WHISPER_VAD")
    no_cudnn: bool = Field(default=False, validation_alias="NO_CUDNN")
    summarizer_script: str = Field(default="srt_summarizer_local.py", validation_alias="SUMMARIZER_SCRIPT")
    summarizer_mode: str = Field(default="fast", validation_alias="SUMMARIZER_MODE")
    summarizer_preset: str = Field(default="reel", validation_alias="SUMMARIZER_PRESET")
    summarizer_timeout: int = Field(default=900, validation_alias="SUMMARIZER_TIMEOUT")
    strict_snap_tol: int = Field(default=8, validation_alias="STRICT_SNAP_TOL")
    min_gap_sec: int = Field(default=75, validation_alias="MIN_GAP_SEC")
    target_count: int = Field(default=6, validation_alias="TARGET_COUNT", ge=1, le=20)
    max_highlights: int = Field(default=10, validation_alias="MAX_HIGHLIGHTS")
    fix_spelling: bool = Field(default=False, validation_alias="FIX_SPELLING")
    spelling_mode: str = Field(default="clips", validation_alias="SPELLING_MODE")
    verify_sermon_bounds: bool = Field(default=True, validation_alias="VERIFY_SERMON_BOUNDS")
    llm_titles: bool = Field(default=True, validation_alias="LLM_TITLES")
    build_spans: bool = Field(default=True, validation_alias="BUILD_SPANS")
    spans_script: str = Field(default="build_highlight_spans.py", validation_alias="SPANS_SCRIPT")
    span_min: int = Field(default=15, validation_alias="SPAN_MIN")
    span_max: int = Field(default=32, validation_alias="SPAN_MAX")
    span_target_min: int = Field(default=20, validation_alias="SPAN_TARGET_MIN")
    span_target_max: int = Field(default=28, validation_alias="SPAN_TARGET_MAX")
    title_min: int = Field(default=3, validation_alias="TITLE_MIN")
    title_max: int = Field(default=6, validation_alias="TITLE_MAX")
    end_boundary: str = Field(default="end", validation_alias="END_BOUNDARY")
    end_forward_tol: int = Field(default=2, validation_alias="END_FORWARD_TOL")
    default_hashtags: List[str] = Field(
        default_factory=lambda: [
            "#ChristustreffMering",
            "#Mering",
            "#Gottesdienst",
            "#Gemeinschaft",
            "#Predigt",
            "#Alltag",
        ]
    )
    church_location: str = Field(
        default="Wallbergstraße 10-12, Mering",
        validation_alias="CHURCH_LOCATION",
    )
    render: bool = Field(default=True, validation_alias="RENDER")
    confirm_spans: bool = Field(default=True, validation_alias="CONFIRM_SPANS")
    confirm_subtitles: bool = Field(default=True, validation_alias="CONFIRM_SUBTITLES")

    # --- Pipeline Verhalten & Design ---
    subtitle_fontsize: int = Field(default=32, validation_alias="SUBTITLE_FONTSIZE", gt=0)
    overlay_title: bool = Field(default=False, validation_alias="OVERLAY_TITLE")
    overlay_fontsize: int = Field(default=40, validation_alias="OVERLAY_FONTSIZE", gt=0)
    overlay_margin_top: int = Field(default=140, validation_alias="OVERLAY_MARGIN_TOP")
    
    loudnorm: bool = Field(default=False, validation_alias="LOUDNORM")
    audio_denoise: bool = Field(default=True, validation_alias="AUDIO_DENOISE")
    audio_limiter_db: float = Field(default=-1.5, validation_alias="AUDIO_LIMITER_DB", ge=-6.0, le=0.0)
    fade_in: bool = Field(default=False, validation_alias="FADE_IN")
    fade_in_sec: float = Field(default=0.5, validation_alias="FADE_IN_SEC", ge=0.0)
    fade_out: bool = Field(default=False, validation_alias="FADE_OUT")
    fade_sec: float = Field(default=1.5, validation_alias="FADE_SEC", ge=0.0)
    
    reencode: bool = Field(default=False, validation_alias="REENCODE")
    nvenc: bool = Field(default=False, validation_alias="NVENC")
    blur_bg: bool = Field(default=False, validation_alias="BLUR_BG")
    
    prefix: str = Field(default="highlight_", validation_alias="PREFIX")
    preroll: float = Field(default=0.0, validation_alias="PREROLL", ge=0.0)
    postroll: float = Field(default=0.0, validation_alias="POSTROLL", ge=0.0)
    max_window: float = Field(default=60.0, validation_alias="MAX_WINDOW", gt=0.0)
    srt_min_first: float = Field(default=0.6, validation_alias="SRT_MIN_FIRST")
    
    color_grade: bool = Field(default=False, validation_alias="COLOR_GRADE")
    music_volume: float = Field(default=0.15, validation_alias="MUSIC_VOLUME", ge=0.0, le=1.0)
    
    # --- Face Tracking ---
    face_detect_on_start: bool = Field(default=True, validation_alias="FACE_DETECT_ON_START")
    face_first_robust: bool = Field(default=True, validation_alias="FACE_FIRST_ROBUST")
    face_first_range: float = Field(default=1.0, validation_alias="FACE_FIRST_RANGE")
    face_first_grid: float = Field(default=0.4, validation_alias="FACE_FIRST_GRID")
    face_first_steps: int = Field(default=3, validation_alias="FACE_FIRST_STEPS")
    face_first_sample_rate: float = Field(default=8.0, validation_alias="FACE_FIRST_SAMPLE_RATE", gt=0.0)
    face_use_pose_fallback: bool = Field(default=True, validation_alias="FACE_USE_POSE_FALLBACK")
    face_center: bool = Field(default=True, validation_alias="FACE_CENTER")
    face_track: bool = Field(default=True, validation_alias="FACE_TRACK")
    face_sample_rate: float = Field(default=10.0, validation_alias="FACE_SAMPLE_RATE", gt=0.0)
    face_min_conf: float = Field(default=0.4, validation_alias="FACE_MIN_CONF")
    face_smooth_sec: float = Field(default=2.5, validation_alias="FACE_SMOOTH_SEC")
    face_keys: int = Field(default=15, validation_alias="FACE_KEYS", ge=1)
    face_forward_probe: float = Field(default=0.0, validation_alias="FACE_FORWARD_PROBE")
    fallback_third: str = Field(default="center", validation_alias="FALLBACK_THIRD")
    
    export_srt: bool = Field(default=False, validation_alias="EXPORT_SRT")
    subtitle_style: Optional[str] = Field(default=None, validation_alias="SUBTITLE_STYLE")
    reel: bool = Field(default=False, validation_alias="REEL")

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalize_llm_provider(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        validate_assignment=True,
        populate_by_name=True,
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: Type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> Tuple[PydanticBaseSettingsSource, ...]:
        yaml_path = _ACTIVE_YAML_PATH.get()
        if yaml_path is None:
            return (init_settings, env_settings, dotenv_settings, file_secret_settings)
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            _YamlConfigSettingsSource(settings_cls, yaml_path),
            file_secret_settings,
        )

    @classmethod
    def from_yaml(
        cls,
        yaml_path: Path = Path("config.yaml"),
        **overrides: Any,
    ) -> "Settings":
        """Load settings with strict precedence: overrides > env > .env > YAML > defaults."""
        token = _ACTIVE_YAML_PATH.set(Path(yaml_path))
        try:
            return cls(**overrides)
        finally:
            _ACTIVE_YAML_PATH.reset(token)


settings = Settings.from_yaml()
