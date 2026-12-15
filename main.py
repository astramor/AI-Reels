#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
main.py
-------
Zentraler Einstiegspunkt für den Video-Highlight-Generator (PythonReels).
Orchestriert die Argument-Verarbeitung und ruft die Pipeline auf.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional
from loguru import logger

# Import der Kern-Pipeline
from core.artifacts import slugify_identifier
from core.config import load_dotenv_into_environ, load_yaml_defaults, settings
from core.llm_client import UnifiedLLM
from core.logging_setup import setup_logging as configure_core_logging
from domains.highlights.parser import HighlightParser
from domains.video.hardware import detect_available_nvenc_codecs
from video_highlight_pipeline_smart import run_smart_pipeline


def setup_logging(verbose: bool):
    """Konfiguriert das Logging-Level und die Stdlib-Bridge."""
    configure_core_logging(verbose=verbose, intercept_stdlib=True)


def main(argv: Optional[List[str]] = None) -> int:
    """
    Hauptfunktion des Programms.
    Gibt 0 bei Erfolg, 1 bei Laufzeitfehlern und 2 bei Benutzerfehlern zurück.
    """
    if argv is None:
        argv = sys.argv[1:]

    parser = argparse.ArgumentParser(
        description="PythonReels: Automatisierter Video-Highlight-Generator mit KI-Transkription und Smart-Tracking."
    )

    # Basis-Argumente
    parser.add_argument(
        "--video",
        required=True,
        help="Pfad zum Quellvideo (16:9)."
    )
    parser.add_argument(
        "--spans_json",
        help="Pfad zur JSON-Datei mit den Highlights. Falls nicht vorhanden, wird sie generiert."
    )
    
    # Optionale Erweiterungen
    parser.add_argument(
        "--srt_input",
        help="Optional: SRT-Datei für die automatische Highlight-Generierung (falls spans_json fehlt)."
    )
    parser.add_argument(
        "--out_dir",
        "--out-root",
        dest="out_dir",
        default=str(settings.out_root or settings.out_dir),
        help=f"Ausgabe-Root-Verzeichnis für Deliverables & Work-Ordner (Standard: {settings.out_root or settings.out_dir})."
    )
    parser.add_argument(
        "--run-tag",
        default=None,
        help="Optionales Tag für versionierte Läufe (<video_slug>__<tag>), teilt Transkription mit dem Basis-Lauf."
    )
    parser.add_argument(
        "--transcription_json",
        help="Pfad zur WhisperX JSON-Datei für Karaoke-Untertitel."
    )
    parser.add_argument(
        "--music_dir",
        help="Verzeichnis mit Hintergrundmusik-Dateien (.mp3, .wav)."
    )
    parser.add_argument(
        "--subtitles",
        help="Pfad zu einer SRT-Datei für klassische Untertitel (Burn-in)."
    )

    # Flag-Overrides
    parser.add_argument(
        "--config",
        default=None,
        help="Optionaler Pfad zu einer YAML-Konfigurationsdatei (Standard: config.yaml)."
    )
    parser.add_argument(
        "--llm-provider",
        default=None,
        help="Überschreibt den aktiven LLM-Provider (ollama, openrouter, gemini, openai, llama-server)."
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="Überschreibt das Modell für den aktiven Provider."
    )
    parser.add_argument(
        "--openrouter-model",
        default=None,
        help="Explizites OpenRouter-Modell (z.B. deepseek/deepseek-v4.1-flash)."
    )
    parser.add_argument(
        "--gemini-model",
        default=None,
        help="Explizites Gemini-Modell (z.B. gemini-3.6-flash)."
    )
    parser.add_argument(
        "--ollama-model",
        default=None,
        help="Explizites lokales Ollama-Modell (z.B. qwen2.5:14b-instruct-q6_K)."
    )
    parser.add_argument(
        "--llm-fallback-provider",
        default=None,
        help="Optionaler Fallback-Provider bei Ausfall (z.B. ollama)."
    )
    parser.add_argument(
        "--blur-bg",
        "--blur_bg",
        dest="blur_bg",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Hintergrund weichzeichnen aktivieren/deaktivieren (statt Smart-Tracking Crop)."
    )
    parser.add_argument(
        "--nvenc",
        dest="nvenc",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="NVIDIA Hardware-Encoding aktivieren/deaktivieren."
    )
    
    # Qualitätsanforderungen / Flags
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Gibt nur die Konfiguration und die geplanten Schritte aus, ohne die Verarbeitung zu starten."
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Aktiviert detailliertes Logging (DEBUG level)."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Erzwingt die Neu-Generierung aller Artefakte (Transkription, Highlights), auch wenn sie bereits existieren."
    )

    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        # Bei --help oder falschen Argumenten gibt argparse SystemExit aus.
        # Wenn es ein Fehler war (code != 0), geben wir 2 zurück.
        if e.code == 0:
            return 0
        return 2

    # Logging Setup
    setup_logging(args.verbose)
    load_dotenv_into_environ()

    # Optional: Alternative YAML-Config laden
    if getattr(args, "config", None):
        cfg_path = Path(args.config)
        if not cfg_path.exists():
            logger.error(f"Konfigurationsdatei nicht gefunden: {args.config}")
            return 2
        for k, v in load_yaml_defaults(cfg_path).items():
            if hasattr(settings, k) and v not in (None, ""):
                setattr(settings, k, v)

    # Validierung (Benutzerfehler -> Code 2)
    video_path = Path(args.video)
    if not video_path.exists():
        logger.error(f"Video-Datei nicht gefunden: {args.video}")
        return 2

    # Settings Overrides
    if getattr(args, "llm_provider", None):
        settings.llm_provider = args.llm_provider
    if getattr(args, "llm_fallback_provider", None):
        settings.llm_fallback_provider = args.llm_fallback_provider
    if getattr(args, "openrouter_model", None):
        settings.openrouter_model = args.openrouter_model
    if getattr(args, "gemini_model", None):
        settings.gemini_model = args.gemini_model
    if getattr(args, "ollama_model", None):
        settings.ollama_model = args.ollama_model
    if getattr(args, "llm_model", None):
        active_prov = settings.llm_provider.lower()
        if active_prov in ("gemini", "gemini-api"):
            settings.gemini_model = args.llm_model
        elif active_prov == "openrouter":
            settings.openrouter_model = args.llm_model
        elif active_prov == "ollama":
            settings.ollama_model = args.llm_model
        elif active_prov == "openai":
            settings.openai_model = args.llm_model
        elif active_prov == "llama-server":
            settings.llama_server_model = args.llm_model
        settings.llm_model = args.llm_model

    if args.blur_bg is not None:
        settings.blur_bg = args.blur_bg

    if args.nvenc is True:
        available_codecs = detect_available_nvenc_codecs()
        if "h264_nvenc" in available_codecs:
            settings.nvenc = True
            logger.info("NVIDIA NVENC Hardware-Beschleunigung aktiviert.")
        else:
            settings.nvenc = False
            logger.warning("NVENC 'h264_nvenc' nicht verfügbar. Automatischer Fallback auf CPU (libx264).")
    elif args.nvenc is False:
        settings.nvenc = False
        logger.info("NVIDIA NVENC per CLI deaktiviert (CPU libx264).")

    out_dir = Path(args.out_dir)
    explicit_spans_json = Path(args.spans_json) if args.spans_json else None
    video_slug = slugify_identifier(video_path.stem, max_len=48)
    run_name = (
        f"{video_slug}__{slugify_identifier(args.run_tag, max_len=24)}"
        if args.run_tag
        else video_slug
    )
    planned_root = out_dir / run_name
    spans_json_preview = (
        explicit_spans_json
        if explicit_spans_json is not None
        else planned_root / "work" / "02_editorial" / "reel_spans.json"
    )

    # Dry Run Logik
    if args.dry_run:
        logger.info("=== DRY RUN MODE ===")
        logger.info("Zentrale Konfiguration:")
        config_dict = settings.model_dump()
        for key, value in config_dict.items():
            # Sensitive Daten maskieren
            if "key" in key.lower() or "secret" in key.lower():
                logger.info(f"  {key}: [VERSTECKT]")
            else:
                logger.info(f"  {key}: {value}")

        logger.info("Geplante Pipeline-Schritte:")
        preflight = UnifiedLLM.from_settings(settings).preflight_check()
        logger.info(
            f"  - LLM: {preflight['provider']} / {preflight['model']} "
            f"(Endpoint: {preflight['base_url']}, Key: {preflight['api_key_source']})"
        )
        for err in preflight.get("errors", []):
            logger.warning(f"  - LLM Hinweis: {err}")
        logger.info(f"  - Quellvideo: {video_path}")
        logger.info(f"  - Deliverables: {planned_root / 'deliverables'}")
        logger.info(f"  - Work-Ordner:  {planned_root / 'work'}")

        if spans_json_preview.exists():
            logger.info(f"  - Highlights-Datei gefunden: {spans_json_preview}")
            parser_hl = HighlightParser()
            try:
                marks = parser_hl.load_highlights_from_json(spans_json_preview)
                logger.info(f"  - Geplante Clips ({len(marks)}):")
                for idx, m in enumerate(marks, start=1):
                    end_str = f" bis {m.end}s" if m.end else " (Endzeit wird berechnet)"
                    logger.info(f"    {idx:02d}. {m.label} [Start: {m.start}s{end_str}]")
            except Exception as e:
                logger.warning(f"  - Konnte Highlights nicht parsen: {e}")
        else:
            logger.info(f"  - Highlights-Datei fehlt. Wird generiert aus: {args.srt_input or 'WhisperX Auto-Transkription'}")

        logger.info("Dry-run erfolgreich beendet. Keine Videoverarbeitung wurde gestartet.")
        return 0

    logger.info("Starte PythonReels Pipeline...")

    try:
        pipeline_kwargs = {
            "video_path": video_path,
            "spans_json": explicit_spans_json,
            "srt_input": Path(args.srt_input) if args.srt_input else None,
            "out_dir": out_dir,
            "transcription_json": Path(args.transcription_json) if args.transcription_json else None,
            "music_dir": Path(args.music_dir) if args.music_dir else None,
            "subtitles": Path(args.subtitles) if args.subtitles else None,
            "force_rebuild": args.force,
        }
        if args.run_tag:
            pipeline_kwargs["run_tag"] = args.run_tag
        run_smart_pipeline(**pipeline_kwargs)
        logger.success("Pipeline erfolgreich abgeschlossen!")
        return 0
    except Exception as e:
        logger.exception(f"Kritischer Fehler während der Pipeline-Ausführung: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
