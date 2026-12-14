# Projekt-Konventionen (ai-reels)

Die verbindlichen Architektur- und Änderungsregeln stehen in `AGENTS.md`.

## Code-Qualität & Verifikation

- Python >= 3.10 (Konfiguration und Ruff-Regeln in `pyproject.toml`).
- Nach jeder Code-Änderung ausführen:
  - `.venv/bin/python -m py_compile <geänderte_dateien>`
  - `ruff check .`
  - `OPENAI_API_KEY=testenv .venv/bin/python -m pytest -q`
- Keine Klartext-API-Keys im Repository oder in `config.yaml`; Umgebungsvariablen (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`) haben Vorrang.
- Das Verzeichnis `old_files/` wird bei Refactorings ignoriert.
