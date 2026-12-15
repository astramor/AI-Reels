#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Church schedule frontmatter parser (besuchen.md) for Friday invitations."""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from loguru import logger

CHURCH_LOCATION = "Wallbergstraße 10-12, Mering"
_GERMAN_WEEKDAYS = (
    "Montag",
    "Dienstag",
    "Mittwoch",
    "Donnerstag",
    "Freitag",
    "Samstag",
    "Sonntag",
)


def _next_sunday_date_str(now: Optional[datetime] = None) -> str:
    ref = now or datetime.now()
    days_until_sunday = (6 - ref.weekday()) % 7
    next_sun = ref + timedelta(days=days_until_sunday)
    return f"Sonntag, {next_sun.strftime('%d.%m.')}, 10:00 Uhr"


def get_next_sunday_info(
    yaml_path: Optional[Path],
    now: Optional[datetime] = None,
    *,
    default_location: Optional[str] = None,
) -> Dict[str, Any]:
    """Parse upcoming Sunday service details from a YAML/frontmatter schedule."""
    ref_now = now or datetime.now()
    location = str(default_location or CHURCH_LOCATION).strip() or CHURCH_LOCATION
    defaults: Dict[str, Any] = {
        "date": _next_sunday_date_str(ref_now),
        "location": location,
        "prediger": "",
        "thema": "",
        "specials": "",
        "has_kigo": False,
        "has_abendmahl": False,
        "is_familiengottesdienst": False,
        "has_real_data": False,
    }
    if not yaml_path:
        logger.warning(
            "⚠️ Hinweis: Kein --church-yaml angegeben – Friday-Captions nutzen neutrale Einladung ohne Platzhalter-Fakten."
        )
        return defaults
    path = Path(yaml_path)
    if not path.exists():
        logger.warning(
            f"⚠️ Hinweis: Church-YAML nicht gefunden ({path}) – Friday-Captions nutzen neutrale Einladung ohne Platzhalter-Fakten."
        )
        return defaults

    try:
        content = path.read_text(encoding="utf-8")
        parts = content.split("---")
        yaml_content = parts[1] if len(parts) >= 3 else content
        data = yaml.safe_load(yaml_content) or {}

        for entry in data.get("termine", []):
            raw_date = str(entry.get("date", "")).strip().strip(".")
            if not raw_date:
                continue
            try:
                d_day, d_month = map(int, raw_date.split("."))
                year = (
                    ref_now.year
                    if not (ref_now.month == 12 and d_month == 1)
                    else ref_now.year + 1
                )
                srv_date = datetime(year, d_month, d_day, 10, 0)

                if srv_date.date() >= ref_now.date():
                    info = defaults.copy()
                    info["has_real_data"] = True
                    weekday_name = _GERMAN_WEEKDAYS[srv_date.weekday()]
                    time_str = str(entry.get("time") or "10:00").strip()
                    info["date"] = (
                        f"{weekday_name}, {d_day:02d}.{d_month:02d}., {time_str} Uhr"
                    )
                    prediger = str(entry.get("prediger") or "").strip()
                    thema = str(entry.get("thema") or "").strip()
                    if prediger:
                        info["prediger"] = prediger
                    if thema:
                        info["thema"] = thema

                    has_kigo = bool(str(entry.get("icon1") or "").strip())
                    has_abendmahl = bool(str(entry.get("icon2") or "").strip())
                    info["has_kigo"] = has_kigo
                    info["has_abendmahl"] = has_abendmahl
                    info["is_familiengottesdienst"] = (
                        "familiengottesdienst" in thema.lower()
                        or "famgoteam" in prediger.lower()
                    )

                    specs = []
                    if has_kigo:
                        specs.append("Kindergottesdienst 🦊")
                    if has_abendmahl:
                        specs.append("Abendmahl 🍞")
                    if specs:
                        info["specials"] = " + ".join(specs)
                    return info
            except Exception:
                continue
    except Exception as exc:
        logger.warning(f"⚠️ Fehler beim Lesen von {path}: {exc}")
    return defaults
