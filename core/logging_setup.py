#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Central logging setup bridging Python stdlib logging into loguru."""

import inspect
import logging
import sys
from pathlib import Path
from typing import Optional

from loguru import logger

CONSOLE_LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
    "<level>{message}</level>"
)

FILE_LOG_FORMAT = "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}"


class _InterceptHandler(logging.Handler):
    """Forward standard-library logging records into loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame = inspect.currentframe()
        depth = 2
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )


def install_stdlib_bridge(level: int = logging.NOTSET) -> None:
    """Route stdlib logging handlers (core.commands, domains.video.hardware, etc.) into loguru."""
    root = logging.getLogger()
    root.handlers = [_InterceptHandler()]
    root.setLevel(level)


def attach_file_log_sink(log_file: Path, level: str = "INFO") -> int:
    """Attach a per-run or per-video UTF-8 loguru file sink and return its sink ID."""
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    return logger.add(
        path,
        level=level,
        format=FILE_LOG_FORMAT,
        encoding="utf-8",
        rotation="50 MB",
        retention="10 days",
    )


def setup_logging(
    *,
    verbose: bool = False,
    log_file: Optional[Path] = None,
    intercept_stdlib: bool = True,
) -> Optional[int]:
    """Configure loguru stderr logging, optional file sink, and stdlib interception."""
    logger.remove()
    level = "DEBUG" if verbose else "INFO"
    logger.add(sys.stderr, level=level, format=CONSOLE_LOG_FORMAT)

    if intercept_stdlib:
        install_stdlib_bridge(logging.DEBUG if verbose else logging.INFO)

    if log_file is not None:
        return attach_file_log_sink(log_file, level=level)
    return None
