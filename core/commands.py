#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import subprocess
import shlex
import shutil
import sys
import os
import signal
import threading
import time
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Union
import logging

# Standard Logger konfigurieren
logger = logging.getLogger(__name__)


@dataclass
class CommandResult:
    """Hält das Ergebnis eines ausgeführten Shell-Kommandos."""
    command: List[str]
    returncode: int
    stdout: str
    stderr: str

    @property
    def success(self) -> bool:
        return self.returncode == 0


_SENSITIVE_CLI_FLAGS = {
    "--gemini-api-key",
    "--openrouter-api-key",
    "--openai-api-key",
    "--api-key",
    "--token",
}


def redact_command(command: List[str]) -> List[str]:
    """Return a copy of command with API key / secret flag values masked."""
    redacted: List[str] = []
    mask_next = False
    for raw_arg in command:
        arg = str(raw_arg)
        if mask_next:
            redacted.append("***REDACTED***")
            mask_next = False
            continue
        lower = arg.lower()
        if lower in _SENSITIVE_CLI_FLAGS:
            redacted.append(arg)
            mask_next = True
            continue
        matched_prefix = next(
            (flag for flag in _SENSITIVE_CLI_FLAGS if lower.startswith(f"{flag}=")),
            None,
        )
        if matched_prefix:
            flag_name = arg.split("=", 1)[0]
            redacted.append(f"{flag_name}=***REDACTED***")
            continue
        redacted.append(arg)
    return redacted


class CommandError(Exception):
    """Exception für fehlgeschlagene Kommandos."""
    def __init__(self, result: CommandResult):
        self.result = result
        safe_cmd = redact_command(result.command)
        super().__init__(
            f"Command failed with exit code {result.returncode}: "
            f"{' '.join(shlex.quote(c) for c in safe_cmd)}\n"
            f"Stderr: {result.stderr.strip()}"
        )


class ProcessRegistry:
    """Trackt aktive Subprozesse für sauberes Beenden."""
    _processes = set()
    _lock = threading.Lock()

    @classmethod
    def register(cls, proc: subprocess.Popen):
        with cls._lock:
            cls._processes.add(proc)

    @classmethod
    def unregister(cls, proc: subprocess.Popen):
        with cls._lock:
            cls._processes.discard(proc)

    @classmethod
    def terminate_all(cls, timeout: float = 3.0):
        with cls._lock:
            procs = list(cls._processes)
            cls._processes.clear()

        if not procs:
            return

        logger.warning(f"Terminating {len(procs)} registered processes...")
        for proc in procs:
            try:
                # Versuche die ganze Prozessgruppe zu beenden
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass

        deadline = time.monotonic() + max(0.0, float(timeout))
        for proc in procs:
            if proc.poll() is not None:
                continue
            remaining = max(0.0, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            except Exception:
                pass


def resolve_venv_binary(binary_name: str) -> str:
    """Resolve a CLI binary inside the active Python environment's bin dir first."""
    venv_candidate = Path(sys.executable).parent / binary_name
    if venv_candidate.exists():
        return str(venv_candidate)
    found = shutil.which(binary_name)
    return found or binary_name


def _get_cuda_env(base_env: Optional[dict] = None) -> dict:
    """
    Erstellt ein Environment mit erweiterten LD_LIBRARY_PATH für NVIDIA Bibliotheken im venv.
    """
    env = (base_env or os.environ).copy()
    
    # Pfad zum aktuellen venv finden
    venv_path = os.environ.get("VIRTUAL_ENV")
    if not venv_path:
        # Fallback: Versuche relativ zum Script-Pfad
        script_dir = Path(__file__).parent.parent
        venv_path = str(script_dir / ".venv")
    
    if os.path.exists(venv_path):
        # Alle nvidia/*/lib Verzeichnisse finden
        lib_paths = []
        site_packages = Path(venv_path) / "lib"
        if site_packages.exists():
            # Suche nach nvidia und triton lib Verzeichnissen
            for p in site_packages.glob("python*/site-packages/nvidia/*/lib"):
                lib_paths.append(str(p))
            for p in site_packages.glob("python*/site-packages/triton/backends/nvidia/lib"):
                lib_paths.append(str(p))
        
        if lib_paths:
            existing_ld_path = env.get("LD_LIBRARY_PATH", "")
            new_ld_path = ":".join(lib_paths)
            if existing_ld_path:
                new_ld_path = f"{new_ld_path}:{existing_ld_path}"
            env["LD_LIBRARY_PATH"] = new_ld_path
            logger.debug(f"Extended LD_LIBRARY_PATH with {len(lib_paths)} NVIDIA paths")
            
    return env


def run_command(
    command: List[str],
    cwd: Optional[Union[str, os.PathLike]] = None,
    env: Optional[dict] = None,
    check: bool = True,
    capture_output: bool = True,
    text: bool = True,
    timeout: Optional[float] = None,
) -> CommandResult:
    """
    Führt ein Shell-Kommando sicher aus und registriert es in der ProcessRegistry.
    Inkludiert automatisch CUDA-Bibliothekspfade aus dem venv.
    """
    cmd_str = " ".join(shlex.quote(c) for c in redact_command([str(c) for c in command]))
    logger.debug(f"Executing command: {cmd_str}")

    # Automatische CUDA Environment-Anpassung
    full_env = _get_cuda_env(env)

    try:
        # Wir nutzen Popen statt run, um den Prozess während der Ausführung tracken zu können
        proc = subprocess.Popen(
            [str(c) for c in command],
            cwd=cwd,
            env=full_env,
            stdout=subprocess.PIPE if capture_output else None,
            stderr=subprocess.PIPE if capture_output else None,
            text=text,
            start_new_session=True # Prozessgruppe trennen für besseres Signal-Handling
        )
        
        ProcessRegistry.register(proc)
        
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                proc.communicate()
            except Exception:
                pass
            timeout_result = CommandResult(
                command=[str(c) for c in command],
                returncode=-1,
                stdout="",
                stderr=f"Command timed out after {timeout}s",
            )
            raise CommandError(timeout_result)
        finally:
            ProcessRegistry.unregister(proc)

        result = CommandResult(
            command=[str(c) for c in command],
            returncode=proc.returncode,
            stdout=stdout if capture_output else "",
            stderr=stderr if capture_output else ""
        )

        if check and not result.success:
            raise CommandError(result)

        return result

    except Exception as e:
        if isinstance(e, CommandError):
            raise e
        
        # Für andere Fehler (z.B. Datei nicht gefunden)
        logger.error(f"Failed to execute command '{cmd_str}': {e}")
        raise
