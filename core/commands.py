#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

from core.time_utils import parse_time_to_seconds

# Standard Logger konfigurieren
logger = logging.getLogger(__name__)


class CancelledError(RuntimeError):
    """Raised when an operation is cooperatively cancelled via CancelToken."""


class CancelToken:
    """Thread-safe cooperative cancellation token scoped to a pipeline run_id."""

    def __init__(self, run_id: Optional[str] = None):
        self.run_id: str = str(run_id or uuid.uuid4().hex[:12])
        self._event = threading.Event()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self, *, terminate_processes: bool = True, timeout: float = 3.0) -> None:
        self._event.set()
        if terminate_processes:
            ProcessRegistry.terminate_run(self.run_id, timeout=timeout)

    def raise_if_cancelled(self, context: str = "") -> None:
        if self._event.is_set():
            detail = f" ({context})" if context else ""
            raise CancelledError(f"Run '{self.run_id}' cancelled{detail}")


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


_DEPRECATED_API_KEY_FLAGS = (
    ("gemini_api_key", "--gemini-api-key", "GEMINI_API_KEY"),
    ("openrouter_api_key", "--openrouter-api-key", "OPENROUTER_API_KEY"),
    ("openai_api_key", "--openai-api-key", "OPENAI_API_KEY"),
)


def warn_deprecated_api_key_flags(args, warn_fn: Optional[Callable[[str], None]] = None) -> List[str]:
    """Warn (without exposing secret values) when API keys are supplied via CLI flags."""
    emit = warn_fn or logger.warning
    flagged: List[str] = []
    for attr, flag, env_name in _DEPRECATED_API_KEY_FLAGS:
        if getattr(args, attr, None):
            flagged.append(flag)
            emit(
                f"CLI-Flag '{flag}' ist veraltet (deprecated) und in Prozesslisten sichtbar. "
                f"Bitte stattdessen Umgebungsvariable '{env_name}' oder '.env' verwenden."
            )
    return flagged


_MAX_ERROR_STDERR_CHARS = 4096


class CommandError(Exception):
    """Exception für fehlgeschlagene Kommandos."""
    def __init__(self, result: CommandResult):
        self.result = result
        safe_cmd = redact_command(result.command)
        stderr_text = result.stderr.strip()
        if len(stderr_text) > _MAX_ERROR_STDERR_CHARS:
            omitted = len(stderr_text) - _MAX_ERROR_STDERR_CHARS
            stderr_text = f"[... truncated {omitted} chars ...]\n{stderr_text[-_MAX_ERROR_STDERR_CHARS:]}"
        super().__init__(
            f"Command failed with exit code {result.returncode}: "
            f"{' '.join(shlex.quote(c) for c in safe_cmd)}\n"
            f"Stderr: {stderr_text}"
        )


class ProcessRegistry:
    """Trackt aktive Subprozesse (optional nach run_id) für sauberes Beenden."""

    _processes: Dict[subprocess.Popen, Optional[str]] = {}
    _lock = threading.Lock()

    @classmethod
    def register(cls, proc: subprocess.Popen, run_id: Optional[str] = None):
        with cls._lock:
            cls._processes[proc] = run_id

    @classmethod
    def unregister(cls, proc: subprocess.Popen):
        with cls._lock:
            cls._processes.pop(proc, None)

    @classmethod
    def _terminate_procs(cls, procs: List[subprocess.Popen], timeout: float = 3.0) -> None:
        if not procs:
            return

        logger.warning(f"Terminating {len(procs)} registered processes...")
        for proc in procs:
            try:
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

    @classmethod
    def terminate_run(cls, run_id: str, timeout: float = 3.0) -> None:
        """Terminate only subprocesses registered under ``run_id``."""
        with cls._lock:
            procs = [p for p, rid in cls._processes.items() if rid == run_id]
            for p in procs:
                cls._processes.pop(p, None)
        cls._terminate_procs(procs, timeout=timeout)

    @classmethod
    def terminate_all(cls, timeout: float = 3.0):
        with cls._lock:
            procs = list(cls._processes.keys())
            cls._processes.clear()
        cls._terminate_procs(procs, timeout=timeout)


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


def parse_ffmpeg_progress_line(line: str, total_duration_sec: float) -> Optional[float]:
    """Parse one FFmpeg ``-progress pipe:1`` line into a percentage [0.0, 100.0]."""
    if not line or total_duration_sec <= 0:
        return None
    stripped = line.strip()
    if "=" not in stripped:
        return None
    key, value = stripped.split("=", 1)
    key = key.strip()
    value = value.strip()

    if key == "progress" and value == "end":
        return 100.0
    if key in ("out_time_us", "out_time_ms"):
        try:
            sec = float(value) / 1_000_000.0
        except ValueError:
            return None
        return max(0.0, min(100.0, (sec / float(total_duration_sec)) * 100.0))
    if key == "out_time":
        if value.upper() == "N/A":
            return None
        sec = parse_time_to_seconds(value)
        return max(0.0, min(100.0, (sec / float(total_duration_sec)) * 100.0))
    return None


def _drain_stream(
    stream,
    collected: List[str],
    callback: Optional[Callable[[str], None]],
) -> None:
    if stream is None:
        return
    try:
        for raw_line in iter(stream.readline, ""):
            collected.append(raw_line)
            if callback is not None:
                try:
                    callback(raw_line.rstrip("\r\n"))
                except Exception as exc:
                    logger.debug(f"Stream callback error ignored: {exc}")
    finally:
        try:
            stream.close()
        except Exception:
            pass


def run_command_streaming(
    command: List[str],
    *,
    cwd: Optional[Union[str, os.PathLike]] = None,
    env: Optional[dict] = None,
    check: bool = True,
    timeout: Optional[float] = None,
    on_stdout_line: Optional[Callable[[str], None]] = None,
    on_stderr_line: Optional[Callable[[str], None]] = None,
    cancel_token: Optional[CancelToken] = None,
) -> CommandResult:
    """Execute a subprocess while streaming stdout/stderr lines live and honoring CancelToken."""
    if cancel_token is not None:
        cancel_token.raise_if_cancelled("before command start")

    str_cmd = [str(c) for c in command]
    cmd_str = " ".join(shlex.quote(c) for c in redact_command(str_cmd))
    logger.debug(f"Executing streaming command: {cmd_str}")

    full_env = _get_cuda_env(env)
    proc = subprocess.Popen(
        str_cmd,
        cwd=cwd,
        env=full_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    run_id = cancel_token.run_id if cancel_token is not None else None
    ProcessRegistry.register(proc, run_id=run_id)

    stdout_chunks: List[str] = []
    stderr_chunks: List[str] = []
    t_out = threading.Thread(
        target=_drain_stream,
        args=(proc.stdout, stdout_chunks, on_stdout_line),
        daemon=True,
    )
    t_err = threading.Thread(
        target=_drain_stream,
        args=(proc.stderr, stderr_chunks, on_stderr_line),
        daemon=True,
    )
    t_out.start()
    t_err.start()

    deadline = (time.monotonic() + float(timeout)) if timeout is not None else None
    timed_out = False
    cancelled = False

    try:
        while proc.poll() is None:
            if cancel_token is not None and cancel_token.is_cancelled:
                cancelled = True
                ProcessRegistry._terminate_procs([proc], timeout=2.0)
                break
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                ProcessRegistry._terminate_procs([proc], timeout=1.0)
                break
            time.sleep(0.05)
    finally:
        ProcessRegistry.unregister(proc)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    if cancelled or (cancel_token is not None and cancel_token.is_cancelled):
        raise CancelledError(f"Command cancelled: {cmd_str}")

    if timed_out:
        timeout_result = CommandResult(
            command=str_cmd,
            returncode=-1,
            stdout="".join(stdout_chunks),
            stderr=f"Command timed out after {timeout}s",
        )
        raise CommandError(timeout_result)

    result = CommandResult(
        command=str_cmd,
        returncode=proc.returncode if proc.returncode is not None else -1,
        stdout="".join(stdout_chunks),
        stderr="".join(stderr_chunks),
    )
    if check and not result.success:
        raise CommandError(result)
    return result
