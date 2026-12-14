import pytest
import sys
from core.commands import run_command, CommandError, CommandResult

def test_run_command_success():
    # Nutze 'python -c print(1)' als einfachen plattformübergreifenden Befehl
    result = run_command([sys.executable, "-c", "print('hello')"])
    assert result.success
    assert result.returncode == 0
    assert result.stdout.strip() == "hello"

def test_run_command_failure_check_true():
    with pytest.raises(CommandError) as excinfo:
        run_command([sys.executable, "-c", "import sys; sys.exit(1)"], check=True)
    
    assert excinfo.value.result.returncode == 1
    assert "Command failed with exit code 1" in str(excinfo.value)

def test_run_command_failure_check_false():
    result = run_command([sys.executable, "-c", "import sys; sys.exit(1)"], check=False)
    assert not result.success
    assert result.returncode == 1

def test_run_command_capture_output_false():
    result = run_command([sys.executable, "-c", "print('hello')"], capture_output=False)
    assert result.success
    assert result.stdout == ""
    assert result.stderr == ""


def test_process_registry_escalates_sigterm_to_sigkill_and_reaps():
    import subprocess
    import time
    from core.commands import ProcessRegistry

    # Subprozess ignoriert SIGTERM explizit und muss per SIGKILL beendet werden
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(30)",
        ],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert proc.stdout.readline().strip() == "ready"
    ProcessRegistry.register(proc)

    t0 = time.monotonic()
    ProcessRegistry.terminate_all(timeout=0.3)
    elapsed = time.monotonic() - t0

    assert proc.poll() is not None
    assert elapsed < 3.0


def test_process_registry_thread_safe_register_unregister():
    import threading
    from unittest.mock import MagicMock
    from core.commands import ProcessRegistry

    errors = []

    def worker(idx: int):
        try:
            for j in range(50):
                p = MagicMock()
                p.pid = idx * 1000 + j
                ProcessRegistry.register(p)
                ProcessRegistry.unregister(p)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
