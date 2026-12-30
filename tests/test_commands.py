import sys
import threading
import time

import pytest

from core.commands import (
    CancelledError,
    CancelToken,
    CommandError,
    ProcessRegistry,
    parse_ffmpeg_progress_line,
    run_command,
    run_command_streaming,
)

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


def test_parse_ffmpeg_progress_line():
    assert parse_ffmpeg_progress_line("out_time_us=10000000", 20.0) == pytest.approx(50.0)
    assert parse_ffmpeg_progress_line("out_time_ms=15000000", 20.0) == pytest.approx(75.0)
    assert parse_ffmpeg_progress_line("out_time=00:00:05.000000", 20.0) == pytest.approx(25.0)
    assert parse_ffmpeg_progress_line("progress=end", 20.0) == 100.0
    assert parse_ffmpeg_progress_line("frame=120", 20.0) is None
    assert parse_ffmpeg_progress_line("out_time_us=50000000", 20.0) == 100.0


def test_run_command_streaming_emits_lines_incrementally():
    out_lines = []
    err_lines = []
    res = run_command_streaming(
        [
            sys.executable,
            "-c",
            "import sys; print('line1', flush=True); print('err1', file=sys.stderr, flush=True); print('line2', flush=True)",
        ],
        on_stdout_line=out_lines.append,
        on_stderr_line=err_lines.append,
    )
    assert res.success
    assert out_lines == ["line1", "line2"]
    assert err_lines == ["err1"]
    assert "line1" in res.stdout
    assert "err1" in res.stderr


def test_cancel_token_cancels_only_its_own_run_id():
    import subprocess

    token_a = CancelToken(run_id="run-a")
    proc_b = subprocess.Popen(
        [sys.executable, "-c", "import time; print('b-ready', flush=True); time.sleep(30)"],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert proc_b.stdout.readline().strip() == "b-ready"
    ProcessRegistry.register(proc_b, run_id="run-b")

    def trigger_cancel():
        time.sleep(0.25)
        token_a.cancel()

    canceller = threading.Thread(target=trigger_cancel)
    canceller.start()

    try:
        with pytest.raises(CancelledError):
            run_command_streaming(
                [sys.executable, "-c", "import time; print('a-ready', flush=True); time.sleep(30)"],
                cancel_token=token_a,
            )
        # Process belonging to run-b must still be alive
        assert proc_b.poll() is None
    finally:
        canceller.join(timeout=2.0)
        ProcessRegistry.terminate_run("run-b", timeout=1.0)
        assert proc_b.poll() is not None


def test_command_error_truncates_huge_stderr():
    from core.commands import CommandError, CommandResult

    huge_stderr = ("A" * 10_000) + "\nFINAL_ROOT_CAUSE_LINE"
    err = CommandError(
        CommandResult(command=["ffmpeg", "-i", "x.mp4"], returncode=1, stdout="", stderr=huge_stderr)
    )
    msg = str(err)
    assert "FINAL_ROOT_CAUSE_LINE" in msg
    assert "truncated" in msg.lower()
    assert len(msg) < 4600
