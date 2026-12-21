from __future__ import annotations

import logging
import signal

import pytest

import prowaps.core.executor as executor_module
from prowaps.core import CommandResult, LocalExecutor, ValidationExecutor


class RecordingExecutor:
    def __init__(self, *, failure: Exception | None = None) -> None:
        self.calls = []
        self.failure = failure

    def run(self, argv, *, cwd=None, check=True):
        self.calls.append((list(argv), cwd, check))
        if self.failure is not None:
            raise self.failure
        return CommandResult([str(value) for value in argv], 0, "", "")


class InterruptedProcess:
    pid = 4242
    returncode = -signal.SIGTERM

    def __init__(self) -> None:
        self.communications = 0

    def communicate(self):
        self.communications += 1
        if self.communications == 1:
            raise KeyboardInterrupt
        return "", ""

    def poll(self):
        return None

    def wait(self, timeout=None):
        return self.returncode


class VanishingStubbornProcess(InterruptedProcess):
    def wait(self, timeout=None):
        raise executor_module.subprocess.TimeoutExpired("amber", timeout)


class WindowsProcess:
    pid = 6161

    def __init__(self, *, stubborn: bool = False):
        self.stubborn = stubborn
        self.signals = []
        self.returncode = None

    def poll(self):
        return self.returncode

    def send_signal(self, value):
        self.signals.append(value)

    def wait(self, timeout=None):
        if self.stubborn:
            raise executor_module.subprocess.TimeoutExpired("amber", timeout)
        self.returncode = 0
        return 0


def test_local_executor_terminates_the_subprocess_group_on_interrupt(monkeypatch):
    process = InterruptedProcess()
    signals = []
    monkeypatch.setattr(executor_module.os, "name", "posix")
    monkeypatch.setattr(executor_module.shutil, "which", lambda _tool: "/bin/tool")
    monkeypatch.setattr(executor_module.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(
        executor_module.os,
        "killpg",
        lambda process_group, sent_signal: signals.append((process_group, sent_signal)),
        raising=False,
    )

    with pytest.raises(KeyboardInterrupt):
        LocalExecutor().run(["amber"])

    assert signals == [(process.pid, signal.SIGTERM)]
    assert process.communications == 2


def test_terminate_preserves_the_interrupt_if_process_vanishes_before_sigkill(
    monkeypatch,
):
    process = VanishingStubbornProcess()
    signals = []
    monkeypatch.setattr(executor_module.os, "name", "posix")
    monkeypatch.setattr(executor_module.signal, "SIGKILL", 9, raising=False)

    def kill_process_group(process_group, sent_signal):
        signals.append((process_group, sent_signal))
        if sent_signal == executor_module.signal.SIGKILL:
            raise ProcessLookupError

    monkeypatch.setattr(executor_module.os, "killpg", kill_process_group, raising=False)
    LocalExecutor._terminate(process)

    assert signals == [
        (process.pid, signal.SIGTERM),
        (process.pid, executor_module.signal.SIGKILL),
    ]


def test_validation_executor_caches_only_validation_commands():
    delegate = RecordingExecutor()
    executor = ValidationExecutor(delegate)

    validation = ["cpptraj", "-p", "system.prmtop", "-ms", "@CA"]
    analysis = ["cpptraj", "-i", "rmsd.in"]
    executor.run(validation)
    executor.run(validation)
    executor.run(analysis)
    executor.run(analysis)

    assert [call[0] for call in delegate.calls] == [validation, analysis, analysis]


def test_validation_executor_caches_failures():
    delegate = RecordingExecutor(failure=RuntimeError("bad validation"))
    executor = ValidationExecutor(delegate)
    validation = ["cpptraj", "-p", "system.prmtop", "-ms", "@CA"]

    with pytest.raises(RuntimeError, match="bad validation"):
        executor.run(validation)
    with pytest.raises(RuntimeError, match="bad validation"):
        executor.run(validation)

    assert len(delegate.calls) == 1


def test_local_executor_hides_successful_cpptraj_validation_logs(monkeypatch, caplog):
    class CompletedProcess:
        returncode = 0

        def communicate(self):
            return "", ""

    monkeypatch.setattr(executor_module.shutil, "which", lambda _tool: "/bin/tool")
    monkeypatch.setattr(
        executor_module.subprocess,
        "Popen",
        lambda *args, **kwargs: CompletedProcess(),
    )
    caplog.set_level(logging.INFO, logger="prowaps.core.executor")

    LocalExecutor().run(["cpptraj", "-p", "system.prmtop", "-ms", "@CA"])
    assert "run: cpptraj" not in caplog.text

    LocalExecutor().run(["cpptraj", "-i", "rmsd.in"])
    assert "run: cpptraj -i rmsd.in" in caplog.text


def test_local_executor_reports_failed_cpptraj_validation(monkeypatch, caplog):
    class FailedProcess:
        returncode = 1

        def communicate(self):
            return "", "sele rejected"

    monkeypatch.setattr(executor_module.shutil, "which", lambda _tool: "/bin/tool")
    monkeypatch.setattr(
        executor_module.subprocess,
        "Popen",
        lambda *args, **kwargs: FailedProcess(),
    )
    caplog.set_level(logging.INFO, logger="prowaps.core.executor")

    with pytest.raises(executor_module.ExternalToolError, match="sele rejected"):
        LocalExecutor().run(["cpptraj", "-p", "system.prmtop", "-ms", "@CA"])
    assert "validation failed: cpptraj -p system.prmtop -ms @CA" in caplog.text


def test_local_executor_uses_a_windows_process_group(monkeypatch):
    class CompletedProcess:
        returncode = 0

        def communicate(self):
            return "", ""

    captured = {}
    monkeypatch.setattr(executor_module.os, "name", "nt")
    monkeypatch.setattr(executor_module.shutil, "which", lambda _tool: "C:/tools/cpptraj.exe")
    monkeypatch.setattr(executor_module.subprocess, "CREATE_NEW_PROCESS_GROUP", 512, raising=False)
    monkeypatch.setattr(
        executor_module.subprocess,
        "Popen",
        lambda *args, **kwargs: captured.update(kwargs) or CompletedProcess(),
    )

    LocalExecutor().run(["cpptraj", "-i", "analysis.in"])

    assert captured["creationflags"] == 512
    assert "start_new_session" not in captured


def test_windows_interrupt_uses_ctrl_break_then_taskkill(monkeypatch):
    process = WindowsProcess(stubborn=True)
    calls = []
    monkeypatch.setattr(executor_module.os, "name", "nt")
    monkeypatch.setattr(executor_module.signal, "CTRL_BREAK_EVENT", 1, raising=False)
    monkeypatch.setattr(
        executor_module.subprocess,
        "run",
        lambda argv, **kwargs: calls.append((argv, kwargs)),
    )

    LocalExecutor._terminate(process)

    assert process.signals == [1]
    assert calls[0][0] == ["taskkill", "/PID", "6161", "/T", "/F"]
