"""How external commands get run.

Every subprocess call in prowaps goes through an :class:`Executor`. This is a
seam, not ceremony:

* It removes the scattered ``subprocess.run`` calls (each with slightly
  different error handling) in favour of one code path that always raises on
  failure.
* It makes the whole library testable without AmberTools installed -- see
  :class:`prowaps.testing.FakeExecutor`.
* It gives you one place to add SLURM submission, container wrapping, or
  logging later, without touching a single metric function.

Note there is **no** ``cwd`` mutation of the parent process. ``cwd`` is passed
to the child only.
"""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
from dataclasses import dataclass, field
from typing import Protocol, Sequence

from .errors import ExternalToolError
from .paths import PathLike

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CommandResult:
    argv: list[str]
    returncode: int
    stdout: str
    stderr: str


class Executor(Protocol):
    """Anything that can run an external command."""

    def run(
        self,
        argv: Sequence[PathLike],
        *,
        cwd: PathLike | None = None,
        check: bool = True,
    ) -> CommandResult:
        ...


def _is_validation_command(argv: Sequence[str]) -> bool:
    """Return whether *argv* is a read-only cpptraj validation probe.

    Analysis scripts are invoked with ``cpptraj -i`` and must remain visible
    in normal workflow logs.  The other cpptraj forms used by prowaps (sele
    selection and trajectory frame inspection) are preflight probes; they are
    deliberately quiet unless they fail.
    """
    return bool(argv) and argv[0] == "cpptraj" and "-i" not in argv


@dataclass
class ValidationExecutor:
    """Cache read-only cpptraj validation commands for one operation.

    Experiment analyses preflight every selected Simulation and then call a
    raw metric which defensively validates its inputs too.  This adapter keeps
    those two layers independent while ensuring a validation command is
    delegated only once during one analysis operation.  Failed probes are
    cached as well, so an aggregate preflight cannot repeatedly execute the
    same failing command for simulations sharing a topology.
    """

    delegate: Executor
    _cache: dict[tuple[tuple[str, ...], str | None, bool], CommandResult | Exception] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    def run(
        self,
        argv: Sequence[PathLike],
        *,
        cwd: PathLike | None = None,
        check: bool = True,
    ) -> CommandResult:
        argv_str = tuple(str(value) for value in argv)
        if not _is_validation_command(argv_str):
            return self.delegate.run(argv, cwd=cwd, check=check)

        key = (argv_str, None if cwd is None else str(cwd), check)
        cached = self._cache.get(key)
        if isinstance(cached, Exception):
            raise cached
        if cached is not None:
            return cached

        try:
            result = self.delegate.run(argv, cwd=cwd, check=check)
        except Exception as error:
            self._cache[key] = error
            raise
        self._cache[key] = result
        return result


class LocalExecutor:
    """Runs commands as subprocesses on this machine."""

    def run(
        self,
        argv: Sequence[PathLike],
        *,
        cwd: PathLike | None = None,
        check: bool = True,
    ) -> CommandResult:
        argv_str = [str(a) for a in argv]
        tool = argv_str[0]

        if shutil.which(tool) is None:
            raise ExternalToolError(
                tool,
                argv_str,
                127,
                "",
                f"{tool!r} not found on PATH. Activate the environment that provides it.",
            )

        visible = not _is_validation_command(argv_str)
        if visible:
            log.info("run: %s (cwd=%s)", " ".join(argv_str), cwd)
        process_group_kw = _process_group_kwargs()
        proc = subprocess.Popen(
            argv_str,
            cwd=str(cwd) if cwd is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **process_group_kw,
        )
        try:
            stdout, stderr = proc.communicate()
        except KeyboardInterrupt:
            self._terminate(proc)
            proc.communicate()
            raise
        result = CommandResult(argv_str, proc.returncode, stdout, stderr)
        if check and proc.returncode != 0:
            if not visible:
                log.error(
                    "validation failed: %s (cwd=%s; exit=%s)",
                    " ".join(argv_str),
                    cwd,
                    proc.returncode,
                )
            raise ExternalToolError(tool, argv_str, proc.returncode, stdout, stderr)
        return result

    @staticmethod
    def _terminate(proc: subprocess.Popen[str]) -> None:
        if proc.poll() is not None:
            return
        if os.name == "nt":
            _terminate_windows(proc)
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        except ProcessLookupError:
            pass


def _process_group_kwargs() -> dict[str, int | bool]:
    """Return the platform-specific ``Popen`` options for child cleanup."""
    if os.name == "nt":
        # ``start_new_session`` is POSIX-only.  A Windows process group lets
        # Ctrl-Break reach the command and its console children on interrupt.
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)}
    return {"start_new_session": True}


def _terminate_windows(proc: subprocess.Popen[str]) -> None:
    """Gracefully interrupt a Windows child group, then stop its process tree."""
    try:
        proc.send_signal(signal.CTRL_BREAK_EVENT)
    except (AttributeError, OSError, ValueError):
        # Some non-console programs cannot receive Ctrl-Break.  ``taskkill``
        # below still removes their descendants if the process does not exit.
        pass
    try:
        proc.wait(timeout=5)
        return
    except subprocess.TimeoutExpired:
        pass

    try:
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        # ``taskkill`` is part of supported Windows installations.  Keep a
        # last-resort fallback for constrained Windows-like environments.
        try:
            proc.kill()
        except ProcessLookupError:
            pass
