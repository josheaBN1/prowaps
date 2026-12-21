"""cpptraj invocation and output parsing."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

from .errors import CpptrajError
from .executor import CommandResult, Executor, LocalExecutor
from .paths import PathLike, resolve_path

log = logging.getLogger(__name__)


def cpptraj_file(path: PathLike, cwd: PathLike | None) -> str:
    """Use a whitespace-free relative path when cpptraj would split the absolute path."""
    absolute = str(path)
    if cwd is not None and any(character.isspace() for character in absolute):
        try:
            relative = os.path.relpath(path, cwd)
        except ValueError:  # different Windows drives
            return absolute
        if not any(character.isspace() for character in relative):
            return relative
    return absolute


def cpptraj_path(path: PathLike, *, cwd: PathLike | None = None) -> str:
    """Render a path safely for a cpptraj input script.

    Use forward slashes on Windows and quote paths for script readers.
    When available, a whitespace-free path relative to the working directory
    avoids cpptraj splitting a quoted path at a space.
    """
    text = cpptraj_file(path, cwd).replace("\\", "/")
    if "\n" in text or "\r" in text:
        raise ValueError("cpptraj paths cannot contain newlines")
    return '"' + text.replace('"', '\\"') + '"'


def run_cpptraj(
    script: PathLike,
    *,
    cwd: PathLike | None = None,
    executor: Executor | None = None,
) -> CommandResult:
    """Run ``cpptraj -i script``, raising :class:`CpptrajError` on failure.

    cpptraj has a habit of exiting 0 while printing ``Error:`` lines, so we
    inspect stdout as well as the return code.
    """
    executor = executor or LocalExecutor()
    script = resolve_path(script, kind="cpptraj script")

    try:
        result = executor.run(["cpptraj", "-i", cpptraj_file(script, cwd or Path.cwd())], cwd=cwd, check=True)
    except CpptrajError:
        raise
    except Exception as exc:  # normalise ExternalToolError -> CpptrajError
        argv = getattr(exc, "argv", ["cpptraj", "-i", str(script)])
        raise CpptrajError(
            "cpptraj",
            argv,
            getattr(exc, "returncode", 1),
            getattr(exc, "stdout", ""),
            getattr(exc, "stderr", str(exc)),
        ) from exc

    if "Error:" in result.stdout or "Error:" in result.stderr:
        raise CpptrajError("cpptraj", result.argv, result.returncode, result.stdout, result.stderr)
    return result


def read_dat(path: PathLike) -> pd.DataFrame:
    """Read a cpptraj ``.dat`` file into a DataFrame.

    Normalises the leading ``#`` off the first column name so callers can rely
    on ``df["Frame"]`` rather than the awkward ``df["#Frame"]``.
    """
    path = resolve_path(path, kind="cpptraj data file")
    header = path.open("r", encoding="utf-8").readline()
    # Experiment-level tables are tab-delimited specifically so human-facing
    # headings such as ``Time (ns)`` remain one column. Raw cpptraj output is
    # whitespace-aligned and continues to use the general parser.
    df = (
        pd.read_csv(path, sep="\t")
        if "\t" in header
        else pd.read_csv(path, sep=r"\s+", engine="python")
    )
    df.columns = [c.lstrip("#") for c in df.columns]
    return df
