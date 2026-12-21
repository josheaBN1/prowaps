"""Exception hierarchy.

Rule for the whole library: failures raise; they never return sentinels.
"""

from __future__ import annotations


class ProwapsError(Exception):
    """Base class for every error raised by prowaps."""


class ExternalToolError(ProwapsError):
    """An external binary (cpptraj, tleap, pmemd, ...) failed."""

    def __init__(self, tool: str, argv: list[str], returncode: int, stdout: str, stderr: str):
        self.tool = tool
        self.argv = argv
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        super().__init__(
            f"{tool} failed (exit {returncode})\n"
            f"  command: {' '.join(str(a) for a in argv)}\n"
            f"  stderr:  {stderr.strip()[:2000]}\n"
            f"  stdout:  {stdout.strip()[-2000:]}"
        )


class CpptrajError(ExternalToolError):
    """cpptraj failed, or emitted an Error: line while still exiting 0."""


class TemplateError(ProwapsError):
    """A template is missing, or a placeholder was left unfilled."""


class LayoutError(ProwapsError):
    """The on-disk experiment layout is missing something it should have."""


class PlotError(ProwapsError):
    """A plot specification is unbuildable, or a .plotdata file is unreadable."""


class PdbFormatError(ProwapsError):
    """A PDB line is not the record type the caller required.

    Only raised when a caller explicitly asked for strictness. The default
    for :func:`prowaps.pdbtools.pdb_edit_line` and
    :func:`prowaps.pdbtools.pdb_extract_info` is to warn and pass the line
    through untouched, because looping over a whole PDB and meeting a
    ``REMARK`` is ordinary, not a failure.
    """
