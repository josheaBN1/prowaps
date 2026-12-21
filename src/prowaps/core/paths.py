"""The single path contract for the whole library.

Every public function accepts ``str | Path`` at its boundary, converts **once**
via :func:`resolve_path`, and uses ``Path`` internally thereafter. Nothing in
this library ever calls ``os.chdir``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

PathLike = Union[str, Path]


def resolve_path(path: PathLike, *, must_exist: bool = True, kind: str = "path") -> Path:
    """Normalise ``path`` to an absolute :class:`Path`.

    Unlike the old ``resolve()`` helper, a missing path raises immediately
    rather than returning ``None`` and travelling downstream as bad data.

    :param path: Path to normalise.
    :param must_exist: Raise :class:`FileNotFoundError` if the path is absent.
    :param kind: Noun used in the error message, e.g. ``"topology"``.
    """
    p = Path(path).expanduser()
    if must_exist:
        if not p.exists():
            raise FileNotFoundError(f"{kind} does not exist: {p}")
        return p.resolve()
    # Resolve without requiring existence (parent must be creatable).
    return p.resolve()


def ensure_dir(path: PathLike) -> Path:
    """Create ``path`` (and parents) if needed and return it resolved."""
    p = Path(path).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p
