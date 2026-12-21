"""One template mechanism, one delimiter style.

Replaces the four incompatible schemes previously in use (``__TOPO_PATH__``,
``--TOPOPATH--``, ``_REFPATH_``, and bare words like ``NAME`` / ``NC.NC``).
Bare-word substitution was the dangerous one: ``NAME`` matches inside any word.

Templates use :class:`string.Template` syntax (``$top``, ``${top}``) and are
rendered with ``substitute``, **not** ``safe_substitute`` -- a missing
placeholder is a bug and should raise, not silently produce a broken script.

Templates ship *inside the package* and are located with ``importlib.resources``.
This is what deletes every hardcoded ``/external/...`` default
from the function signatures.
"""

from __future__ import annotations

import importlib.resources as resources
from pathlib import Path
from string import Template

from .errors import TemplateError

_AMBER_BASE = ("MD_protocols", "AMBER")


def _template_parts(name: str) -> tuple[str, ...]:
    if name == "tleap.in":
        return (*_AMBER_BASE, "build", name)
    if name in {"min.in", "heat.in"}:
        return (*_AMBER_BASE, "build_examples", name)
    if name.startswith("preprod_") and len(name.split("_")) == 4:
        return (*_AMBER_BASE, "preproduction", name.split("_")[1], name)
    return ("cpptraj_templates", name)


def read_template(name: str) -> str:
    try:
        return resources.files("prowaps").joinpath(*_template_parts(name)).read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise TemplateError(f"no such packaged template: {name}") from exc


def render(template_text: str, /, **fields) -> str:
    """Substitute $placeholders; raise on any left unfilled."""
    try:
        return Template(template_text).substitute(**fields)
    except KeyError as exc:
        raise TemplateError(f"template placeholder {exc.args[0]!r} was not supplied") from exc
    except ValueError as exc:
        raise TemplateError(f"malformed template: {exc}") from exc


def render_to_file(name: str, dest, /, **fields) -> Path:
    """Render packaged template `name` into `dest` and return `dest`.

    The rendered script is kept on disk deliberately: it is the provenance
    record for the run that used it.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(render(read_template(name), **fields), encoding="utf-8")
    return dest
