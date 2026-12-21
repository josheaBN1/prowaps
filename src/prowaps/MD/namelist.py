"""AMBER namelist input shared by the protocol editor and runner."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Mapping

_TOKEN = re.compile(
    r"""'(?:(?:'')|[^'])*'|"(?:(?:"")|[^"])*"|![^\n]*|[&/]"""
)
_KEY = re.compile(r"([A-Za-z][A-Za-z_0-9]*(?:\(\d+(?:,\d+)*\))?)\s*=")
_RUNTIME = re.compile(r"\$(?:[A-Za-z_]\w*|\{[A-Za-z_]\w*\})")
_INT = re.compile(r"[+-]?\d+")


@dataclass(frozen=True)
class Placeholder:
    """A value substituted when a saved input runs."""

    name: str
    quote: str = ""


def amber_value(value: Any, *, template: bool = False) -> str:
    if isinstance(value, Placeholder):
        token = "${" + value.name + "}"
        return f"{value.quote}{token}{value.quote}"
    if isinstance(value, bool):
        return ".true." if value else ".false."
    if isinstance(value, (list, tuple)):
        return ", ".join(amber_value(item, template=template) for item in value)
    if isinstance(value, str):
        text = value.replace("'", "''")
        return "'" + (text.replace("$", "$$") if template else text) + "'"
    if isinstance(value, (int, float)) and math.isfinite(value):
        return str(value)
    raise ValueError(f"Invalid AMBER value {value!r}")


def write_namelist(name: str, values: Mapping[str, Any], *, template: bool = False) -> str:
    lines = [f" &{name}"]
    for key, value in values.items():
        if not _KEY.fullmatch(f"{key}="):
            raise ValueError(f"Invalid AMBER namelist key {key!r}")
        lines.append(f"  {key}={amber_value(value, template=template)},")
    return "\n".join([*lines, " /", ""])


def _unquoted_value(text: str) -> Any:
    if _RUNTIME.fullmatch(text):
        return Placeholder(text[1:].strip("{}"))
    logical = {".true.": True, ".false.": False, ".t.": True, ".f.": False}
    if text.casefold() in logical:
        return logical[text.casefold()]
    if _INT.fullmatch(text):
        return int(text)
    try:
        value = float(re.sub("[dD]", "e", text))
    except ValueError as exc:
        raise ValueError(f"Invalid AMBER namelist value {text!r}") from exc
    if not math.isfinite(value):
        raise ValueError("AMBER numeric values must be finite")
    return value


def parse_amber_value(text: str, *, allow_placeholder: bool = True) -> Any:
    """Parse the scalar and list constants used by saved AMBER inputs."""
    pieces = []
    start = 0
    for token in re.finditer(r"""'(?:''|[^'])*'|"(?:""|[^"])*"|,""", text):
        if token[0] == ",":
            pieces.append(text[start:token.start()].strip())
            start = token.end()
    pieces.append(text[start:].strip())
    values = []
    for piece in pieces:
        if not piece:
            raise ValueError("Enter an AMBER value")
        if piece.startswith(("'", '"')) and piece.endswith(piece[0]):
            value = piece[1:-1].replace(piece[0] * 2, piece[0])
            if allow_placeholder and _RUNTIME.fullmatch(value):
                value = Placeholder(value[1:].strip("{}"), quote=piece[0])
            elif allow_placeholder:
                value = value.replace("$$", "$")
        else:
            value = _unquoted_value(piece)
            if not allow_placeholder and isinstance(value, Placeholder):
                raise ValueError("Enter a literal AMBER value")
        values.append(value)
    return values[0] if len(values) == 1 else values


def _assignments(body: str) -> dict[str, Any]:
    masked = _TOKEN.sub(lambda match: " " * len(match[0]), body)
    keys = list(_KEY.finditer(masked))
    if not keys and body.strip():
        raise ValueError("AMBER namelist has no assignments")
    values = {}
    for index, key in enumerate(keys):
        stop = keys[index + 1].start() if index + 1 < len(keys) else len(body)
        source = body[key.end():stop].strip().rstrip(",").strip()
        if key[1].lower() in values:
            raise ValueError(f"Duplicate AMBER field {key[1]}")
        values[key[1].lower()] = parse_amber_value(source)
    return values


def read_mdin(text: str) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    """Read one &cntrl and an optional list of &wt blocks."""
    title_line, _, remaining = text.partition("\n")
    start = re.search(r"(?im)^\s*&cntrl\b", remaining)
    if start is None:
        raise ValueError("AMBER input is missing &cntrl")
    title = ("\n".join((title_line, remaining[:start.start()]))).strip()
    source = _TOKEN.sub(lambda match: " " * len(match[0]) if match[0][0] == "!" else match[0], remaining[start.start():])
    position = 0
    blocks = []
    for heading in ("cntrl", *("wt" for _ in range(source.lower().count("&wt")))):
        header = re.match(rf"\s*&{heading}\b", source[position:], re.I)
        if header is None:
            raise ValueError(f"Expected &{heading} in AMBER input")
        body_start = position + header.end()
        for token in _TOKEN.finditer(source, body_start):
            if token[0] == "/":
                blocks.append(_assignments(source[body_start:token.start()]))
                position = token.end()
                break
            if token[0] == "&":
                raise ValueError(f"Missing closing slash in &{heading}")
        else:
            raise ValueError(f"Missing closing slash in &{heading}")
    if source[position:].strip():
        raise ValueError("Unsupported AMBER input after namelist")
    return title, blocks[0], blocks[1:]
