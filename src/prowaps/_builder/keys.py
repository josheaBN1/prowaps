"""One key vocabulary, two very different sources.

A terminal delivers escape sequences (``ESC [ A``); a browser delivers names
(``"ArrowUp"``). Both normalise to a :class:`KeyEvent` here so the state
machine never learns which it is talking to.

``Esc`` is the interface's universal Back, and in a terminal it is also the
first byte of every arrow key. :func:`from_bytes` therefore only reports a
bare ``ESC`` when the caller has already established that nothing followed it
-- see :mod:`prowaps._builder.term` for the timeout that decides. Browsers have
no such ambiguity.

Everything is reachable from 7-bit ASCII. Modifier-arrows are not portable
(``Shift-Up`` needs ``modifyOtherKeys``, and tmux and screen mangle it), so
they are never the only way to do anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Key(str, Enum):
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"
    ENTER = "enter"
    ESCAPE = "escape"
    BACKSPACE = "backspace"
    TAB = "tab"
    SHIFT_TAB = "shift_tab"
    SPACE = "space"
    CHAR = "char"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class KeyEvent:
    key: Key
    char: str = ""

    @property
    def is_text(self) -> bool:
        return self.key in (Key.CHAR, Key.SPACE)

    @property
    def text(self) -> str:
        return " " if self.key is Key.SPACE else self.char


_SEQUENCES = {
    b"\x1b[A": Key.UP, b"\x1bOA": Key.UP,
    b"\x1b[B": Key.DOWN, b"\x1bOB": Key.DOWN,
    b"\x1b[C": Key.RIGHT, b"\x1bOC": Key.RIGHT,
    b"\x1b[D": Key.LEFT, b"\x1bOD": Key.LEFT,
    b"\x1b[Z": Key.SHIFT_TAB,
}

_JS_NAMES = {
    "ArrowUp": Key.UP, "ArrowDown": Key.DOWN, "ArrowLeft": Key.LEFT, "ArrowRight": Key.RIGHT,
    "Enter": Key.ENTER, "Escape": Key.ESCAPE, "Backspace": Key.BACKSPACE,
    "Tab": Key.TAB, " ": Key.SPACE, "Spacebar": Key.SPACE,
}


def from_bytes(seq: bytes) -> KeyEvent:
    """Normalise one terminal key press.

    A lone ``ESC`` means Escape only because the reader waited and nothing
    followed; this function trusts that decision rather than re-making it.
    """
    if seq in _SEQUENCES:
        return KeyEvent(_SEQUENCES[seq])
    if seq in (b"\r", b"\n"):
        return KeyEvent(Key.ENTER)
    if seq in (b"\x7f", b"\x08"):
        return KeyEvent(Key.BACKSPACE)
    if seq == b"\x1b":
        return KeyEvent(Key.ESCAPE)
    if seq == b"\t":
        return KeyEvent(Key.TAB)
    if seq == b" ":
        return KeyEvent(Key.SPACE)
    if len(seq) == 1 and 0x20 < seq[0] < 0x7F:
        return KeyEvent(Key.CHAR, seq.decode("ascii"))
    return KeyEvent(Key.UNKNOWN)


def from_js(name: str, *, shift: bool = False) -> KeyEvent:
    """Normalise one browser ``KeyboardEvent.key``."""
    if name == "Tab" and shift:
        return KeyEvent(Key.SHIFT_TAB)
    if name in _JS_NAMES:
        return KeyEvent(_JS_NAMES[name])
    if len(name) == 1 and name.isprintable():
        return KeyEvent(Key.SPACE if name == " " else Key.CHAR, name)
    return KeyEvent(Key.UNKNOWN)


def parse(spec: str) -> list[KeyEvent]:
    """A key sequence written as text, for tests and scripted walkthroughs.

    ``"<down><down><enter>rmsd<enter>"`` -- named keys in angle brackets,
    everything else literal. This is what makes the whole interface testable
    without a terminal.
    """
    named = {
        "up": Key.UP, "down": Key.DOWN, "left": Key.LEFT, "right": Key.RIGHT,
        "enter": Key.ENTER, "esc": Key.ESCAPE, "escape": Key.ESCAPE,
        "back": Key.BACKSPACE, "backspace": Key.BACKSPACE,
        "tab": Key.TAB, "shift-tab": Key.SHIFT_TAB, "space": Key.SPACE,
    }
    out: list[KeyEvent] = []
    i = 0
    while i < len(spec):
        if spec[i] == "<":
            end = spec.index(">", i)
            token = spec[i + 1:end].lower()
            if token not in named:
                raise ValueError(f"unknown key {token!r}")
            out.append(KeyEvent(named[token]))
            i = end + 1
        elif spec[i] == " ":
            i += 1  # whitespace between tokens is for readability only
        else:
            out.append(KeyEvent(Key.CHAR, spec[i]))
            i += 1
    return out
