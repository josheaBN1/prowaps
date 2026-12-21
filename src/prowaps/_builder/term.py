"""The terminal display. Standard library only.

Raw mode via ``termios``, drawing via ANSI. No curses, no dependency: the
whole interface is a :class:`~prowaps._builder.canvas.Canvas` of coloured
spans, and this turns that into escape codes.

The one genuinely awkward bit is ``Esc``. It is the interface's universal
Back, and it is also the first byte of every arrow key -- ``ESC [ A``. So a
lone ``ESC`` only counts as Escape once nothing has followed it within
:data:`ESC_TIMEOUT`. That ambiguity is confined to this file; the state
machine only ever sees a resolved key. ``q`` does the same job on every
non-text screen, so a slow connection never puts the timeout on the critical
path.

Colour degrades in steps: 24-bit where ``COLORTERM`` says it works, the
256-colour cube otherwise, and the hex string is always printed beside the
swatch so the interface still reads on a monochrome terminal.
"""

from __future__ import annotations

import os
import shutil
import sys
from contextlib import contextmanager

from .keys import Key, KeyEvent, from_bytes
from .canvas import Canvas, Span

#: How long a lone ESC waits for a follow-up byte before it counts as Escape.
#: Long enough to survive a slow link, short enough not to feel laggy.
ESC_TIMEOUT = 0.04

_RESET = "\x1b[0m"
_CLEAR = "\x1b[2J\x1b[H"
_HIDE, _SHOW = "\x1b[?25l", "\x1b[?25h"
_ALT_ON, _ALT_OFF = "\x1b[?1049h", "\x1b[?1049l"


def _truecolor() -> bool:
    return os.environ.get("COLORTERM", "") in ("truecolor", "24bit")


def _fg(hex_colour: str) -> str:
    if not hex_colour.startswith("#") or len(hex_colour) != 7:
        return ""
    r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
    if _truecolor():
        return f"\x1b[38;2;{r};{g};{b}m"
    # 6x6x6 cube; the greys are a better match for near-neutral colours.
    if abs(r - g) < 12 and abs(g - b) < 12:
        return f"\x1b[38;5;{232 + min(23, r * 24 // 256)}m"
    cube = 16 + 36 * (r * 6 // 256) + 6 * (g * 6 // 256) + (b * 6 // 256)
    return f"\x1b[38;5;{cube}m"


def paint(span: Span) -> str:
    codes = ""
    if span.colour:
        codes += _fg(span.colour)
    if span.bold:
        codes += "\x1b[1m"
    if span.dim:
        codes += "\x1b[2m"
    if span.invert:
        codes += "\x1b[7m"
    return f"{codes}{span.text}{_RESET}" if codes else span.text


def draw(canvas: Canvas, out=sys.stdout) -> None:
    width = shutil.get_terminal_size((92, 30)).columns
    out.write(_CLEAR)
    out.write(paint(Span(canvas.title, bold=True)) + "\n")
    if canvas.subtitle:
        out.write(paint(Span(canvas.subtitle, dim=True)) + "\n")
    out.write("-" * min(width, 120) + "\n")
    for line in canvas.lines:
        out.write("".join(paint(s) for s in line).rstrip() + "\n")
    out.write("-" * min(width, 120) + "\n")
    for footer in canvas.footer:
        out.write(paint(Span(footer, dim=True)) + "\n")
    if canvas.message:
        colour = {"error": "#D55E00", "warn": "#E69F00"}.get(canvas.message_kind, "#0072B2")
        out.write(paint(Span(f"  {canvas.message}", colour=colour, bold=True)) + "\n")
    out.flush()


@contextmanager
def raw_mode(fd: int):
    if os.name == "nt":
        import ctypes

        kernel = ctypes.windll.kernel32
        kernel.GetStdHandle.restype = ctypes.c_void_p
        kernel.GetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        kernel.SetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        handle = kernel.GetStdHandle(-11)
        mode = ctypes.c_ulong()
        if not kernel.GetConsoleMode(handle, ctypes.byref(mode)):
            yield
            return
        kernel.SetConsoleMode(handle, mode.value | 4)
        try:
            sys.stdout.write(_ALT_ON + _HIDE)
            sys.stdout.flush()
            yield
        finally:
            sys.stdout.write(_SHOW + _ALT_OFF)
            sys.stdout.flush()
            kernel.SetConsoleMode(handle, mode.value)
        return

    import termios
    import tty

    saved = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        sys.stdout.write(_ALT_ON + _HIDE)
        sys.stdout.flush()
        yield
    finally:
        sys.stdout.write(_SHOW + _ALT_OFF)
        sys.stdout.flush()
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def read_key(fd: int) -> KeyEvent:
    """Read one key, resolving the ESC-versus-arrow-key ambiguity."""
    if os.name == "nt":
        import msvcrt

        key = msvcrt.getwch()
        if key in ("\x00", "\xe0"):
            arrows = {"H": Key.UP, "P": Key.DOWN, "K": Key.LEFT, "M": Key.RIGHT}
            return KeyEvent(arrows.get(msvcrt.getwch(), Key.UNKNOWN))
        return KeyEvent(Key.CHAR, key) if key.isprintable() and key != " " else from_bytes(key.encode("utf-8"))

    import select

    first = os.read(fd, 1)
    if first != b"\x1b":
        return from_bytes(first)

    ready, _, _ = select.select([fd], [], [], ESC_TIMEOUT)
    if not ready:
        return KeyEvent(Key.ESCAPE)  # nothing followed: a real Escape

    seq = first + os.read(fd, 1)
    if seq[-1:] in (b"[", b"O"):
        seq += os.read(fd, 1)
        # CSI parameters (e.g. modifier-arrows) run until a final byte.
        while seq[-1:].isdigit() or seq[-1:] == b";":
            seq += os.read(fd, 1)
    return from_bytes(seq)


def run_terminal(runner) -> None:
    """Own the terminal until the builder finishes."""
    fd = sys.stdin.fileno()
    if not sys.stdin.isatty():
        raise RuntimeError(
            "the builder needs an interactive terminal. In a notebook it uses the "
            "anywidget display instead; to drive it from a script, pass keys=..."
        )
    size = shutil.get_terminal_size((92, 30))
    with raw_mode(fd):
        while runner.state.running:
            size = shutil.get_terminal_size(size)
            draw(runner.frame(min(size.columns, 120), max(14, size.lines - 6)))
            try:
                event = read_key(fd)
            except KeyboardInterrupt:
                break
            if event.key is Key.CHAR and event.char == "\x03":  # Ctrl-C in raw mode
                break
            runner.send(event)
    for path in runner.written:
        print(f"wrote {path}")
