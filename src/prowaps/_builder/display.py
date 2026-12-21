"""Select the shared terminal or notebook display."""

from typing import Callable

def display_backend(backend: str | None) -> tuple[Callable, bool]:
    """``(display function, whether it blocks until the user is done)``."""
    if backend is None:
        # "web", not "notebook": arrow keys are the whole point of this
        # interface, and the widget path cannot deliver them on every
        # frontend. See webapp.py.
        backend = "web" if _in_notebook() else "terminal"
    if backend == "web":
        from .webapp import run_web

        return run_web, False
    if backend == "html":
        from .jupyter import run_html

        return run_html, False
    if backend == "notebook":
        from .jupyter import run_notebook

        return run_notebook, False
    from .term import run_terminal

    return run_terminal, True


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython

        shell = get_ipython()
        return shell is not None and shell.__class__.__name__ != "TerminalInteractiveShell"
    except Exception:
        return False
