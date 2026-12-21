"""The keyboard-driven plot builder: one state machine, two displays."""

from ..._builder.keys import Key, KeyEvent, parse
from .machine import dispatch, initial_state
from .render import Canvas, Span, render
from .run import Runner, build_plot, generate, loose_dat_loader
from ..._builder.webapp import BuilderServer, run_web
from .state import BuilderState, Screen

__all__ = [
    "BuilderState", "Canvas", "Key", "KeyEvent", "Runner", "Screen", "Span",
    "BuilderServer", "build_plot", "dispatch", "generate", "initial_state",
    "loose_dat_loader", "run_web",
    "parse", "render",
]
