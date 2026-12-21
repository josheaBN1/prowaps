"""Driving the builder: performing effects, and picking a display.

The state machine only ever *asks* for I/O. This is where it happens --
reading a ``.dat``, writing the output files -- and where the answers are fed
back in as events.

One import is deliberately absent. Loading a experiment's catalogue is layout
knowledge, which lives at L3; this module is L2 and must not reach up for it.
So the loader is injected: :func:`build_plot` takes a ``load_catalogue``
callable, and the default one understands only bare ``.dat`` files. That is
the agnostic door -- the interface works on any pile of ``.dat``s with no
experiment behind them. :func:`prowaps.experiment.plot_builder` passes the
experiment-aware loader in.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from ...core import PathLike, PlotError, ProwapsError
from ..catalogue import CatalogueExperiment, axis_label, catalogue_from_dats, load_series
from ..export import write_graphs
from ..figure import build_figure, plotly_code, resolve
from ..model import PlotSpec
from ..plotdata import save_plotdata, write_data_tsv
from ..._builder.display import display_backend
from ..._builder.keys import parse
from .machine import dispatch, initial_state
from .render import Canvas, render
from .state import (
    BuilderState,
    CatalogueLoaded,
    Failed,
    Generate,
    LoadCatalogue,
    LoadSeries,
    Quit,
    SeriesLoaded,
    Written,
)

log = logging.getLogger(__name__)


def loose_dat_loader(ns_per_frame: float) -> Callable[[str], CatalogueExperiment]:
    """The agnostic loader: a ``.dat``, or a directory of them.

    Nothing is known about what the files *are*, so there is no analysis kind,
    no parameters and no trajectory provenance -- but every other part of the
    interface still works, which is the point of having this door at all.
    """

    def load(path: str) -> CatalogueExperiment:
        p = Path(path).expanduser()
        dats = sorted(p.glob("*.dat")) if p.is_dir() else [p]
        if not dats:
            raise PlotError(f"no .dat files in {p}")
        return catalogue_from_dats(dats, ns_per_frame=ns_per_frame, name=p.name or str(p))

    return load


@dataclass
class Runner:
    """Owns the state, performs its effects, and hands frames to a display.

    In a notebook this object is what :func:`build_plot` hands back, because
    the cell finishes long before you have finished building: ``.figure`` and
    ``.written`` fill in when you generate.
    """

    state: BuilderState
    load_catalogue: Callable[[str], CatalogueExperiment]
    out_dir: Path | None = None
    figure: Any = None
    written: list[Path] = field(default_factory=list)
    on_change: Callable[["Runner"], None] | None = None
    """Called after every batch of keys, so a display can repaint itself."""
    on_written: Callable[["Runner"], None] | None = None
    """Called once, right after a generate actually writes files -- this is
    the only hook point common to every backend (blocking or not), so it is
    where a caller with layout knowledge (see ``experiment.plot_builder``) logs
    the plot without this L2 module needing to know what a experiment is."""

    @property
    def plotly_code(self) -> str | None:
        return plotly_code(self.figure) if self.figure is not None else None

    def send(self, event) -> None:
        """Feed one event in, then run every effect it causes to quiescence."""
        queue = [event]
        while queue:
            self.state, effects = dispatch(self.state, queue.pop(0))
            for effect in effects:
                queue.extend(self._perform(effect))

    def feed(self, keys: str) -> "Runner":
        """Replay a key sequence, e.g. ``"<down><enter>rmsd<enter>"``.

        The whole interface is testable through this: no terminal, no
        notebook, no display of any kind.
        """
        for event in parse(keys):
            self.send(event)
        return self

    def press(self, keys: str) -> "Runner":
        """Send keys and repaint. The way to drive the builder from a cell.

        ``press("<down><down><enter>")``. Named keys go in angle brackets
        (``<up> <down> <left> <right> <enter> <esc> <back> <space> <tab>``);
        anything else is typed literally.
        """
        self.feed(keys)
        if self.on_change is not None:
            self.on_change(self)
        return self

    def show(self, width: int = 92, height: int = 30) -> None:
        """Print the current screen. Works anywhere, including a plain REPL."""
        canvas = self.frame(width, height)
        print(canvas.title)
        if canvas.subtitle:
            print(canvas.subtitle)
        print("-" * 76)
        for line in canvas.plain():
            print(line.rstrip())
        print("-" * 76)
        for footer in canvas.footer:
            print(footer)
        if canvas.message:
            print(f"  [{canvas.message_kind}] {canvas.message}")

    def frame(self, width: int = 92, height: int = 30) -> Canvas:
        return render(self.state, width, height)

    def __repr__(self) -> str:
        """A one-line status.

        `press()` returns self so calls can chain, which means a notebook
        echoes this after every one. The generated dataclass repr dumps the
        whole spec -- numpy arrays included -- at about 16 KB a call, so it is
        replaced rather than inherited.
        """
        spec = self.state.spec
        entries = sum(len(s.legend.entries) for s in spec.subplots.values())
        bits = [
            self.state.screen.value,
            f"{len(spec.series)} series",
            f"{len(spec.subplot_ids())} subplot(s)",
            f"{entries} legend entr{'y' if entries == 1 else 'ies'}",
        ]
        if self.figure is not None:
            bits.append(f"generated -> {len(self.written)} file(s)")
        if self.state.message:
            bits.append(f"{self.state.message_kind}: {self.state.message}")
        return f"<prowaps plot builder | {' | '.join(bits)}>"

    # ------------------------------------------------------------------
    def _perform(self, effect) -> list[Any]:
        try:
            if isinstance(effect, LoadCatalogue):
                return [CatalogueLoaded(self.load_catalogue(effect.path))]
            if isinstance(effect, LoadSeries):
                return [SeriesLoaded(self._load_series(effect))]
            if isinstance(effect, Generate):
                return [Written(tuple(self._generate(effect)))]
            if isinstance(effect, Quit):
                self.state.running = False
                return []
        except (ProwapsError, OSError, ValueError) as exc:
            log.debug("effect %s failed", type(effect).__name__, exc_info=True)
            return [Failed(f"{type(exc).__name__}: {exc}")]
        return []

    def _load_series(self, effect: LoadSeries):
        dat = effect.dat
        return load_series(
            dat.path,
            ns_per_frame=dat.ns_per_frame,
            series_id=effect.series_id,
            value_column=effect.column or None,
            stride=effect.stride,
            t0_ns=dat.t0_ns,
            label=effect.label,
            y_label=axis_label(dat.kind, effect.column or (dat.columns[0] if dat.columns else "")),
            kind=dat.kind,
            params=dat.params,
            inputs_nc=dat.inputs_nc,
            experiment_name=effect.experiment_name,
            experiment_root=effect.experiment_root,
            system=dat.system,
            simulation=dat.simulation,
            ns_per_frame_source=dat.ns_per_frame_source,
        )

    def _generate(self, effect: Generate) -> list[Path]:
        out_dir = Path(effect.out_dir or self.out_dir or Path.cwd() / "plots")
        self.figure, self.written = _generate_figure(self.state.spec, effect.name, out_dir)
        if self.on_written is not None:
            self.on_written(self)
        return self.written


def generate(spec: PlotSpec, name: str, out_dir: PathLike) -> list[Path]:
    """Write every output for a finished plot. Returns what was written.

    A missing ``kaleido`` costs the static images and nothing else -- the
    interactive figure and the data are what matter, and refusing to write
    them because a screenshot library is absent would be the wrong trade.
    """
    _, written = _generate_figure(spec, name, out_dir)
    return written


def _generate_figure(spec: PlotSpec, name: str, out_dir: PathLike) -> tuple[Any, list[Path]]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traces = resolve(spec)
    figure = build_figure(spec, traces)

    written = write_graphs(figure, out_dir, name, ("html", "png", "svg"), overwrite=True)

    written.append(save_plotdata(spec, out_dir / f"{name}.plotdata", traces))
    written.append(write_data_tsv(spec, out_dir / f"{name}.data.tsv", traces))
    return figure, written


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------
def build_plot(
    experiments: Sequence[CatalogueExperiment] = (),
    *,
    load_catalogue: Callable[[str], CatalogueExperiment] | None = None,
    discovered: Sequence[Path] = (),
    out_dir: PathLike | None = None,
    ns_per_frame: float | None = None,
    backend: str | None = None,
    keys: str | None = None,
    on_written: Callable[["Runner"], None] | None = None,
):
    """Start the interactive builder. Returns the plotly ``Figure``, or ``None``.

    :param experiments: Catalogues to open with. With none, the interface starts
        on its experiment picker.
    :param load_catalogue: How to open a path the user types. Defaults to the
        bare-``.dat`` loader, which needs ``ns_per_frame``.
    :param on_written: Called once with the :class:`Runner` right after a
        generate actually writes files -- see :attr:`Runner.on_written`.
    :param backend: one of

        * ``"terminal"`` -- raw mode + ANSI, blocks until you are done.
        * ``"web"`` -- a real page served from localhost, with working arrow
          keys, embedded in the notebook cell where the frontend allows it
          (a separate browser tab is not opened by default -- see
          ``run_web``'s ``open_browser``). Needs no widget machinery, so it
          works where ipywidgets does not.
        * ``"notebook"`` -- the anywidget display, falling back to ``"html"``.
        * ``"html"`` -- widget-free HTML output driven by ``Runner.press``.
        * ``None`` -- detect: ``"web"`` in a notebook, ``"terminal"`` otherwise.
    :param keys: Replay this key sequence instead of reading input -- for
        tests and scripted walkthroughs.
    :returns: The plotly ``Figure`` when the interaction has *finished* --
        the terminal display, or a replayed ``keys`` sequence. In a notebook
        the cell returns long before you have finished building, so you get
        the live :class:`Runner` instead; its ``.figure`` and ``.written``
        fill in when you generate.
    """
    if load_catalogue is None:
        if ns_per_frame is None and not experiments:
            raise PlotError(
                "with no experiment to read sampling rates from, ns_per_frame is required: a "
                "cpptraj .dat records only frame numbers, so its time axis cannot be inferred"
            )
        load_catalogue = loose_dat_loader(ns_per_frame or 1.0)

    runner = Runner(
        state=initial_state(experiments, discovered, out_dir=Path(out_dir) if out_dir else None),
        load_catalogue=load_catalogue,
        out_dir=Path(out_dir) if out_dir else None,
        on_written=on_written,
    )

    if keys is not None:
        runner.feed(keys)
        return runner.figure

    display_fn, finishes = display_backend(backend)
    display_fn(runner)
    # A blocking display (the terminal) is done by the time it returns, so the
    # figure exists. A notebook widget is not: handing back `None` there would
    # leave no way to reach the figure at all once you did generate one.
    return runner.figure if finishes else runner
