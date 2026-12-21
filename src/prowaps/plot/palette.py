"""Colour sets and the shading maths that derives variants from them.

Two rules the palettes here obey, with one explicit exception:

**Most palettes are colour-blind safe.** ``rainbow`` -- the Okabe-Ito
qualitative set, reordered blue -> sky -> green -> yellow -> orange ->
vermillion -> purple -> black -- reads as a spectrum, stays distinguishable
under all three dichromacies, and (unlike sampling a continuous ramp) keeps
every entry's colour fixed no matter how many series end up in the plot. A
literal spectral rainbow would be one of the *least* safe palettes there is
-- its red and green ends collapse together for the ~8% of men with a
red-green deficiency, and its lightness is non-monotone, so it also misleads
in greyscale print; Okabe-Ito avoids both. ``crayons`` -- ten hand-picked
swatches -- is the *default* instead: chosen for how many genuinely
different-looking colours it offers a busy plot, not for a CB-safety
guarantee. Pick ``rainbow`` explicitly when that guarantee matters more than
headroom.

**Lighter/darker never clips.** Multiplying every RGB channel by a factor
saturates at the top end (a channel already at 255 cannot get lighter, so
the hue shifts as the others catch up) and crushes to black at the bottom.
:func:`shade` blends toward white to lighten and scales toward black to
darken, which is the same "one factor, all channels" idea without either
failure.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from ..core import PlotError

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Colour maths
# ----------------------------------------------------------------------
def _to_rgb(colour: str) -> tuple[int, int, int]:
    h = colour.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        raise PlotError(f"not a hex colour: {colour!r}")
    try:
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    except ValueError as exc:
        raise PlotError(f"not a hex colour: {colour!r}") from exc


def _to_hex(rgb: tuple[float, float, float]) -> str:
    return "#" + "".join(f"{min(255, max(0, round(c))):02X}" for c in rgb)


def shade(colour: str, factor: float) -> str:
    """Lighten (``factor > 0``) or darken (``factor < 0``) a hex colour.

    ``factor`` is a fraction of the distance to white or to black, so it is
    bounded at both ends: ``+1`` is white, ``-1`` is black, ``0`` is
    unchanged. Nothing clips, and no hue shifts.
    """
    if not -1.0 <= factor <= 1.0:
        raise PlotError(f"shade factor must be in [-1, 1], got {factor}")
    r, g, b = _to_rgb(colour)
    if factor >= 0:
        return _to_hex(tuple(c + (255 - c) * factor for c in (r, g, b)))
    return _to_hex(tuple(c * (1.0 + factor) for c in (r, g, b)))


def rgba(colour: str, alpha: float) -> str:
    """``"#1F77B4"`` -> ``"rgba(31,119,180,0.2)"`` -- plotly's fill format."""
    r, g, b = _to_rgb(colour)
    return f"rgba({r},{g},{b},{alpha:g})"


def grade(base: str, n: int, *, span: float = 0.55) -> list[str]:
    """``n`` evenly stepped shades of ``base``, darkest first.

    Spread symmetrically about ``base`` across a total lightness range of
    ``span``, so the middle member of an odd-sized group is the base colour
    itself. ``n == 1`` is just ``[base]``.
    """
    if n < 1:
        raise PlotError(f"grade() needs at least one member, got {n}")
    if n == 1:
        return [base]
    lo, step = -span / 2.0, span / (n - 1)
    return [shade(base, lo + step * i) for i in range(n)]


# ----------------------------------------------------------------------
# Palettes
# ----------------------------------------------------------------------
#: How successive re-uses of a base colour separate once a palette runs out.
#:
#: ``1 - decay**cycle`` -- 0.28, 0.48, 0.63, ... -- approaches 1 without ever
#: reaching it, so every cycle lands somewhere new and no two ever collide.
#: A fixed alternating ladder looked tidier and was wrong: darkening black
#: (or lightening white) is a no-op, so the first "darker" cycle of the
#: rainbow palette's black reproduced black exactly.
_EXHAUST_DECAY = 0.72


def _is_dark(colour: str) -> bool:
    """Relative luminance below the midpoint (ITU-R BT.709 coefficients)."""
    r, g, b = _to_rgb(colour)
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0 < 0.5


def _exhaust_shade(base: str, cycle: int) -> str:
    """Push a re-used colour toward whichever end it has room to move."""
    step = 1.0 - _EXHAUST_DECAY ** cycle
    return shade(base, step if _is_dark(base) else -step)


@dataclass(frozen=True)
class Palette:
    """An ordered set of colours -- discrete swatches, or a continuous ramp.

    A **discrete** palette (``rainbow``) is qualitative: each colour is
    chosen to stay maximally distinct from its neighbours, which is exactly
    what you want when picking one identity per trace. Interpolating
    *between* two arbitrary discrete swatches (blue, then orange) would pass
    through a muddy, meaningless intermediate -- discrete palettes are never
    sampled, only indexed.

    A **continuous** palette (``heat``) is the opposite: its colours are
    stops along one real gradient, specifically meant to be interpolated.
    Assigned to a group, it produces however many evenly-spaced points the
    group's member count calls for, rather than offering a fixed pick-list
    the way a discrete palette does. See :func:`sample`.
    """

    name: str
    colours: tuple[str, ...]
    description: str = ""
    on_exhaust: Literal["cycle_shaded", "cycle_plain", "error"] = "cycle_shaded"
    kind: Literal["discrete", "continuous"] = "discrete"

    def __len__(self) -> int:
        return len(self.colours)

    def at(self, index: int) -> str:
        """The colour for legend position ``index`` (0-based).

        Deterministic and unbounded: past the end of the palette the base
        colours repeat, shaded a step further each cycle, so a 20-series
        plot still gets 20 distinguishable colours instead of raising or
        silently reusing.
        """
        if index < 0:
            raise PlotError(f"palette index must be >= 0, got {index}")
        base = self.colours[index % len(self.colours)]
        cycle = index // len(self.colours)
        if cycle == 0:
            return base
        if self.on_exhaust == "error":
            raise PlotError(
                f"palette {self.name!r} has {len(self)} colours; position {index} needs more"
            )
        if self.on_exhaust == "cycle_plain":
            return base
        return _exhaust_shade(base, cycle)

    def resolve(self, count: int) -> list[str]:
        """Colours for ``count`` legend positions, warning once on overflow."""
        if count > len(self) and self.on_exhaust != "error":
            log.warning(
                "palette %r has %d colours but the plot has %d legend entries; "
                "reusing base colours at different shades from position %d on",
                self.name, len(self), count, len(self),
            )
        return [self.at(i) for i in range(count)]


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _lerp_rgb(c1: str, c2: str, t: float) -> str:
    r1, g1, b1 = _to_rgb(c1)
    r2, g2, b2 = _to_rgb(c2)
    return _to_hex((_lerp(r1, r2, t), _lerp(g1, g2, t), _lerp(b1, b2, t)))


def sample(palette: Palette, n: int) -> list[str]:
    """``n`` colours from ``palette``, appropriate to its kind.

    For a **continuous** palette, ``n`` points evenly spaced across the full
    gradient (``i / (n - 1)`` for ``n >= 2``, inclusive of both ends) --
    piecewise-linear interpolation in RGB space across the palette's own
    colour stops, the same idea a CSS multi-stop ``linear-gradient`` uses. A
    single sample (``n == 1``) is not "spread across" anything, so it is
    taken at the gradient's midpoint instead of an arbitrary end.

    For a **discrete** palette, degrades to ``[palette.at(i) for i in
    range(n)]`` -- callers should not need to branch on ``kind`` themselves
    unless they specifically care about the qualitative/continuous
    distinction (the colour-picker UI does; :mod:`figure` resolution does
    not, and just asks for "the colours this entry needs").
    """
    if n < 1:
        raise PlotError(f"sample() needs at least one colour, got {n}")
    if palette.kind == "discrete":
        return [palette.at(i) for i in range(n)]

    stops = palette.colours
    if len(stops) < 2:
        return [stops[0]] * n

    def at(t: float) -> str:
        # Piecewise-linear across len(stops)-1 segments spanning [0, 1].
        segment = t * (len(stops) - 1)
        i = min(int(segment), len(stops) - 2)
        return _lerp_rgb(stops[i], stops[i + 1], segment - i)

    if n == 1:
        return [at(0.5)]
    return [at(i / (n - 1)) for i in range(n)]


#: Ten hand-picked, maximally distinct swatches -- the default. Chosen for
#: how many genuinely different colours it offers a plot with many series,
#: not for a colour-blind-safety guarantee the way `rainbow` is -- pick
#: `rainbow` instead when that guarantee matters more than headroom.
CRAYONS = Palette(
    name="crayons",
    description="ten distinct hand-picked swatches. Not colour-blind verified -- see rainbow for that.",
    colours=(
        "#8DD3C7",  # aqua green
        "#FDB43C",  # orange
        "#BEA0F0",  # lilac
        "#FB8072",  # red
        "#80B1D3",  # blue
        "#B3DE69",  # lime green
        "#FCCDE5",  # pink
        "#BC80BD",  # purple
        "#FFED6F",  # yellow
        "#D9D9D9",  # grey
    ),
)

#: Okabe & Ito's colour-blind-safe qualitative set, reordered into spectral
#: order so it reads as a rainbow. See the module docstring for why this is
#: not a literal rainbow.
RAINBOW = Palette(
    name="rainbow",
    description="Okabe-Ito, spectral order. Colour-blind safe.",
    colours=(
        "#0072B2",  # blue
        "#56B4E9",  # sky blue
        "#009E73",  # bluish green
        "#F0E442",  # yellow
        "#E69F00",  # orange
        "#D55E00",  # vermillion
        "#CC79A7",  # reddish purple
        "#000000",  # black
    ),
)

#: Six stops of magma, monotone in lightness, so it survives greyscale
#: printing and every form of colour blindness -- which is what makes a
#: warm ramp safe where a spectral one is not. Continuous: assigned to a
#: group, these stops are interpolation anchors sampled via :func:`sample`
#: for however many members the group has, not a fixed six-colour pick-list.
HEAT = Palette(
    name="heat",
    description="magma gradient, monotone lightness. Colour-blind safe.",
    colours=("#1B0C42", "#4F0C6B", "#932667", "#DD513A", "#F9A72B", "#FCFFA4"),
    kind="continuous",
)

VIRIDIS = Palette(
    name="viridis",
    description="Continuous purple-to-yellow scale.",
    colours=("#440154", "#414487", "#2a788e", "#22a884", "#7ad151", "#fde725"),
    kind="continuous",
)

PALETTES: dict[str, Palette] = {p.name: p for p in (CRAYONS, RAINBOW, HEAT)}
COLOUR_SCALES: dict[str, Palette] = {p.name: p for p in (HEAT, VIRIDIS)}

DEFAULT_PALETTE = "crayons"


def get_palette(name: str | Palette = DEFAULT_PALETTE) -> Palette:
    if isinstance(name, Palette):
        return name
    try:
        return PALETTES[name]
    except KeyError:
        raise PlotError(f"unknown palette {name!r} (known: {sorted(PALETTES)})") from None
