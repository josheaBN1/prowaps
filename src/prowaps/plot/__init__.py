"""Layer 2: plotting. Explicit data in, a plotly ``Figure`` out.

Agnostic, like every other module at this layer: it knows nothing about
``simNN`` directories, ``prod.nc`` or ``analysis/``. Hand it a ``.dat``, a
value column and an ``ns_per_frame`` and it plots. What a experiment adds --
recognising analyses, showing their parameters, matching strides across
differently-sampled runs -- arrives as richer values in the same records,
supplied from :mod:`prowaps.experiment` one layer up.

There is deliberately no "nuclear" thin wrapper over plotly here. At this
layer that would buy nothing: anyone wanting raw control should write plotly
directly, which is exactly what the returned ``Figure`` and the ``.plotdata``
archive are for.
"""

from .catalogue import (
    CatalogueDat,
    CatalogueNc,
    CatalogueExperiment,
    CatalogueSystem,
    DEFAULT_VISIBLE_ROLES,
    TrajectoryRole,
    catalogue_from_dats,
    load_series,
    value_columns,
)
from .figure import ResolvedTrace, build_figure, plotly_code, resolve
from .grid import Direction, GridSpec, Leaf, Split, can_grow, grow, neighbour, remove, to_grid
from .model import (
    ColourSlot,
    GROUP_REPR_LABELS,
    GROUP_REPRS,
    GroupEntry,
    Legend,
    LineStyle,
    MinMaxMeanFill,
    NcRef,
    PlotSpec,
    Series,
    SeriesEntry,
    ShowAllGraded,
    ShowAllPlusMean,
    SourceRef,
    StrideSpec,
    Subplot,
    Variable,
)
from .pairing import Pairing, SeriesPair
from .palette import PALETTES, Palette, get_palette, grade, shade
from .plotdata import load_plotdata, open_for_edit, save_plotdata, write_data_tsv
from .stride import StrideMatch, addition_warnings, match_stride, stride_ns

__all__ = [
    "CatalogueDat", "CatalogueNc", "CatalogueExperiment", "CatalogueSystem",
    "ColourSlot", "DEFAULT_VISIBLE_ROLES", "Direction", "GROUP_REPRS", "GROUP_REPR_LABELS",
    "GridSpec", "GroupEntry", "Leaf", "Legend", "LineStyle", "MinMaxMeanFill", "NcRef",
    "PALETTES", "Palette", "PlotSpec", "ResolvedTrace", "Series", "SeriesEntry",
    "ShowAllGraded", "ShowAllPlusMean", "SourceRef", "Split", "StrideMatch", "StrideSpec",
    "Subplot", "TrajectoryRole", "Variable", "Pairing", "SeriesPair", "plotly_code", "addition_warnings", "build_figure", "can_grow",
    "catalogue_from_dats", "get_palette", "grade", "grow", "load_plotdata", "load_series",
    "match_stride", "neighbour", "open_for_edit", "remove", "resolve", "save_plotdata",
    "shade", "stride_ns", "to_grid", "value_columns", "write_data_tsv",
]
