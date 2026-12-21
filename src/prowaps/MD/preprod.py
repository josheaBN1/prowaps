"""A configurable, ordered sequence of MD stages before production.

``run_md`` (``amber.py``) is the single MD entry point, but a real
system-preparation protocol (e.g. Roe & Brooks 2020's ten-step protocol, or
the simpler "100 steps min + 1 ns NPT" baseline) is a specific *sequence* of
``run_md`` calls with a specific pattern of restraints and restart-file
threading between them. That sequence is data (an ``MDStage`` list), and
running it is one small, agnostic function -- neither knows anything about
replicate naming or experiment layout, matching every other module at this
layer.

The one wrinkle beyond simple restart-chaining: a stage's restraint
*reference* structure is not always the stage immediately before it. Roe &
Brooks (2020) requires several stages to all reference one earlier stage's
output rather than a rolling chain -- see ``MDStage.ref_stage``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

from pathlib import Path

from ..core import Executor, LocalExecutor, PathLike, ensure_dir, render, resolve_path
from .amber import StageResult, run_md


@dataclass(frozen=True)
class MDStage:
    """One named stage in a preprod sequence."""

    name: str
    """Logical stage name used by later ``ref_stage`` links."""

    template: str
    """Packaged template name (see ``core.templates``)."""

    stage_type: Literal["min", "md"]
    """Filename type token. Output basenames are derived from the sequence,
    position, and this value rather than from the logical name."""

    template_text: str | None = field(default=None, repr=False, compare=False)
    """Optional immutable template snapshot for a registered custom preset."""

    fields: dict = field(default_factory=dict)
    """Placeholder values for this stage's template."""

    produces_trajectory: bool = False
    """Whether this stage writes a trajectory (``-x``). Minimizations and
    very short NVT/NPT relaxation stages typically don't need one; density
    monitoring only makes sense from the first NPT stage onward."""

    ref_stage: Literal["initial"] | str | None = None
    """Which restart file becomes this stage's restraint reference
    (``-ref``). ``None``: no restraints, no ``-ref``. ``"initial"``: the
    very first coordinates given to :func:`run_preprod` (the pre-preprod
    structure) -- not necessarily the previous stage's output. Any other
    string: the name of an earlier ``MDStage`` in the same sequence whose
    restart file should be used -- this is what lets a stage reference
    something other than the stage immediately before it."""


def run_preprod(
    top: PathLike,
    coords: PathLike,
    out_dir: PathLike,
    stages: Sequence[MDStage],
    *,
    sequence: str,
    engine: str = "pmemd.cuda",
    executor: Executor | None = None,
    common_fields: dict | None = None,
) -> dict[str, StageResult]:
    """Run an ordered sequence of :class:`MDStage`, threading restarts through.

    Coordinates always roll forward from the immediately preceding stage's
    restart file (standard MD continuation) -- this is independent of and
    never affected by ``ref_stage``, which only controls the restraint
    reference structure passed as ``-ref``.

    :param top: Topology.
    :param coords: Starting coordinates (the pre-preprod structure).
    :param out_dir: Directory every stage's files are written into.
    :param stages: The sequence to run, in order.
    :param common_fields: Template placeholder values merged into *every*
        stage's own ``fields`` (a stage's own value wins on conflict). For
        values every stage needs regardless of preset -- e.g. a restraint
        mask derived from the actual ions the system was built with (see
        :func:`prowaps.MD.presets.preprod_mask_fields`) -- rather than
        repeating (and risking drifting) the same value on each `MDStage`.
        Harmless to pass a key a given stage's template doesn't reference;
        ``string.Template.substitute`` only complains about missing keys, not
        extra ones.
    :returns: ``{stage.name: StageResult}`` for every stage run.
    :raises KeyError: if a stage's ``ref_stage`` names a stage that hasn't
        run yet (i.e. isn't earlier in ``stages``).
    """
    executor = executor or LocalExecutor()
    top = resolve_path(top, kind="topology")
    initial_coords = resolve_path(coords, kind="coordinates")
    out_dir = ensure_dir(out_dir)
    common_fields = common_fields or {}

    if not sequence or not sequence.replace("_", "").isalnum():
        raise ValueError(f"invalid preprod sequence name {sequence!r}")
    results: dict[str, StageResult] = {}
    current_coords = initial_coords

    for index, stage in enumerate(stages, start=1):
        if stage.stage_type not in ("min", "md"):
            raise ValueError(f"invalid preprod stage type {stage.stage_type!r}; use 'min' or 'md'")
        if stage.ref_stage is None:
            ref = None
        elif stage.ref_stage == "initial":
            ref = initial_coords
        else:
            ref = results[stage.ref_stage].restart

        fields = {**common_fields, **stage.fields}
        template_path = Path(stage.template).expanduser()
        if stage.template_text is not None:
            template_kw = {"mdin_text": render(stage.template_text, **fields)}
        elif template_path.is_file():
            template_kw = {"mdin_text": render(template_path.read_text(), **fields)}
        else:
            template_kw = {"mdin_template": stage.template, "mdin_fields": fields}
        result = run_md(
            name=f"preprod_{sequence}_{index:02d}_{stage.stage_type}",
            top=top,
            coords=current_coords,
            out_dir=out_dir,
            **template_kw,
            engine=engine,
            produces_trajectory=stage.produces_trajectory,
            ref=ref,
            executor=executor,
        )
        results[stage.name] = result
        current_coords = result.restart

    return results
