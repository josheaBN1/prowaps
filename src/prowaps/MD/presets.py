"""Built-in preprod presets.

Two named, published-or-paper-defined protocols, each a fixed
:class:`~prowaps.MD.preprod.MDStage` sequence, selectable by name via
``PREPROD_PRESETS``. Custom sequences, including stages backed by local
templates, can be copied into the registry with :func:`register_preprod`.
"""

from __future__ import annotations

import copy

from .preprod import MDStage

#: Amber residue name for water, essentially universal across stock water
#: models (TIP3P, TIP4P-Ew, OPC, SPC/E, ...) regardless of ``solvent_ff`` --
#: unlike ion residue names, which genuinely vary by choice and are not
#: hardcoded here.
_WATER_RESNAME = "WAT"


def preprod_mask_fields(*, ion1: str = "Na+", ion2: str = "Cl-") -> dict[str, str]:
    """Restraint-mask template fields for the RBrigour/RBsimple presets.

    Every restrained stage in these presets needs to exclude solvent and
    ions from its restraint mask (the protocol calls them "mobile"
    molecules and never restrains them) -- but *which* residues those are
    depends on what ``build_system`` actually put in the topology (``ion1``/
    ``ion2``; the water residue name is effectively fixed). Computing this
    once, from the same ``ion1``/``ion2`` that were actually used to build
    the system, and passing it down as template fields is what keeps this
    correct for a experiment that isn't using the plain Na+/Cl- default --
    it must never be hardcoded per template, or a non-default ion choice
    would silently restrain the wrong atoms (or leave solvent restrained).

    :returns: ``{"large_mask": ..., "backbone_mask": ...}`` -- the first for
        "all heavy atoms of large (non-solvent) molecules" (steps that
        restrain broadly), the second for "backbone heavy atoms of protein/
        nucleic acid residues only" (Roe2020 step 8 specifically). Both
        explicitly exclude solvent/ions -- the backbone mask needs this too,
        since backbone atom *names* like ``O`` also occur in a TIP3P water
        residue and would otherwise match every water oxygen as well.
    """
    exclude_mobile = f"!:{_WATER_RESNAME},{ion1},{ion2}"
    backbone_atoms = "@N,CA,C,O,P,O5',C5',C4',C3',O3',OP1,OP2"
    return {
        "large_mask": f"({exclude_mobile} & !@H=)",
        "backbone_mask": f"({exclude_mobile} & ({backbone_atoms}))",
    }

#: Roe, D. R. & Brooks, B. R. (2020) J. Chem. Phys. 153, 054123 -- the
#: paper's ten-step protocol. Steps 1-4 all restraint-reference the
#: pre-preprod structure ("initial"); steps 6-8 all reference step 5's
#: output specifically, not each other; step 10 needs an ``nstlim=`` in its
#: ``fields`` (the paper recommends at least 500000, i.e. 1 ns at dt=0.002).
RBRIGOUR_PREPROD: list[MDStage] = [
    MDStage("stage01", "preprod_RBrigour_01_min.in", "min", ref_stage="initial"),
    MDStage("stage02", "preprod_RBrigour_02_md.in", "md", ref_stage="initial"),
    MDStage("stage03", "preprod_RBrigour_03_min.in", "min", ref_stage="initial"),
    MDStage("stage04", "preprod_RBrigour_04_min.in", "min", ref_stage="initial"),
    MDStage("stage05", "preprod_RBrigour_05_min.in", "min"),
    MDStage("stage06", "preprod_RBrigour_06_md.in", "md", produces_trajectory=True, ref_stage="stage05"),
    MDStage("stage07", "preprod_RBrigour_07_md.in", "md", produces_trajectory=True, ref_stage="stage05"),
    MDStage("stage08", "preprod_RBrigour_08_md.in", "md", produces_trajectory=True, ref_stage="stage05"),
    MDStage("stage09", "preprod_RBrigour_09_md.in", "md", produces_trajectory=True),
    MDStage("stage10", "preprod_RBrigour_10_md.in", "md", fields={"nstlim": 500000}, produces_trajectory=True),
]

#: The paper's own comparison baseline: 100 steps of unrestrained SD
#: minimization, then 1 ns of NPT MD using the same settings as RBrigour's
#: step 10 (fixed at 1 ns here, not open-ended).
RBSIMPLE_PREPROD: list[MDStage] = [
    MDStage("stage01", "preprod_RBsimple_01_min.in", "min"),
    MDStage("stage02", "preprod_RBsimple_02_md.in", "md", produces_trajectory=True),
]

#: Name -> preprod. This is all "select a preset by name" needs to look up.
PREPROD_PRESETS: dict[str, list[MDStage]] = {
    "RBrigour": RBRIGOUR_PREPROD,
    "RBsimple": RBSIMPLE_PREPROD,
}


def register_preprod(name: str, stages: list[MDStage]) -> None:
    """Register an independent copy of a custom pre-production recipe."""
    if not name or not name.replace("_", "").isalnum():
        raise ValueError(f"invalid preprod preset name {name!r}")
    from .protocols import protocol_names

    if name not in {"RBsimple", "RBrigour"} and any(
        item.casefold() == name.casefold() for item in protocol_names("preproduction")
    ):
        raise ValueError("A saved preproduction protocol already uses this name")
    if not stages:
        raise ValueError("a preprod preset needs at least one stage")
    PREPROD_PRESETS[name] = copy.deepcopy(list(stages))
