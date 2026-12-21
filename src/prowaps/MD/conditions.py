"""Named production conditions and Amber ``&cntrl`` rendering."""

from __future__ import annotations

import copy
import math
import re
from typing import Any, Mapping

from ..core import ns_to_steps
from .namelist import write_namelist

DEFAULT_CONDITIONS: dict[str, Any] = {
    "temp0": 300.0,
    "dt": 0.002,
    "ntc": 2,
    "ntf": 2,
    "cut": 8.0,
    "iwrap": 0,
    "ntb": 2,
    "ntp": 1,
    "barostat": 2,
    "pres0": 1.0,
    "ntt": 3,
    "gamma_ln": 5.0,
    "ntpr": 1000,
    "ntwx": 10000,
    "ntwr": 10000,
    "ioutfm": 1,
    "ig": -1,
}

CONDITIONS: dict[str, dict[str, Any]] = {"default": copy.deepcopy(DEFAULT_CONDITIONS)}
_KEY = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_RUNTIME_KEYS = {"imin", "nstlim", "irest", "ntx"}
_TEXT_KEYS = frozenset({
    "restraintmask", "bellymask", "scmask", "crgmask", "timask1", "timask2",
    "noshakemask", "watnam", "owtnm", "hwtnm1", "hwtnm2", "vdwmeth",
    "eedmeth", "ew_type",
})
_AMBER_CNTRL_KEYS = frozenset(DEFAULT_CONDITIONS) | {
    "ntxo", "ntave", "ntr", "restraint_wt", "restraintmask", "bellymask",
    "ibelly", "nmropt", "vlimit", "tol", "jfastw", "skinnb", "dielc",
    "ntcm", "nscm", "nrespa", "igb", "gbsa", "saltcon", "intdiel",
    "extdiel", "ifqnt", "icfe", "clambda", "ifsc", "scmask", "crgmask",
    "timask1", "timask2", "tempi", "tautp", "taup", "comp", "csurften",
    "gamma_ten", "ninterface", "ntwprt", "ntwpr", "ntwf", "ntwe", "ntwv",
    "ntwfrq", "iwrap", "noshakemask", "watnam", "owtnm", "hwtnm1",
    "hwtnm2", "lj1264", "ips", "vdwmeth", "eedmeth", "ew_type", "diptol",
    "dsum_tol", "order", "mlimit", "use_pme", "maxcyc", "ncyc", "drms",
}


def register_conditions(
    name: str,
    values: Mapping[str, Any] | None = None,
    *,
    base: str = "default",
    **overrides: Any,
) -> None:
    """Register an independent copy of a named production condition set."""
    if not name or not _KEY.fullmatch(name):
        raise ValueError(f"invalid condition-set name {name!r}")
    if base not in CONDITIONS:
        raise ValueError(f"unknown base conditions {base!r}")
    from .protocols import protocol_names

    if name != "default" and any(item.casefold() == name.casefold() for item in protocol_names("production")):
        raise ValueError("A saved production protocol already uses this name")
    supplied = dict(values or {})
    collisions = sorted(set(supplied) & set(overrides))
    if collisions:
        raise ValueError(f"condition values supplied twice: {collisions}")
    supplied.update(overrides)
    resolved = copy.deepcopy(CONDITIONS[base])
    resolved.update(_validate(supplied))
    CONDITIONS[name] = resolved


def resolve_conditions(
    name: str = "default",
    *,
    temp: float | None = None,
    timestep_ps: float | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Resolve the AMBER values for a production protocol or registration."""
    return _production_configuration(name, temp=temp, timestep_ps=timestep_ps, **overrides)[0]


def _production_configuration(
    name: str,
    *,
    temp: float | None = None,
    timestep_ps: float | None = None,
    **overrides: Any,
) -> tuple[dict[str, Any], str]:
    from .protocols import protocol_names, read_protocol

    saved = protocol_names("production")
    description = ""
    if name in saved:
        protocol = read_protocol("production", name)
        protocol.validate()
        base = protocol.steps[0].values
        if name != "default":
            description = protocol.steps[0].description or protocol.description
    elif name in CONDITIONS:
        base = CONDITIONS[name]
    else:
        raise ValueError(f"unknown production conditions {name!r}; known: {sorted(set(CONDITIONS) | set(saved))}")
    if temp is not None and "temp0" in overrides:
        raise ValueError("pass temp= or temp0=, not both")
    if timestep_ps is not None and "dt" in overrides:
        raise ValueError("pass timestep_ps= or dt=, not both")
    blocked = sorted(_RUNTIME_KEYS & set(overrides))
    if blocked:
        raise ValueError(f"production runtime owns {blocked}; do not override them")
    resolved = copy.deepcopy(base)
    if temp is not None:
        resolved.update(_validate({"temp0": temp}))
    if timestep_ps is not None:
        resolved.update(_validate({"dt": timestep_ps}))
    resolved.update(_validate(overrides))
    if float(resolved["dt"]) <= 0 or not math.isfinite(float(resolved["dt"])):
        raise ValueError("production timestep must be positive")
    if int(resolved["ntwx"]) <= 0:
        raise ValueError("production ntwx must be positive")
    if resolved.get("ntr") == 1 and (not resolved.get("restraintmask") or "restraint_wt" not in resolved):
        raise ValueError("Production restraints require restraintmask and restraint_wt")
    return resolved, description


def render_production(
    duration_ns: float, conditions: dict[str, Any], *, restart: bool, description: str = "",
) -> str:
    if duration_ns <= 0:
        raise ValueError("production duration_ns must be positive")
    values = {
        "imin": 0,
        "irest": 1 if restart else 0,
        "ntx": 5 if restart else 1,
        "nstlim": ns_to_steps(duration_ns, timestep_ps=float(conditions["dt"])),
        **conditions,
    }
    steps = values["nstlim"]
    if steps < 1:
        raise ValueError("Production duration is shorter than one integration step")
    title = description or f"Production {duration_ns:g} ns"
    return title + "\n" + write_namelist("cntrl", values)


def _validate(values: dict[str, Any]) -> dict[str, Any]:
    for key, value in values.items():
        if not _KEY.fullmatch(key):
            raise ValueError(f"invalid Amber &cntrl key {key!r}")
        if key in _RUNTIME_KEYS:
            raise ValueError(f"production runtime owns {key!r}")
        if key not in _AMBER_CNTRL_KEYS:
            raise ValueError(f"unknown Amber &cntrl key {key!r}")
        if key in _TEXT_KEYS:
            if not isinstance(value, str):
                raise TypeError(f"Amber &cntrl value for {key!r} must be text")
        elif not isinstance(value, (int, float, bool)):
            raise TypeError(f"Amber &cntrl value for {key!r} must be numeric or boolean")
    return dict(values)
