"""Read, validate and save the package's native AMBER protocols."""

from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from threading import Lock
from typing import Any
from uuid import uuid4

from .namelist import Placeholder, read_mdin, write_namelist
from .preprod import MDStage

ROOT = Path(__file__).resolve().parents[1] / "MD_protocols" / "AMBER"
BUILTINS = {"preproduction": {"RBsimple", "RBrigour"}, "production": {"default"}}
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
RUNTIME_FIELDS = {"imin": 0, "irest": Placeholder("irest"), "ntx": Placeholder("ntx"), "nstlim": Placeholder("nstlim")}


@dataclass
class Step:
    kind: str = "md"
    values: dict[str, Any] = field(default_factory=dict)
    reference: str | None = None
    ramp: tuple[Any, Any] | None = None
    id: str = field(default_factory=lambda: uuid4().hex)
    name: str = ""
    description: str | None = None

    @property
    def filename_label(self) -> str:
        return self.name or self.kind


@dataclass
class Protocol:
    kind: str
    steps: list[Step] = field(default_factory=list)
    name: str = ""
    description: str = ""
    revision: str | None = None

    def validate(self) -> None:
        if self.kind not in BUILTINS:
            raise ValueError(f"Unknown protocol type {self.kind!r}")
        if self.kind == "production" and (len(self.steps) != 1 or self.steps[0].kind != "md"):
            raise ValueError("Production requires exactly one MD step")
        if not self.steps:
            raise ValueError("Add a step before saving")
        earlier = set()
        for index, step in enumerate(self.steps, 1):
            values = step.values
            if step.kind not in {"min", "md"} or step.id in earlier:
                raise ValueError(f"Invalid step {index}")
            if not NAME.fullmatch(step.filename_label):
                raise ValueError(f"Invalid name for step {index}")
            if step.description is not None and (
                not step.description.strip() or any(ord(char) < 32 and char != "\n" for char in step.description)
            ):
                raise ValueError(f"Invalid description for step {index}")
            if step.kind == "md" and float(values.get("dt", 0)) <= 0:
                raise ValueError(f"Step {index} needs a positive dt")
            if step.kind == "min" and values.get("maxcyc", 0) <= 0:
                raise ValueError(f"Step {index} needs a positive maxcyc")
            if self.kind == "preproduction" and step.kind == "md" and values.get("nstlim", 0) <= 0:
                raise ValueError(f"Step {index} needs a positive nstlim")
            if step.kind == "min" and values.get("ntmin") == 1 and values.get("ncyc", 0) > values["maxcyc"]:
                raise ValueError(f"Step {index} ncyc exceeds maxcyc")
            if values.get("ntp", 0) > 0 and values.get("ntb") != 2:
                raise ValueError(f"Step {index} pressure scaling requires ntb=2")
            if values.get("baro_stochastic") == 1 and (
                step.kind != "md" or values.get("ntp", 0) <= 0 or values.get("barostat", 1) != 1
            ):
                raise ValueError(f"Step {index} stochastic rescaling requires MD pressure scaling with barostat=1")
            if values.get("ntp") == 3 and not values.get("csurften", 0):
                raise ValueError(f"Step {index} semi-isotropic pressure scaling requires a surface tension interface")
            if values.get("csurften", 0) and (
                step.kind != "md" or values.get("ntp") not in (2, 3) or values.get("ntb") != 2
            ):
                raise ValueError(f"Step {index} surface tension requires periodic MD with ntb=2 and ntp=2 or 3")
            if values.get("ilrt") == 1 and (step.kind != "md" or not values.get("lrtmask")):
                raise ValueError(f"Step {index} linear interaction energy requires an MD step and lrtmask")
            if values.get("irest") == 1 and self.kind == "preproduction":
                if index == 1 or self.steps[index - 2].kind != "md":
                    raise ValueError(f"Step {index} requires velocities from a preceding MD step")
            if values.get("ntr") == 1 and (not values.get("restraintmask") or "restraint_wt" not in values):
                raise ValueError(f"Step {index} needs a restraint mask and weight")
            if values.get("ntr") == 1 and self.kind == "preproduction" and not step.reference:
                raise ValueError(f"Choose a reference for step {index}")
            if step.reference == "previous" and not earlier:
                raise ValueError(f"Step {index} needs a previous step for its reference")
            if step.reference not in (None, "initial", "previous", "final") and step.reference not in earlier:
                raise ValueError(f"Step {index} refers to a missing or later step")
            if step.ramp is not None and not (self.kind == "preproduction" and step.kind == "md" and values.get("ntt", 0)):
                raise ValueError("Heating ramps require a preproduction MD step")
            if self.kind == "production" and values.get("ntwx", 0) <= 0:
                raise ValueError("Production requires a positive ntwx")
            if values.get("ntwx", 0) > 0 and values.get("ioutfm", 1) != 1:
                raise ValueError("Coordinate trajectories require NetCDF (ioutfm=1)")
            earlier.add(step.id)

    def inputs(self) -> dict[str, str]:
        self.validate()
        files = {}
        for index, step in enumerate(self.steps, 1):
            basename = input_name(self.kind, self.name, index, step.filename_label)
            values = {"imin": int(step.kind == "min"), **step.values}
            if self.kind == "production":
                values.update(RUNTIME_FIELDS)
            lines = [step.description or self.description, write_namelist("cntrl", values, template=True)]
            if step.ramp is not None:
                start, end = step.ramp
                values["nmropt"] = 1
                if values.get("irest", 0) == 0:
                    values.setdefault("tempi", start)
                values["temp0"] = end
                lines[1] = write_namelist("cntrl", values, template=True)
                lines.extend((
                    write_namelist("wt", {"type": "TEMP0", "istep1": 0, "istep2": values["nstlim"],
                                          "value1": start, "value2": end}, template=True),
                    write_namelist("wt", {"type": "END"}, template=True),
                ))
            files[basename] = "\n".join(lines).rstrip() + "\n"
        return files


def input_name(kind: str, name: str, index: int, step_type: str) -> str:
    prefix = "prod" if kind == "production" else "preprod"
    return f"{prefix}_{name}_{index:02d}_{step_type}.in"


def _protocol_path(kind: str, name: str) -> Path:
    if kind not in BUILTINS or not NAME.fullmatch(name):
        raise ValueError(f"Invalid protocol type or name {kind!r}/{name!r}")
    return ROOT / kind / name


_LIBRARY_LOCK = Lock()


@contextmanager
def _locked_library():
    """Keep readers out of the brief directory swap during an in-place edit."""
    digest = sha256(str(ROOT.resolve()).encode("utf-8")).hexdigest()
    lock_path = Path(gettempdir()) / f"prowaps-protocols-{digest}.lock"
    with _LIBRARY_LOCK, lock_path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            from msvcrt import LK_LOCK, LK_UNLCK, locking

            locking(stream.fileno(), LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                locking(stream.fileno(), LK_UNLCK, 1)
        else:
            from fcntl import LOCK_EX, LOCK_UN, flock

            flock(stream, LOCK_EX)
            try:
                yield
            finally:
                flock(stream, LOCK_UN)


def _protocol_names(kind: str) -> list[str]:
    parent = ROOT / kind
    paths = parent.iterdir() if parent.is_dir() else ()
    names = set()
    for path in paths:
        if path.name.startswith(".") and not path.name.endswith(".previous"):
            continue
        if (path / "amber.json").is_file():
            name = path.name.removeprefix(".").removesuffix(".previous") if path.name.startswith(".") else path.name
            if NAME.fullmatch(name):
                names.add(name)
    return sorted(names, key=str.casefold)


def protocol_names(kind: str) -> list[str]:
    if kind not in BUILTINS:
        raise ValueError(f"Unknown protocol type {kind!r}")
    with _locked_library():
        return _protocol_names(kind)


def read_protocol(kind: str, name: str) -> Protocol:
    with _locked_library():
        return _read_protocol(kind, name)


def _backup_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.previous")


def _read_protocol(kind: str, name: str) -> Protocol:
    path = _protocol_path(kind, name)
    if not path.exists():
        path = _backup_path(path)
    doc = json.loads((path / "amber.json").read_text(encoding="utf-8"))
    if doc.get("version") != 1:
        raise ValueError(f"Unsupported AMBER protocol format for {name}")
    steps = []
    descriptions = []
    for index, stage in enumerate(doc["steps"], 1):
        step_name = stage.get("name", "")
        mdin = path / input_name(kind, name, index, step_name or stage["kind"])
        title, values, weights = read_mdin(mdin.read_text(encoding="utf-8"))
        static = stage.get("values", {})
        values = {key: static.get(value.name, value) if isinstance(value, Placeholder) else value
                  for key, value in values.items()}
        values.pop("imin")
        if kind == "production":
            for key in RUNTIME_FIELDS:
                values.pop(key, None)
        ramp = None
        if weights:
            if len(weights) != 2 or tuple(w.get("type") for w in weights) != ("TEMP0", "END"):
                raise ValueError(f"Unsupported weight schedule in {mdin.name}")
            ramp = (weights[0]["value1"], weights[0]["value2"])
            values.pop("nmropt", None)
        description = title if title and title != doc.get("description") else None
        steps.append(Step(stage["kind"], values, stage.get("reference"), ramp, stage["id"],
                          name=step_name, description=description))
        descriptions.append(title)
    return Protocol(kind, steps, name, doc.get("description", descriptions[0] if descriptions else ""), doc["revision"])


def save_protocol(protocol: Protocol, *, edit: bool = False) -> list[Path]:
    protocol.validate()
    path = _protocol_path(protocol.kind, protocol.name)
    for name in BUILTINS[protocol.kind]:
        if name.casefold() == protocol.name.casefold():
            raise ValueError("Copy a built-in protocol under a new name")
    from .conditions import CONDITIONS
    from .presets import PREPROD_PRESETS

    registry = PREPROD_PRESETS if protocol.kind == "preproduction" else CONDITIONS
    if any(name.casefold() == protocol.name.casefold() for name in registry):
        raise ValueError("This name is already registered in Python")
    if not protocol.description.strip():
        raise ValueError("Enter a short protocol description")
    if any(ord(char) < 32 for char in protocol.description):
        raise ValueError("Use a single line for the protocol description")
    path.parent.mkdir(parents=True, exist_ok=True)
    with _locked_library():
        existing = next((name for name in _protocol_names(protocol.kind) if name.casefold() == path.name.casefold()), None)
        if edit and existing != path.name:
            raise ValueError("The protocol to edit is no longer available under this name")
        if not edit and (existing or path.exists()):
            raise ValueError("A protocol with this name already exists")
        if edit and _read_protocol(protocol.kind, protocol.name).revision != protocol.revision:
            raise ValueError("This protocol changed since it was opened")
        files = protocol.inputs()
        revision = uuid4().hex
        metadata = {"version": 1, "revision": revision, "description": protocol.description,
                    "steps": [{"id": step.id, "kind": step.kind, "reference": step.reference,
                               **({"name": step.name} if step.name else {})} for step in protocol.steps]}
        backup = _backup_path(path)
        with TemporaryDirectory(dir=path.parent, prefix=".protocol-") as scratch:
            staged = Path(scratch) / "staged"
            staged.mkdir()
            for name, text in files.items():
                (staged / name).write_text(text, encoding="utf-8")
            (staged / "amber.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            if edit and path.exists():
                if backup.exists():
                    backup.rename(Path(scratch) / "older")
                path.rename(backup)
            try:
                staged.rename(path)
            except BaseException:
                if edit:
                    backup.rename(path)
                raise
            if backup.exists():
                backup.rename(Path(scratch) / "retired")
        protocol.revision = revision
        return [*(path / name for name in files), path / "amber.json"]


def preproduction_stages(name: str) -> list[MDStage]:
    from .presets import PREPROD_PRESETS

    if name in PREPROD_PRESETS:
        return PREPROD_PRESETS[name]
    if name not in protocol_names("preproduction"):
        names = sorted(set(PREPROD_PRESETS) | set(protocol_names("preproduction")))
        raise ValueError(f"Unknown preproduction protocol {name!r}. Available: {', '.join(names)}")
    protocol = read_protocol("preproduction", name)
    files = protocol.inputs()
    stages = []
    for index, step in enumerate(protocol.steps, 1):
        reference = step.reference if step.values.get("ntr") == 1 else None
        if reference == "previous":
            reference = protocol.steps[index - 2].id
        filename = input_name(protocol.kind, name, index, step.filename_label)
        stages.append(MDStage(step.id, filename, step.kind, template_text=files[filename],
                              produces_trajectory=step.values.get("ntwx", 0) > 0, ref_stage=reference))
    return stages
