"""The keyboard-driven AMBER protocol editor."""

from __future__ import annotations

import textwrap
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable
from uuid import uuid4

from .._builder.canvas import Canvas, Span, clip_line, side_by_side, window
from .._builder.display import display_backend
from .._builder.keys import Key, KeyEvent, parse
from ..core.units import compute_ns_per_frame, ns_to_steps
from .fields import (
    FIELDS, GB_FIELDS, GB_MODELS, PRESSURE_FIELDS, Field, numeric_limits,
    option_requirement, required_fields, suggested_ntc, unavailable,
)
from .field_help import FIELD_EXAMPLES, FIELD_HELP, NTC_TIMESTEPS
from .namelist import Placeholder
from .protocols import BUILTINS, NAME, Protocol, Step, protocol_names, read_protocol, save_protocol

Action = Callable[[], None]
SPECIAL_FIELDS = {
    "solvent_system": Field("Solvent system", "choice", 458),
    "ramp_mode": Field("Temperature schedule", "dimensionless", 468),
    "ramp_start": Field("Ramp start temperature", "K", 468, default=0.0, minimum=0),
    "reference": Field("Restraint reference structure", "coordinates", 436),
}
CONTROLLED = {"imin", "ntx", "nmropt"}


@dataclass
class Row:
    text: str
    action: Action
    bold: bool = False


@dataclass
class Menu:
    title: str
    rows: Callable[[], list[Row]]
    cursor: int = 0
    back: Action | None = None
    footer: str = ""
    field_name: str = ""


@dataclass
class Entry:
    title: str
    apply: Callable[[str], None]
    default: str = ""
    text: str = ""
    field_name: str = ""
    numeric: str = ""


class ProtocolBuilder:
    def __init__(self, engine: str | None):
        self.engine = engine
        self.running = True
        self.message = ""
        self.message_kind = "info"
        self.stack: list[Menu | Entry] = []
        self.draft: Protocol | None = None
        self.step: Step | None = None
        self.step_index: int | None = None
        self.original_step: Step | None = None
        self.solvent_system: str | None = None
        self.ramp_mode: bool | None = None
        self.ramp_start: object | None = None
        self.last_step_id: str | None = None
        self.editing = False
        self.dirty = False
        self.preview_ns: float | None = None
        self.wizard_anchor: int | None = None
        self.existing_omissions: set[str] = set()
        self.focus_right = False
        self.right_cursor = 0
        self.review_anchor: int | None = None
        self._placement = None
        self.close_requested = False
        self.written: list[Path] = []
        self.on_change: Callable[[ProtocolBuilder], None] | None = None
        self.server = None
        if engine is None:
            self.menu("Select engine", [Row("AMBER", self._select_kind)])
        elif not isinstance(engine, str) or engine.upper() != "AMBER":
            raise ValueError(f"Unsupported protocol format {engine!r}. Choose AMBER")
        else:
            self._select_kind()

    @property
    def state(self) -> ProtocolBuilder:
        """The minimum state the shared display backends inspect."""
        return self

    @property
    def page(self) -> Menu | Entry:
        return self.stack[-1]

    def menu(self, title: str, rows: list[Row] | Callable[[], list[Row]], **kwargs) -> None:
        self.stack.append(Menu(title, rows if callable(rows) else lambda: rows, **kwargs))

    def note(self, message: str, kind: str = "info") -> None:
        self.message, self.message_kind = message, kind

    def _pop(self) -> None:
        if len(self.stack) > 1:
            self.stack.pop()
        else:
            self._quit()

    def _confirm(self, title: str, proceed: Action, *, label: str = "Confirm") -> None:
        def confirmed() -> None:
            self.stack.pop()
            proceed()

        self.menu(title, [Row("Back", self._pop), Row(label, confirmed)])

    def _quit(self) -> None:
        def close() -> None:
            self.running = False

        if self.dirty or self.step is not None:
            self._confirm("Discard unsaved changes?", close, label="Discard")
        else:
            close()

    def _select_kind(self) -> None:
        self.menu("Choose protocol type", [
            Row("Preproduction", lambda: self._start("preproduction")),
            Row("Production", lambda: self._start("production")),
        ])

    def _start(self, kind: str) -> None:
        def choose(edit: bool) -> None:
            names = protocol_names(kind)
            if not names:
                self.note("There are no existing protocols")
                return
            self.menu("Edit existing" if edit else "Create new using existing as template", [
                Row(name, lambda name=name: self._open(kind, name, edit)) for name in names
            ])

        self.menu("Choose how to start", [
            Row("Create new from scratch", lambda: self._open(kind)),
            Row("Create new using existing as template", lambda: choose(False)),
            Row("Edit existing", lambda: choose(True)),
        ])

    def _open(self, kind: str, name: str | None = None, edit: bool = False) -> None:
        self.draft = read_protocol(kind, name) if name else Protocol(kind)
        self.editing = edit and name not in BUILTINS[kind]
        self.dirty = bool(name and not self.editing)
        self.preview_ns = None
        self.last_step_id = self.draft.steps[-1].id if self.draft.steps else None
        if not self.editing:
            self.draft.name = ""
        if edit and not self.editing:
            self.note("Save your edits to this built-in protocol under a new name.")
        if kind == "production":
            if self.draft.steps:
                self._open_step(self.draft.steps[0], 0)
            else:
                self._open_step(Step())
            return
        self.menu("Protocol steps", self._step_rows, back=self._leave_draft)
        if not self.draft.steps:
            self._new_step()

    def _leave_draft(self) -> None:
        def discard() -> None:
            self.draft = None
            self.dirty = False
            self._pop()

        if self.dirty:
            self._confirm("Discard unsaved changes?", discard, label="Discard")
        else:
            discard()

    def _step_rows(self) -> list[Row]:
        assert self.draft is not None
        rows = [Row(self._step_label(index), lambda index=index: self._step_menu(index))
                for index in range(len(self.draft.steps))]
        if self.draft.kind == "preproduction" or not self.draft.steps:
            rows.append(Row("Add step", self._add_step))
        if self.draft.steps:
            rows.append(Row("Done", self._finish))
        return rows

    def _step_label(self, index: int) -> str:
        return self._named_step(index, self.draft.steps[index])

    @staticmethod
    def _named_step(index: int, step: Step) -> str:
        kind = step.name or ("Minimization" if step.kind == "min" else "MD")
        if step.ramp is not None:
            kind += " / Heating ramp"
        return f"Step {index + 1}   {kind}"

    def _step_menu(self, index: int) -> None:
        assert self.draft is not None

        def open_action(action: Action) -> None:
            self._pop()
            action()

        rows = [Row("Edit", lambda: open_action(lambda: self._open_step(self.draft.steps[index], index)))]
        if self.draft.kind == "preproduction":
            rows.extend((
                Row("Move", lambda: open_action(lambda: self._place(deepcopy(self.draft.steps), index, new=False))),
                Row("Use as template", lambda: open_action(lambda: self._template(index))),
                Row("Delete", lambda: self._confirm("Delete step?", lambda: open_action(lambda: self._delete(index)),
                                                   label="Delete")),
            ))
        self.menu(self._step_label(index), rows)

    def _add_step(self) -> None:
        if not self.draft.steps:
            self._new_step()
            return
        previous = next((i for i, step in enumerate(self.draft.steps) if step.id == self.last_step_id),
                        len(self.draft.steps) - 1)

        def start(task: Action) -> None:
            self._pop()
            task()

        self.menu("Add step", [
            Row("Use previous step as template", lambda: start(lambda: self._template(previous))),
            Row("Make new step from scratch", lambda: start(self._new_step)),
        ])

    def _new_step(self) -> None:
        if self.draft.kind == "production":
            self._open_step(Step())
            return

        def select(kind: str) -> None:
            self._pop()
            self._open_step(Step(kind))

        self.menu("Choose step type", [
            Row("Minimization", lambda: select("min")),
            Row("MD", lambda: select("md")),
        ])

    def _template(self, index: int) -> None:
        step = deepcopy(self.draft.steps[index])
        step.id = uuid4().hex
        self._open_step(step, guided=False)

    def _open_step(self, step: Step, index: int | None = None, *, guided: bool = True) -> None:
        self._load_step(step, index)
        title = "Production variables" if self.draft.kind == "production" else "Step variables"
        self.menu(title, self._variable_rows, back=self._leave_step)
        if not step.values and guided:
            self._begin_wizard()

    def _load_step(self, step: Step, index: int | None) -> None:
        self.step = deepcopy(step)
        self.original_step = deepcopy(step) if index is not None else None
        self.step_index = index
        self.solvent_system = None
        if step.values:
            self.solvent_system = "implicit" if step.values.get("igb") in GB_MODELS | {10} else "explicit"
        self.ramp_mode = step.ramp is not None if step.values and self.draft.kind == "preproduction" else None
        self.ramp_start = step.ramp[0] if step.ramp is not None else None
        self.right_cursor = 0
        self.existing_omissions = set()
        if step.values:
            self.existing_omissions = set(self._missing())

    def _leave_step(self) -> None:
        def discard() -> None:
            self.step = None
            self.focus_right = False
            self.wizard_anchor = None
            if self.draft.kind == "production":
                self.dirty = False
                self._leave_draft()
            else:
                self._pop()

        original_ramp = self.original_step.ramp if self.original_step is not None else None
        if (self.draft.kind == "production" and self.dirty
                or self.step != self.original_step or self._draft_ramp() != original_ramp):
            self._confirm("Discard step changes?", discard, label="Discard")
        else:
            discard()

    def _required(self) -> list[str]:
        return required_fields(self.draft.kind, self.step.kind, self.step.values, self.ramp_mode,
                               solvent_system=self.solvent_system)

    def _missing(self) -> list[str]:
        special = {
            "reference": self.step.reference,
            "solvent_system": self.solvent_system,
            "ramp_mode": self.ramp_mode,
            "ramp_start": self.ramp_start,
        }
        return [key for key in self._required() if key not in self.existing_omissions
                and (special[key] is None if key in special else key not in self.step.values)]

    def _variable_rows(self) -> list[Row]:
        rows = [*self._entered_rows(), Row("Edit step name", self._rename_step),
                Row("Add more variables", self._optional)]
        if self.draft.kind == "production":
            rows.append(Row("Preview duration", self._preview_duration))
        return [*rows, Row("Done", self._save_step)]

    def _rename_step(self, then: Action | None = None) -> None:
        def record(text: str) -> None:
            if not NAME.fullmatch(text):
                raise ValueError("Use letters, numbers and underscores, starting with a letter")
            self.step.name = "" if text == self.step.kind else text
            self._pop()
            if then:
                then()

        self.stack.append(Entry("Edit step name", record, self.step.filename_label))

    def _entered_rows(self) -> list[Row]:
        fields = []
        if self.solvent_system is not None:
            fields.append(Row(f"Solvent system   {self.solvent_system.title()}",
                              lambda: self._field_actions("solvent_system")))
        for name, value in self.step.values.items():
            if name in CONTROLLED or not self._visible_field(name):
                continue
            meta = self._field(name)
            fields.append(Row(f"{name} = {self._format(value)} [{meta.unit}]", lambda name=name: self._field_actions(name)))
        if self.draft.kind == "preproduction" and self.ramp_mode is not None and self.step.values.get("ntt", 0) != 0:
            fields.append(Row(f"Schedule   {'Linear ramp' if self.ramp_mode else 'Fixed'}", lambda: self._field_actions("ramp_mode")))
        if self.ramp_mode and self.ramp_start is not None:
            fields.append(Row(f"Ramp start = {self._format(self.ramp_start)} [K]", lambda: self._field_actions("ramp_start")))
        if self.step.reference:
            fields.append(Row(f"Reference   {self._ref_label(self.step.reference)}", lambda: self._field_actions("reference")))
        return fields

    def _field_actions(self, name: str) -> None:
        def edit() -> None:
            self._pop()
            self.focus_right = False
            self._prompt_field(name)

        def remove() -> None:
            self._pop()
            self._set_field(name, None, remove=True)

        rows = [Row("Edit", edit)]
        if name not in {*self._required(), *SPECIAL_FIELDS}:
            rows.append(Row("Remove", remove))
        self.focus_right = False
        self.menu(name, rows)

    def _optional(self) -> None:
        rows = []
        for name, meta in FIELDS.items():
            if name in self.step.values or not self._visible_field(name):
                continue
            reason = unavailable(name, self.draft.kind)
            if name in CONTROLLED:
                reason = reason or "Set by the step type or a dependent field"
            if name in GB_FIELDS and self.solvent_system != "implicit":
                reason = reason or "Choose Implicit in Solvent system"
            if self.solvent_system == "implicit" and name in PRESSURE_FIELDS:
                reason = reason or "Implicit solvent uses nonperiodic conditions"
            if name == "baro_stochastic" and (
                self.step.values.get("ntp", 0) <= 0 or self.step.values.get("barostat") != 1
            ):
                reason = reason or "Requires pressure scaling with barostat=1"
            if name == "ncyc" and self.step.values.get("ntmin", 1) != 1:
                reason = "Applies when minimization switches from steepest descent to conjugate gradient"
            label = f"{name}   {meta.label}"
            if reason:
                rows.append(Row(f"{label}   ({reason})", lambda reason=reason: self.note(reason)))
            else:
                rows.append(Row(label, lambda name=name: self._prompt_field(name)))
        self.menu("Add more variables", rows or [Row("Back", self._pop)])

    def _visible_field(self, name: str) -> bool:
        if name in {"ntmin", "maxcyc", "ncyc", "drms"}:
            return self.step.kind == "min"
        if name in {"ramp_mode", "ramp_start", "reference"}:
            return self.draft.kind == "preproduction"
        if name == "nmropt" or (self.draft.kind == "production" and name in {"imin", "nstlim", "irest", "ntx"}):
            return False
        if self.step.kind == "min":
            return name not in PRESSURE_FIELDS | {
                "dt", "nstlim", "irest", "ntx", "ntt", "temp0", "tempi", "gamma_ln", "tautp", "vrand",
                "ntwr", "ntwx", "ioutfm", "ig", "ilrt", "lrtmask", "ischeme", "ithermostat", "therm_par",
            }
        return True

    def _begin_wizard(self) -> None:
        self.wizard_anchor = len(self.stack)
        self._advance_wizard()

    def _advance_wizard(self) -> None:
        missing = self._missing()
        if not missing:
            del self.stack[self.wizard_anchor:]
            self.wizard_anchor = None
            if self.review_anchor is not None:
                self._save_step()
            return
        self._prompt_field(missing[0])

    @staticmethod
    def _field(name: str) -> Field:
        return FIELDS.get(name, SPECIAL_FIELDS.get(name, Field(name, "AMBER input", 0, "literal")))

    def _prompt_field(self, name: str) -> None:
        meta = self._field(name)
        title = f"{name} [{meta.unit}]   {meta.label}"
        if meta.page:
            title += f"   Ref p. {meta.page}"
        if name == "reference":
            self._references(title)
            return
        if name == "solvent_system":
            self.menu(title, [
                Row("Explicit", lambda: self._set_field(name, "explicit")),
                Row("Implicit", lambda: self._set_field(name, "implicit")),
            ], cursor=int(self.solvent_system == "implicit"), field_name=name)
            return
        if name == "ramp_mode":
            self.menu(title, [
                Row("Fixed target", lambda: self._set_field(name, False)),
                Row("Linear heating ramp", lambda: self._set_field(name, True)),
            ], cursor=int(bool(self.ramp_mode)), field_name=name)
            return
        current = self.ramp_start if name == "ramp_start" else self.step.values.get(name)
        fallback = meta.default
        recommended = suggested_ntc(self.step.values.get("dt")) if name == "ntc" else None
        if name == "ntf":
            constraint = self.step.values.get("ntc")
            recommended = constraint if constraint in (1, 2, 3) else None
        if recommended is not None:
            fallback = recommended
        elif name == "ncyc":
            fallback = min(self.step.values.get("maxcyc", fallback), fallback)
        options = meta.options
        if name == "igb":
            options = tuple(option for option in options if option[0] in GB_MODELS | {10})
        if options:
            rows = []
            for value, label in options:
                reason = option_requirement(name, value, self.step.kind)
                if name == "ntb" and value != 0 and self.solvent_system == "implicit":
                    reason = "Implicit solvent uses nonperiodic boundaries"
                if name == "csurften" and value == 0 and self.step.values.get("ntp") == 3:
                    reason = "Semi-isotropic pressure scaling requires a surface tension interface"
                if name == "irest" and value == 1 and (
                    self._active_index() == 0 or self.draft.steps[self._active_index() - 1].kind != "md"
                ):
                    reason = "Requires a preceding MD step with velocities"
                text = f"{value}   {label}"
                bold = name == "ntf" and value == recommended and value in (1, 2)
                if name == "ntc":
                    if value == recommended:
                        text += "   (Suggested for dt)"
                    text += f"   [{NTC_TIMESTEPS[value]}]"
                if name == "ntf" and value in (1, 2, 3):
                    text += f"   [for ntc={value}]"
                if reason:
                    rows.append(Row(f"{text}   ({reason})", lambda reason=reason: self.note(reason)))
                else:
                    rows.append(Row(text, lambda value=value: self._set_field(name, value), bold=bold))
            cursor = next((i for i, (value, _) in enumerate(options)
                           if value == (current if current is not None else fallback)), 0)
            self.menu(title, rows, cursor=cursor, field_name=name)
        else:
            def record(text: str) -> None:
                if isinstance(current, Placeholder) and text == self._format(current):
                    self._set_field(name, current)
                else:
                    self._set_field(name, meta.parse(text))

            self.stack.append(Entry(title, record, self._format(current if current is not None else fallback),
                                    field_name=name, numeric=meta.kind if meta.kind in {"integer", "real"} else ""))

    def _active_index(self) -> int:
        return len(self.draft.steps) if self.step_index is None else self.step_index

    def _ref_label(self, reference: str) -> str:
        fixed = {"initial": "Input coordinate file", "previous": f"Previous step (step {self._active_index()} output)",
                 "final": "Final preproduction restart"}
        if reference in fixed:
            return fixed[reference]
        return next((f"Step {i} output" for i, step in enumerate(self.draft.steps, 1) if step.id == reference), reference)

    def _references(self, title: str) -> None:
        index = self._active_index()
        refs = (["previous", "initial"] if index else ["initial"])
        refs.extend(step.id for step in self.draft.steps[:max(index - 1, 0)])
        current = self.step.reference
        retained = current not in refs and any(step.id == current for step in self.draft.steps[:index])
        if retained:
            refs.append(current)
        rows = []
        for ref in refs:
            label = self._ref_label(ref)
            if retained and ref == current:
                label += " (current fixed reference)"
            rows.append(Row(label, lambda ref=ref: self._set_field("reference", ref)))
        self.menu(title, rows, cursor=refs.index(current) if current in refs else 0, field_name="reference")

    def _set_field(self, name: str, value, *, remove: bool = False) -> None:
        old = set(self._required())
        trial = deepcopy(self.step)
        ramp_mode, ramp_start = self.ramp_mode, self.ramp_start
        solvent_system = self.solvent_system
        replaced = set()
        if name == "solvent_system":
            solvent_system = value
            if value != self.solvent_system:
                if value == "implicit":
                    replaced = PRESSURE_FIELDS & trial.values.keys()
                    if trial.values.get("ntb", 0) != 0:
                        replaced.add("ntb")
                    if "igb" in trial.values and trial.values["igb"] not in GB_MODELS | {10}:
                        replaced.add("igb")
                else:
                    replaced = GB_FIELDS & trial.values.keys()
                    if self.solvent_system == "implicit":
                        replaced.add("ntb")
                for key in replaced:
                    trial.values.pop(key, None)
            if value == "implicit":
                trial.values["ntb"] = 0
        elif name == "ramp_mode":
            ramp_mode = value
            if not value:
                ramp_start = None
        elif name == "ramp_start":
            ramp_start = value
        elif name == "reference":
            trial.reference = value
        elif remove:
            trial.values.pop(name)
        else:
            trial.values[name] = value
            if name == "irest":
                trial.values["ntx"] = 5 if value else 1
            if name == "ntt" and value == 0:
                ramp_mode, ramp_start = None, None
        new = set(required_fields(self.draft.kind, trial.kind, trial.values, ramp_mode,
                                  solvent_system=solvent_system))
        obsolete = (old - new) & trial.values.keys()
        if name == "solvent_system" and solvent_system == "implicit":
            obsolete.discard("ntb")
        if name == "ntwx" and self.draft.kind == "production" and value == 0:
            raise ValueError("Production requires a positive ntwx")
        if name == "ntr" and trial.reference and value != 1:
            obsolete.add("reference")
        if self.ramp_start is not None and ramp_start is None:
            obsolete.add("ramp_start")

        def apply() -> None:
            for key in obsolete - {"reference", "ramp_start"}:
                trial.values.pop(key, None)
            if trial.values.get("ntr") != 1:
                trial.reference = None
            self.existing_omissions.difference_update(new - old)
            self.step, self.ramp_mode, self.ramp_start = trial, ramp_mode, ramp_start
            self.solvent_system = solvent_system
            if self.wizard_anchor is not None:
                self._advance_wizard()
            else:
                while getattr(self.page, "field_name", "") == name or self.page.title == "Add more variables":
                    self._pop()
                if self._missing():
                    self._begin_wizard()
                elif self.review_anchor is not None:
                    self._save_step()

        changes = obsolete | replaced
        if changes and (self.wizard_anchor is None or name == "solvent_system"):
            self._confirm("Clear dependent values?", apply, label="Clear " + ", ".join(sorted(changes)))
        else:
            apply()

    def _draft_ramp(self):
        if self.ramp_mode:
            return self.ramp_start, self.step.values.get("temp0")
        return None

    def _save_step(self) -> None:
        if self._missing():
            self._begin_wizard()
            return
        step = self.step
        step.ramp = self._draft_ramp()
        steps = list(self.draft.steps)
        if self.step_index is None:
            steps.append(step)
            index = len(steps) - 1
        else:
            index = self.step_index
            steps[index] = step
        candidate = Protocol(self.draft.kind, steps)
        candidate.validate()
        new = self.step_index is None
        self.focus_right = False
        if self.review_anchor is not None:
            self.draft.steps = steps
            self.dirty = True
            self._close_review_edit()
            return
        if self.draft.kind == "production":
            self.draft.steps = steps
            self.step_index = index
            self.dirty = True
            self._finish()
            return
        if new and self.draft.kind == "preproduction":
            self._rename_step(lambda: self._place(steps, index, new=True))
        else:
            self._pop()
            self._accept_steps(steps, index, new=new)

    def _place(self, steps: list[Step], index: int, *, new: bool) -> None:
        title = "Confirm new step position" if new else "Confirm step position"

        def accept() -> None:
            Protocol(self.draft.kind, steps).validate()
            self._pop()
            self._placement = None
            if new:
                self._pop()
            self._accept_steps(steps, page.cursor, new=new)

        self.menu(title, lambda: [Row(f"Step {i + 1}   {step.filename_label}", accept)
                                 for i, step in enumerate(steps)],
                  cursor=index, footer="Up/Down: move   Enter: confirm   Backspace: back")
        page = self.page
        self._placement = (page, steps)

        def cancel() -> None:
            self._pop()
            self._placement = None

        page.back = cancel

    def _accept_steps(self, steps: list[Step], index: int, *, new: bool) -> None:
        self.draft.steps = steps
        if new:
            self.last_step_id = steps[index].id
        self.step, self.original_step = None, None
        self.dirty = True
        self.page.cursor = index

    def _delete(self, index: int) -> None:
        steps = [step for i, step in enumerate(self.draft.steps) if i != index]
        if steps:
            Protocol(self.draft.kind, steps).validate()
        self._accept_steps(steps, min(index, len(steps)), new=False)

    def _preview_duration(self) -> None:
        def record(text: str) -> None:
            self.preview_ns = float(Field("Duration", "ns", 0, positive=True).parse(text))
            self._pop()

        self.stack.append(Entry("Preview duration [ns]", record, self._format(self.preview_ns), numeric="real"))

    def _finish(self) -> None:
        self.draft.validate()

        def description(text: str) -> None:
            if not text.strip():
                raise ValueError("Enter a short protocol description")
            self.draft.description = text.strip()
            self._review()

        def name(text: str) -> None:
            if not NAME.fullmatch(text):
                raise ValueError("Use letters, numbers and underscores, starting with a letter")
            self.draft.name = text
            self.stack.append(Entry("Protocol description", description, self.draft.description))

        if self.editing:
            self.stack.append(Entry("Protocol description", description, self.draft.description))
        else:
            self.stack.append(Entry("Protocol name", name, self.draft.name))

    def _review(self) -> None:
        def save() -> None:
            files = save_protocol(self.draft, edit=self.editing)
            self.written = [*self.written, *files]
            self.dirty = False
            self.step = None
            self.stack.clear()
            self.menu(f"Protocol '{self.draft.name}' written.", [
                Row("Make another protocol", restart),
                Row("Close tab", close),
            ], back=lambda: None)

        def restart() -> None:
            written = self.written
            on_change, server = self.on_change, self.server
            self.__init__(self.engine)
            self.written, self.on_change, self.server = written, on_change, server

        def close() -> None:
            self.close_requested = True
            self.running = False

        def rows() -> list[Row]:
            return [*(Row(name, lambda i=i, name=name: self._review_input(i, name))
                      for i, name in enumerate(self.draft.inputs())), Row("Save protocol", save)]

        self.menu("Review AMBER inputs", rows)

    def _review_input(self, index: int, filename: str) -> None:
        def rows() -> list[Row]:
            step = self.draft.steps[index]
            result = []
            block = ""
            description_lines = len((step.description or self.draft.description).splitlines())
            for line_number, line in enumerate(self.draft.inputs()[filename].splitlines()):
                stripped = line.strip()
                field, equals, _ = stripped.partition("=")
                action = self._review_read_only
                if line_number < description_lines:
                    action = partial(self._edit_description, index)
                elif stripped.startswith("&"):
                    block = stripped
                elif stripped == "/":
                    block = ""
                elif equals and block == "&cntrl" and field in step.values and field not in CONTROLLED:
                    action = partial(self._edit_review_field, index, field)
                elif equals and block == "&wt" and step.ramp is not None and field in {"value1", "value2"}:
                    target = "ramp_start" if field == "value1" else "temp0"
                    action = partial(self._edit_review_field, index, target)
                result.append(Row(line or " ", action))
            return result

        self.menu(filename, rows)

    def _edit_description(self, index: int) -> None:
        step = self.draft.steps[index]

        def record(text: str) -> None:
            if not text.strip() or any(ord(char) < 32 for char in text):
                raise ValueError("Enter a single line for the file description")
            step.description = text.strip()
            self.dirty = True
            self._pop()

        description = " ".join((step.description or self.draft.description).splitlines())
        self.stack.append(Entry("File description", record, description))

    def _review_read_only(self) -> None:
        self.note("This line is generated and cannot be edited here.", "error")

    def _edit_review_field(self, index: int, field: str) -> None:
        self.review_anchor = len(self.stack)
        self._open_step(self.draft.steps[index], index, guided=False)
        if not self._visible_field(field):
            self._close_review_edit()
            self._review_read_only()
            return
        self._prompt_field(field)

    def _close_review_edit(self) -> None:
        del self.stack[self.review_anchor:]
        self.review_anchor = None
        self.wizard_anchor = None
        if self.draft.kind == "production":
            self._load_step(self.draft.steps[0], 0)
        else:
            self.step = self.original_step = None

    @staticmethod
    def _format(value) -> str:
        if value is None:
            return ""
        if isinstance(value, Placeholder):
            return f"runtime {value.name}"
        return str(value)

    def _preview_lines(self) -> list[str]:
        step = self.step
        if step is None and self.draft and self.draft.kind == "production" and self.draft.steps:
            step = self.draft.steps[0]
        if step is None or step.kind != "md":
            return []
        values = dict(step.values)
        page = self.page
        if isinstance(page, Entry) and page.field_name in ("dt", "nstlim", "ntwx"):
            try:
                values[page.field_name] = FIELDS[page.field_name].parse(page.text or page.default)
            except ValueError:
                values.pop(page.field_name, None)
        timestep, count, interval = (values.get(key) for key in ("dt", "nstlim", "ntwx"))
        if not isinstance(timestep, (int, float)) or timestep <= 0:
            return []
        lines = []
        if self.draft.kind == "production" and self.preview_ns:
            count = ns_to_steps(self.preview_ns, timestep)
        if count is not None:
            duration_ps = count * timestep
            lines.append(f"nstlim {count:,} steps × dt {timestep:g} ps/step = "
                         f"{duration_ps:g} ps ({duration_ps / 1000:g} ns)")
        if interval:
            lines.append(f"ntwx {interval:,} steps × dt {timestep:g} ps = {compute_ns_per_frame(timestep, interval):g} ns/frame")
            if count is not None:
                lines.append(f"nstlim {count:,} ÷ ntwx {interval:,} = {count // interval:,} scheduled frames")
        elif interval == 0:
            lines.append("ntwx 0   Coordinate trajectory disabled")
        return lines

    def frame(self, width: int = 92, height: int = 30) -> Canvas:
        page = self.page
        right_rows = self._entered_rows() if self.step is not None else []
        split = width >= 72 and self.step is not None and bool(getattr(page, "field_name", ""))
        left_width = width // 2 if split else width
        footer = page.footer if isinstance(page, Menu) and page.footer else "Up/Down: navigate   Enter: select   Backspace: back"
        preview = self._preview_lines()
        field_name = getattr(page, "field_name", "")
        guidance = self._guidance(field_name)
        help_rows = textwrap.wrap(guidance, max(15, left_width))
        example = self._example(field_name)
        if example:
            help_rows.extend(textwrap.wrap(f"Example: {example}", max(15, left_width)))
        if field_name in {"ramp_mode", "ramp_start"}:
            help_rows.extend(textwrap.wrap(self._previous_temperature(), max(15, left_width)))
        limits = numeric_limits(self._field(field_name)) if isinstance(page, Entry) and field_name else ()
        if isinstance(page, Menu):
            rows = page.rows()
            page.cursor = min(page.cursor, max(len(rows) - 1, 0))
            left = self._menu_lines(page, rows, left_width, max(height - len(help_rows) - 5, 3))
        else:
            left = [[Span(page.text or ("" if page.numeric else page.default) or " ", invert=True)]]
            if page.numeric and page.default:
                left.append([Span(f"Default: {page.default}", dim=True)])
            left.extend([Span(limit, dim=True)] for limit in limits)
        if help_rows:
            left.append([])
            left.extend([Span(line, dim=True)] for line in help_rows)
        right = [[Span("Entered variables", bold=True)]]
        show_duration = field_name == "nstlim" and preview and preview[0].startswith("nstlim ")
        if show_duration and split:
            expression, _, result = preview[0].partition(" = ")
            right_width = width - left_width - 3
            duration = textwrap.wrap(expression, right_width) + textwrap.wrap(f"= {result}", right_width)
            right = [[Span(line, bold=True)] for line in duration] + right
            preview = preview[1:]
        elif show_duration:
            left[1:1] = [[Span(line, bold=True)] for line in textwrap.wrap(preview[0], width)]
            preview = preview[1:]
        if split or self.focus_right:
            right.extend([Span(right_rows[i].text, invert=self.focus_right and i == self.right_cursor)]
                         for i in window(self.right_cursor, len(right_rows), max(height - len(right) - 6, 3)))
        if split:
            lines = side_by_side(left, right, left_width)
        elif self.focus_right:
            lines = right
        else:
            lines = left
        if preview:
            lines = [*lines, [], *[[Span(line, dim=True)] for line in preview]]
        return Canvas("AMBER protocol builder", subtitle=page.title, lines=[clip_line(line, width) for line in lines],
                      footer=[footer], message=self.message, message_kind=self.message_kind)

    def _menu_lines(self, page: Menu, rows: list[Row], width: int, height: int):
        lines = []
        selected_start = 0
        for i, row in enumerate(rows):
            if i == page.cursor:
                selected_start = len(lines)
            parts = textwrap.wrap(row.text, width) or [""]
            lines.extend([Span(part, bold=row.bold, invert=i == page.cursor and not self.focus_right)]
                         for part in parts)
        return [lines[i] for i in window(selected_start, len(lines), height)]

    def _example(self, name: str) -> str:
        example = FIELD_EXAMPLES.get(name)
        if example is None:
            return ""
        values = self.step.values
        matches = {
            "dt": self.step.kind == "md",
            "maxcyc": values.get("ntmin", 1) == 1,
            "ncyc": values.get("ntmin", 1) == 1,
            "restraintmask": values.get("ntr") == 1,
            "restraint_wt": values.get("ntr") == 1,
            "ramp_start": self.ramp_mode,
            "saltcon": values.get("igb") in GB_MODELS,
            "pres0": values.get("ntp", 0) > 0,
            "taup": values.get("ntp", 0) > 0 and values.get("barostat", 1) == 1,
            "mcbarint": values.get("ntp", 0) > 0 and values.get("barostat") == 2,
            "temp0": values.get("ntt", 0) != 0,
            "tempi": values.get("irest", 0) == 0 and not self.ramp_mode,
            "gamma_ln": values.get("ntt") == 3,
            "tautp": values.get("ntt") == 1,
        }
        if not matches.get(name, True):
            return ""
        if name in {"ntpr", "ntwr"}:
            if "dt" not in values:
                return ""
            output = "progress reports" if name == "ntpr" else "checkpoint writes"
            return example.replace("writes.", f"{output}.")
        return example

    def _guidance(self, name: str) -> str:
        if not name:
            return ""
        guidance = FIELD_HELP.get(name)
        if name == "ntc" and self.step.values.get("dt", 0) > 0.002:
            guidance = guidance.replace(
                "See Amber26, pp. 437 and 442.",
                "Above 0.002 ps, check whether the topology uses hydrogen mass repartitioning. "
                "See Amber26, pp. 437 and 442.",
            )
        if name == "ncyc" and "maxcyc" in self.step.values:
            guidance += f" maxcyc is {self.step.values['maxcyc']} cycles."
        if name == "restraintmask" and "dt" in self.step.values:
            guidance += f" Current dt is {self.step.values['dt']:g} ps."
        if guidance:
            return guidance
        field = self._field(name)
        return f"See Amber26, p. {field.page}, for how {name} is used." if field.page else ""

    def _previous_temperature(self) -> str:
        index = self._active_index()
        if index == 0:
            return "Previous step temperature: none (first step)."
        previous = self.draft.steps[index - 1]
        if previous.kind == "min":
            return f"Previous step temperature: none (step {index} is minimization)."
        if previous.ramp is not None:
            return f"Previous step temperature: {self._format(previous.ramp[1])} K (step {index} ramp target)."
        if previous.values.get("ntt", 0) and "temp0" in previous.values:
            return f"Previous step temperature: {self._format(previous.values['temp0'])} K (step {index} target)."
        return f"Previous step temperature: no target set for step {index}."

    def send(self, event: KeyEvent) -> None:
        if not self.running:
            return
        self.note("")
        try:
            self._send(event)
        except (ValueError, OSError) as error:
            self.note(str(error), "error")

    def _send(self, event: KeyEvent) -> None:
        page, key = self.page, event.key
        if key is Key.ESCAPE or (key is Key.BACKSPACE and (not isinstance(page, Entry) or not page.text)):
            if self.focus_right:
                self.focus_right = False
            elif self.review_anchor is not None and len(self.stack) <= self.review_anchor + 2:
                self._close_review_edit()
            elif isinstance(page, Menu) and page.back:
                page.back()
            else:
                if self.wizard_anchor is not None and len(self.stack) == self.wizard_anchor + 1:
                    self.wizard_anchor = None
                self._pop()
            return
        if self.step is not None and getattr(page, "field_name", "") and key in (Key.LEFT, Key.RIGHT):
            self.focus_right = key is Key.RIGHT and bool(self._entered_rows())
            return
        if self.focus_right:
            rows = self._entered_rows()
            if rows and key in (Key.UP, Key.DOWN):
                self.right_cursor = (self.right_cursor + (1 if key is Key.DOWN else -1)) % len(rows)
            elif key is Key.ENTER and rows:
                rows[self.right_cursor % len(rows)].action()
            return
        if isinstance(page, Entry):
            if key is Key.ENTER:
                page.apply(page.text or page.default)
            elif key is Key.BACKSPACE:
                page.text = page.text[:-1]
            elif event.is_text:
                alphabet = "0123456789+-" if page.numeric == "integer" else "0123456789+-."
                if not page.numeric or event.text in alphabet:
                    page.text += event.text
            return
        rows = page.rows()
        if key in (Key.UP, Key.DOWN) and rows:
            increment = 1 if key is Key.DOWN else -1
            placement = getattr(self, "_placement", None)
            if placement is not None and placement[0] is page:
                target = min(max(page.cursor + increment, 0), len(rows) - 1)
                steps = placement[1]
                steps.insert(target, steps.pop(page.cursor))
                page.cursor = target
            else:
                page.cursor = (page.cursor + increment) % len(rows)
        elif key is Key.ENTER and rows:
            rows[min(page.cursor, len(rows) - 1)].action()
        elif event.text.lower() == "q":
            self._quit()

    def press(self, keys: str) -> ProtocolBuilder:
        for event in parse(keys):
            self.send(event)
        if self.on_change is not None:
            self.on_change(self)
        return self


def protocol_builder(engine: str | None = None, *, backend: str | None = None, keys: str | None = None):
    """Open the protocol editor, or replay keyboard events with ``keys``."""
    runner = ProtocolBuilder(engine)
    if keys is not None:
        return runner.press(keys)
    display, blocking = display_backend(backend)
    display(runner)
    return runner.written if blocking else runner
