"""Durable JSON-Lines lifecycle record for an Experiment."""

from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from inspect import signature
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Mapping

from ..core import LayoutError, ensure_dir
from .layout import ExperimentLayout

current = ContextVar("command", default=None)
_mutex = threading.RLock()
_owner = threading.local()


@contextmanager
def writer(root):
    """Serialize publishers across threads and processes, including nested calls."""
    with _mutex:
        if getattr(_owner, "root", None) == root:
            yield
            return
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".prowaps.lock").open("a+b") as lock:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX)
            previous = getattr(_owner, "root", None)
            _owner.root = root
            try:
                yield
            finally:
                _owner.root = previous
                if os.name == "nt":
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def tracked(fn):
    @wraps(fn)
    def call(self, *args, **kw):
        bound = signature(fn).bind(self, *args, **kw)
        bound.apply_defaults()
        params = dict(bound.arguments)
        params.pop("self")
        inputs = {}
        if fn.__name__ == "runMD":
            from .sources import identity

            for system in self.subjects.systems(params["subjects"]):
                inputs[system.name] = identity(system.topology)
        if fn.__name__ == "extend":
            from .sources import original

            for sim in self.subjects.simulations(
                params["subjects"], require_trajectories=True
            ):
                inputs[sim.key] = original(self, sim)["id"]
        if params.get("pdb_source") is not None:
            from .sources import identity

            path = Path(params["pdb_source"]).resolve()
            params["pdb_source"] = path
            paths = sorted(path.glob("*.pdb")) if path.is_dir() else [path]
            inputs = {str(p): identity(p) for p in paths if p.is_file()}
        with self.log.command(fn.__name__, params, inputs):
            return fn(self, *args, **kw)

    return call


log = logging.getLogger(__name__)

_CORE_FIELDS = (
    "timestamp",
    "event",
    "message",
    "system",
    "simulation",
    "phase",
    "presets",
    "status",
    "duration_ns",
)


def _json_value(value: Any) -> Any:
    if hasattr(value, "search_path") and hasattr(value, "names"):
        return {
            "paths": _json_value(value.search_path),
            "residues": sorted(value.names),
        }
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, range)):
        return [_json_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class ExperimentLog:
    """Append, flush, and replay stable structured lifecycle events."""

    def __init__(self, layout: ExperimentLayout) -> None:
        self.layout = layout

    def add(self, message):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("expected a non-empty note")
        return self.record("note", message)

    def __getitem__(self, number):
        if number < 1:
            raise IndexError(number)
        entry = json.loads(
            self.layout.log_path.read_text(encoding="utf8").splitlines()[number - 1]
        )
        entry.setdefault("number", number)
        return entry

    @contextmanager
    def command(self, kind, arguments, inputs=None):
        with writer(self.layout.root):
            history = list(self.records())
            starts = [x for x in history if x["event"] == "command_started"]
            serial = 1 + max(
                (
                    int(x["command_id"][len(kind) :])
                    for x in starts
                    if x["kind"] == kind
                ),
                default=0,
            )
            key = f"{kind}{serial:02d}"
            args = _json_value(arguments)
            sources = _json_value(inputs)
            match = next(
                (
                    x
                    for x in starts
                    if x["kind"] == kind
                    and x["arguments"] == args
                    and x["inputs"] == sources
                    and list(x["inputs"] or []) == list(sources or [])
                ),
                None,
            )
            parent = current.get()
            message = f"{key}: {kind}"
            if match:
                outcome = next(
                    (
                        r["event"].removeprefix("command_")
                        for r in reversed(history)
                        if r.get("command_id") == match["command_id"]
                        and r["event"] in ("command_completed", "command_failed")
                    ),
                    "incomplete",
                )
                message += f" WARNING: repeat of experiment.log line {match['number']} ({match['command_id']}, {outcome})"
                log.warning(message)
            start = self.record(
                "command_started",
                message,
                command_id=key,
                kind=kind,
                arguments=args,
                inputs=sources,
                parent_id=parent.id if parent else None,
                repeat_of=match["number"] if match else None,
            )
            ctx = SimpleNamespace(id=key, entry=start)
            token = current.set(ctx)
            try:
                yield ctx
            except BaseException as exc:
                self.record("command_failed", f"{key}: {exc}", error=type(exc).__name__)
                raise
            else:
                self.record("command_completed", f"{key}: completed")
            finally:
                current.reset(token)

    def record(self, event, message, **fields):
        with writer(self.layout.root):
            path = self.layout.log_path
            data = path.read_bytes() if path.exists() else b""
            if data and not data.endswith(b"\n"):
                try:
                    json.loads(data.splitlines()[-1])
                except ValueError as exc:
                    raise LayoutError(
                        "repair truncated experiment.log before appending"
                    ) from exc
                with path.open("ab") as stream:
                    stream.write(b"\n")
            fields["number"] = len(data.splitlines()) + 1
            if current.get():
                fields.setdefault("command_id", current.get().id)
            return self._append(event, message, **fields)

    def _append(self, event: str, message: str, **fields: Any) -> dict[str, Any]:
        if not event:
            raise ValueError("log event must be non-empty")
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "message": message,
            "system": fields.pop("system", None),
            "simulation": fields.pop("simulation", fields.pop("sim", None)),
            "phase": fields.pop("phase", None),
            "presets": fields.pop("presets", None),
            "status": fields.pop("status", None),
            "duration_ns": fields.pop("duration_ns", None),
        }
        record.update({key: _json_value(value) for key, value in fields.items()})
        payload = {key: _json_value(record.get(key)) for key in _CORE_FIELDS}
        payload.update(
            {key: value for key, value in record.items() if key not in payload}
        )

        ensure_dir(self.layout.root)
        with self.layout.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return payload

    def records(self) -> Iterator[dict[str, Any]]:
        path = self.layout.log_path
        if not path.exists():
            return
        lines = path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                if index == len(lines):
                    log.warning("ignoring truncated final lifecycle record in %s", path)
                    return
                raise LayoutError(
                    f"invalid lifecycle record at {path}:{index}"
                ) from error
            if not isinstance(value, dict):
                raise LayoutError(
                    f"lifecycle record at {path}:{index} is not an object"
                )
            value.setdefault("number", index)
            yield value


__all__ = ["ExperimentLog"]
