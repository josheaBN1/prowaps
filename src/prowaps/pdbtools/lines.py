"""Layer 2: the two naive primitives every PDB editor is built from.

A PDB ATOM/HETATM record is a fixed-column format, not a delimited one. Every
field lives at a byte range fixed by the specification, and the single most
common way to corrupt a structure file is to rebuild a line with ``split()``
and ``join()`` -- which silently destroys the column alignment that every
downstream tool (tleap included) parses by.

So there is exactly one table of column ranges here, :data:`PDB_FIELDS`, and
both the reader (:func:`pdb_extract_info`) and the writer
(:func:`pdb_edit_line`) are driven from it. The original script carried two
hand-maintained copies of these offsets, one per function, and they had
already drifted: the writer had no ``occupancy``/``temp_factor``, the reader
no ``insertion_code``. One table cannot drift from itself.

These two functions are deliberately *naive*: they act on one line and know
nothing about residues, files, or chemistry. Every richer editor in
:mod:`prowaps.pdbtools.edit` is a filter over lines that calls these, and new
ones should be too rather than re-deriving column offsets.

Both are useful on their own for a one-off::

    >>> pdb_extract_info(line, "residue_name")
    'MSE'
    >>> pdb_edit_line(line, "record_type", "ATOM")

``pdb_edit_line`` also deletes: pass ``delete=True``, or use the reserved
feature name :data:`DELETE` in a batch. Deletion applies to *any* line, not
only ATOM/HETATM ones, since dropping a line needs no knowledge of its
columns -- this is what lets a batch of instructions also delete an ANISOU
or MODEL marker line, not just edit a residue's own fields.

An :data:`EditInstruction` is the raw-line ``[line, feature, new_value]``
triple used by the standalone whole-file editors. The checker deliberately
uses a separate line-number-indexed ``PreparationInstruction`` so identical
source lines remain unambiguous; :func:`~prowaps.pdbtools.prep_pdb4tleap`
consumes that indexed form.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

from ..core import PdbFormatError

log = logging.getLogger(__name__)

#: Reserved feature name meaning "drop this line" rather than editing a
#: field. Not a real column name, so it can never collide with one -- this is
#: what lets ``[line, DELETE, ""]`` mean the same thing as
#: ``pdb_edit_line(line, delete=True)`` inside a plain list of strings.
DELETE = "delete"

#: One raw-line ``[line, feature, new_value]`` triple used by standalone
#: editors. Checker plans use ``PreparationInstruction`` instead.
EditInstruction = list[str]

#: The record types that carry per-atom fields. Everything else in a PDB
#: (``REMARK``, ``SEQRES``, ``TER``, ``END``, ...) has a different layout, so
#: reading an atom field out of one would return meaningless bytes.
ATOM_RECORDS = ("ATOM  ", "HETATM")

#: How much of an offending line goes into a warning. Enough to recognise the
#: record type and roughly where you are, short enough to keep a warning on
#: one terminal line even when a PDB has thousands of them.
WARN_PREFIX_CHARS = 10


def _render_text(width: int, *, justify: str = ">") -> Callable[[Any], str]:
    def render(value: Any) -> str:
        return f"{str(value)[:width]:{justify}{width}}"

    return render


def _render_number(spec: str, cast: Callable[[str], Any]) -> Callable[[Any], str]:
    def render(value: Any) -> str:
        return format(cast(value), spec)

    return render


_BASE36_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _render_hybrid36(width: int) -> Callable[[Any], str]:
    """Render a decimal PDB integer, switching to Hybrid-36 on overflow."""

    def render(value: Any) -> str:
        number = int(value)
        if -10 ** (width - 1) < number < 10**width:
            return f"{number:{width}d}"
        if number < 0:
            raise ValueError(
                f"cannot encode {number} in a Hybrid-36 field of width {width}"
            )
        shifted = number - 10**width
        span = 26 * 36 ** (width - 1)
        if shifted < span:
            return _encode_base36(
                shifted + 10 * 36 ** (width - 1), width, lower=False
            )
        shifted -= span
        if shifted < span:
            return _encode_base36(
                shifted + 10 * 36 ** (width - 1), width, lower=True
            )
        raise ValueError(
            f"{number} exceeds Hybrid-36 capacity for a field of width {width}"
        )

    return render


def _encode_base36(value: int, width: int, *, lower: bool) -> str:
    alphabet = _BASE36_DIGITS.lower() if lower else _BASE36_DIGITS
    result = ["0"] * width
    for index in range(width - 1, -1, -1):
        value, digit = divmod(value, 36)
        result[index] = alphabet[digit]
    return "".join(result)


def _render_atom_name(value: Any) -> str:
    """Format an atom name into columns 13-16.

    Not a plain right-justify. The specification splits this field: the
    element symbol is right-justified in columns 13-14 and the branch
    identifier follows in 15-16, so an alpha carbon is ``" CA "`` and *not*
    ``"  CA"``. Right-justifying (as the original script's writer did) shifts
    every one- and two-character name one column right, which tleap reads as
    a different atom entirely.

    This is the correct convention for the one-character element symbols that
    make up essentially all of a protein or a normal ligand. A two-character
    element (``FE``, ``ZN``, calcium's ``CA``) genuinely does start in column
    13; :func:`pdb_edit_line` handles that case using the line's own element
    column, which is the only place the information exists.
    """
    name = str(value).strip()
    if len(name) >= 4:
        return name[:4]
    if len(name) == 1:
        return f" {name}  "
    return f" {name:<3}"


def _parse_str(text: str) -> str:
    return text.strip()


def _parse_hybrid36(text: str) -> int:
    """Read a decimal or Hybrid-36 PDB integer field."""
    token = text.strip()
    try:
        return int(token)
    except ValueError:
        pass
    if not token or len(token) != len(text):
        raise ValueError(f"invalid PDB integer field {text!r}")
    try:
        encoded = int(token.upper(), 36)
    except ValueError as error:
        raise ValueError(f"invalid Hybrid-36 PDB integer field {text!r}") from error
    width = len(token)
    offset = 10 * 36 ** (width - 1)
    if token[0].isupper():
        return encoded - offset + 10**width
    if token[0].islower():
        return encoded - offset + 10**width + 26 * 36 ** (width - 1)
    raise ValueError(f"invalid Hybrid-36 PDB integer field {text!r}")


@dataclass(frozen=True)
class PdbField:
    """One fixed-column field of an ATOM/HETATM record.

    :param start: 0-based, inclusive. (The specification numbers columns from
        1; these are Python slice bounds, so ``x`` is spec columns 31-38 and
        ``start``/``stop`` of 30/38.)
    :param optional: Whether a blank field means "not recorded" rather than a
        malformed file. Older PDBs legitimately omit ``element`` and
        ``charge``; nothing legitimately omits ``x``.
    """

    name: str
    start: int
    stop: int
    parse: Callable[[str], Any]
    render: Callable[[Any], str]
    optional: bool = False

    def read(self, line: str) -> str:
        return line[self.start : self.stop]


#: Column ranges from the PDB format specification v3.3, ATOM/HETATM records.
#: The one source of truth for both reading and writing -- see the module
#: docstring for why there is not one per direction.
PDB_FIELDS: dict[str, PdbField] = {
    "record_type": PdbField("record_type", 0, 6, _parse_str, _render_text(6, justify="<")),
    "atom_number": PdbField("atom_number", 6, 11, _parse_hybrid36, _render_hybrid36(5)),
    "atom_name": PdbField("atom_name", 12, 16, _parse_str, _render_atom_name),
    "alt_loc": PdbField("alt_loc", 16, 17, _parse_str, _render_text(1), optional=True),
    "residue_name": PdbField("residue_name", 17, 20, _parse_str, _render_text(3)),
    "chain_id": PdbField("chain_id", 21, 22, _parse_str, _render_text(1), optional=True),
    "residue_number": PdbField(
        "residue_number", 22, 26, _parse_hybrid36, _render_hybrid36(4)
    ),
    "insertion_code": PdbField("insertion_code", 26, 27, _parse_str, _render_text(1), optional=True),
    "x": PdbField("x", 30, 38, float, _render_number("8.3f", float)),
    "y": PdbField("y", 38, 46, float, _render_number("8.3f", float)),
    "z": PdbField("z", 46, 54, float, _render_number("8.3f", float)),
    "occupancy": PdbField("occupancy", 54, 60, float, _render_number("6.2f", float), optional=True),
    "temp_factor": PdbField("temp_factor", 60, 66, float, _render_number("6.2f", float), optional=True),
    "segment_id": PdbField("segment_id", 72, 76, _parse_str, _render_text(4, justify="<"), optional=True),
    "element": PdbField("element", 76, 78, _parse_str, _render_text(2), optional=True),
    "charge": PdbField("charge", 78, 80, _parse_str, _render_text(2), optional=True),
}

#: Width every line is padded to before a field is written, so editing a
#: field beyond a truncated line's end extends it rather than silently
#: doing nothing.
PDB_LINE_WIDTH = 80


def is_atom_line(line: str) -> bool:
    """Whether ``line`` is an ATOM or HETATM record.

    The check is on the record columns specifically, not ``in line`` -- a
    substring test matches ``ATOM`` appearing anywhere, including inside a
    ``REMARK`` discussing atoms.
    """
    return line[:6] in ATOM_RECORDS or line[:6].rstrip() == "ATOM"


def _field(feature: str) -> PdbField:
    try:
        return PDB_FIELDS[feature]
    except KeyError:
        raise ValueError(
            f"unknown PDB feature {feature!r}. Valid features: "
            f"{', '.join(sorted(PDB_FIELDS))}"
        ) from None


def describe_line(line: str, line_number: int | None = None) -> str:
    """Locate a line in a warning: where it is, and what it looks like.

    A bare "not an ATOM record" tells you nothing about *which* line in a
    50,000-line file, so every warning carries the line number (when the
    caller tracked one) and the opening characters.
    """
    head = line[:WARN_PREFIX_CHARS].rstrip("\n")
    where = f"line {line_number}" if line_number is not None else "line"
    return f"{where} starting {head!r}"


def _reject_non_atom(line: str, line_number: int | None, strict: bool, caller: str) -> None:
    message = (
        f"{caller}: {describe_line(line, line_number)} is not an ATOM/HETATM record"
    )
    if strict:
        raise PdbFormatError(message)
    log.warning("%s; left untouched", message)


def pdb_edit_line(
    line: str,
    feature: str | None = None,
    new_value: Any = "",
    *,
    delete: bool = False,
    line_number: int | None = None,
    strict: bool = False,
) -> str | None:
    """Rewrite one field of one ATOM/HETATM line, preserving every column.

    The naive primitive: it edits the line it is given and nothing else. The
    file-level editors in :mod:`prowaps.pdbtools.edit` all funnel through here,
    and any new one should too -- that is what keeps the column layout defined
    in exactly one place.

    Pass ``delete=True`` (or ``feature=DELETE``) to drop the line instead of
    editing it -- returns ``None``, checked *before* anything else, so it
    works on any line at all, not only ATOM/HETATM ones. That is deliberate:
    deleting a line does not need to know its columns, which is what lets one
    batch of ``[line, feature, value]`` triples also remove an ANISOU or
    MODEL marker alongside ordinary field edits.

    A line that is not an ATOM/HETATM record is otherwise returned
    **unchanged**, with a warning naming the line number and its opening
    characters. That is the right default because the overwhelmingly common
    use is a loop over a whole PDB, where meeting a ``REMARK`` is ordinary
    rather than a failure. Pass ``strict=True`` to raise
    :class:`~prowaps.core.PdbFormatError` instead, for when you believe you
    already hold an atom line. (The editors in :mod:`~prowaps.pdbtools.edit`
    filter non-atom lines out themselves, so they never trip this.)

    An unknown ``feature`` always raises, regardless of ``strict``: that is a
    typo in your code, not a property of the file. The original script
    returned the line silently unchanged for a misspelled feature, so a typo
    read as "this line needed no edit".

    :param line: One line of a PDB, with or without its newline.
    :param feature: A key of :data:`PDB_FIELDS`, e.g. ``"residue_name"`` --
        or :data:`DELETE`. Required unless ``delete=True``.
    :param new_value: Value to write. Coerced to the field's type, so
        ``residue_number`` accepts ``"42"`` or ``42``. Ignored when deleting.
    :param delete: Drop the line instead of editing it.
    :param line_number: 1-based line number, used only in the warning.
    :param strict: Raise instead of warning on a non-ATOM/HETATM line.
    :returns: The rewritten line (without a trailing newline), or ``None``
        if the line should be dropped.
    :raises ValueError: If ``feature`` is not a known field (and not deleting).
    :raises PdbFormatError: If ``strict`` and the line is not an atom record.
    """
    line = line.rstrip("\n")
    if delete or feature == DELETE:
        return None
    if feature is None:
        raise ValueError("pdb_edit_line: feature is required unless delete=True")

    field = _field(feature)

    if not is_atom_line(line):
        _reject_non_atom(line, line_number, strict, "pdb_edit_line")
        return line

    buf = list(line.ljust(PDB_LINE_WIDTH))

    if feature == "atom_name":
        rendered = _atom_name_for_line(line, new_value)
    else:
        rendered = field.render(new_value)

    buf[field.start : field.stop] = list(rendered)
    return "".join(buf).rstrip()


def _atom_name_for_line(line: str, new_value: Any) -> str:
    """Place an atom name using the line's own element column when it helps.

    See :func:`_render_atom_name`: names of atoms whose element symbol is two
    characters start one column earlier than everything else. The element
    column of the line being edited is the only available evidence for which
    case this is, and it is usually present.
    """
    name = str(new_value).strip()
    element = PDB_FIELDS["element"].read(line).strip()
    if len(element) == 2 and len(name) <= 4 and name.upper().startswith(element.upper()):
        return f"{name:<4}"
    return _render_atom_name(name)


def pdb_extract_info(
    line: str,
    feature: str,
    *,
    line_number: int | None = None,
    strict: bool = False,
) -> Any:
    """Read one field out of one ATOM/HETATM line.

    The mirror of :func:`pdb_edit_line`, reading from the same
    :data:`PDB_FIELDS` table.

    Returns ``None`` in two distinct situations, and the distinction matters:

    * The line is not an ATOM/HETATM record -- warned about exactly as
      :func:`pdb_edit_line` does, or raised if ``strict``.
    * The field is one that a PDB may legitimately omit (``element``,
      ``chain_id``, ``occupancy``, ``insertion_code``, ...) and is blank. That
      ``None`` is not a swallowed error, it is the honest answer: this file
      does not record that value. Non-optional fields (the coordinates,
      ``residue_number``) raise instead if they are blank or unparseable,
      because a file missing those is malformed rather than terse.

    :param line: One line of a PDB.
    :param feature: A key of :data:`PDB_FIELDS`.
    :param line_number: 1-based line number, used only in the warning.
    :param strict: Raise instead of warning on a non-ATOM/HETATM line.
    :returns: The parsed value, or ``None`` -- see above.
    :raises ValueError: If ``feature`` is not a known field, or a required
        field cannot be parsed.
    :raises PdbFormatError: If ``strict`` and the line is not an atom record.
    """
    field = _field(feature)
    line = line.rstrip("\n")

    if not is_atom_line(line):
        _reject_non_atom(line, line_number, strict, "pdb_extract_info")
        return None

    raw = field.read(line)
    if not raw.strip():
        if field.optional:
            return None
        raise ValueError(
            f"pdb_extract_info: required field {feature!r} is blank on "
            f"{describe_line(line, line_number)}"
        )
    try:
        return field.parse(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"pdb_extract_info: cannot read {feature!r} from {raw!r} on "
            f"{describe_line(line, line_number)}: {exc}"
        ) from None
