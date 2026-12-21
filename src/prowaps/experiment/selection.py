"""Translate original-PDB residue selectors into topology residue indices."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .info import SystemInfo


_IDENTIFIER = r"-?\d+[A-Za-z]?"
_WILDCARD = r"[?*][A-Za-z0-9?*]*"
_PART = rf"(?:{_IDENTIFIER}|{_WILDCARD})"
_NUMERIC_LIST = re.compile(rf"{_PART}(?:-{_PART})?(?:,{_PART}(?:-{_PART})?)*$")
_OPDB = re.compile(r"(?:::([^:]+))?:(-?\d+)([A-Za-z]?)$")


@dataclass(frozen=True)
class _MappedResidue:
    topology_index: int
    chain: str
    number: int
    icode: str

    @property
    def identifier(self) -> str:
        return f"{self.number}{self.icode}"


def convert_sele(sele: str, system: SystemInfo) -> str:
    """Convert numeric original-PDB residue selectors in one cpptraj selection.

    The cpptraj grammar is intentionally left intact. Only ``:`` selectors
    made wholly from numeric PDB identifiers are rewritten, so atom-only,
    residue-name, chain-only, boolean, and distance syntax all pass through.
    """
    if not isinstance(sele, str) or not sele.strip():
        raise ValueError("sele must be a non-empty cpptraj selection")
    if ":;" in sele:
        raise ValueError("PDB-original residue selections use :RESNUM, not deprecated :;RESNUM")
    mappings = _mappings(system)
    result: list[str] = []
    index = 0
    while index < len(sele):
        if sele[index] != ":":
            result.append(sele[index])
            index += 1
            continue
        if index and sele[index - 1] in "<>":
            # ``<:5.0``/``>:5.0`` are cpptraj distance qualifiers, not a
            # residue selector. The selection before them is converted in its
            # own pass through this loop.
            result.append(sele[index])
            index += 1
            continue
        if index + 1 < len(sele) and sele[index + 1] == ":":
            chain_end = _chain_end(sele, index + 2)
            if chain_end == len(sele) or sele[chain_end] != ":":
                result.append(sele[index:chain_end])
                index = chain_end
                continue
            chains = sele[index + 2:chain_end]
            token_end = _residue_end(sele, chain_end + 1)
            token = sele[chain_end + 1:token_end]
            result.append(_convert_token(token, mappings, chains=chains, system=system))
            index = token_end
            continue
        token_end = _residue_end(sele, index + 1)
        token = sele[index + 1:token_end]
        result.append(_convert_token(token, mappings, chains=None, system=system))
        index = token_end
    return "".join(result)


def _chain_end(sele: str, start: int) -> int:
    index = start
    while index < len(sele) and sele[index] not in ":@&|!()<> \t\n\r":
        index += 1
    return index


def _residue_end(sele: str, start: int) -> int:
    index = start
    while index < len(sele) and sele[index] not in "@&|!()<> \t\n\r":
        index += 1
    return index


def _mappings(system: SystemInfo) -> tuple[_MappedResidue, ...]:
    records: list[_MappedResidue] = []
    for topology_index, selector in enumerate(system.opdb_reslist, start=1):
        match = _OPDB.fullmatch(selector)
        if match is None:
            raise ValueError(f"{system.name}: unusable PDB residue mapping {selector!r}")
        chain, number, icode = match.groups()
        records.append(_MappedResidue(topology_index, chain or "", int(number), icode))
    duplicate_ids = _duplicates(records)
    if duplicate_ids:
        raise ValueError(
            f"{system.name}: ambiguous duplicate original residue identifier(s): "
            f"{', '.join(duplicate_ids)}"
        )
    return tuple(records)


def _duplicates(records: list[_MappedResidue]) -> list[str]:
    seen: set[tuple[str, int, str]] = set()
    duplicates: list[str] = []
    for record in records:
        key = (record.chain, record.number, record.icode)
        if key in seen:
            chain = f"::{record.chain}" if record.chain else ""
            duplicates.append(f"{chain}:{record.identifier}")
        seen.add(key)
    return duplicates


def _convert_token(
    token: str,
    mappings: tuple[_MappedResidue, ...],
    *,
    chains: str | None,
    system: SystemInfo,
) -> str:
    if token in {"", "*"} or not _looks_numeric(token):
        return f":{token}" if chains is None else f"::{chains}:{token}"
    if not _NUMERIC_LIST.fullmatch(token):
        raise ValueError(
            f"{system.name}: residue selector {token!r} mixes numeric PDB identifiers "
            "with residue names; split it into unambiguous selections"
        )
    available_chains = {record.chain for record in mappings}
    if chains is None:
        if available_chains == {""}:
            selected_chains = [""]
        elif "" in available_chains:
            raise ValueError(
                f"{system.name}: numeric PDB residue selector :{token} is ambiguous in a "
                "structure mixing blank and named chains; use ::CHAIN:RESNUM"
            )
        else:
            raise ValueError(
                f"{system.name}: numeric PDB residue selector :{token} requires ::CHAIN:RESNUM"
            )
    else:
        selected_chains = _expand_chains(chains, available_chains, system.name)
    selected: list[int] = []
    for chain in selected_chains:
        in_chain = [record for record in mappings if record.chain == chain]
        selected.extend(_select_parts(token, in_chain, system.name))
    if not selected:
        prefix = f"::{chains}" if chains else ""
        raise ValueError(f"{system.name}: original-PDB selector {prefix}:{token} matches no residue")
    return ":" + _compress(sorted(set(selected)))


def _looks_numeric(token: str) -> bool:
    return any(character.isdigit() for character in token) or token.startswith("?")


def _expand_chains(chains: str, available: set[str], name: str) -> list[str]:
    requested = [part for part in chains.split(",") if part]
    if not requested:
        raise ValueError(f"{name}: ::CHAIN selector must name at least one chain")
    expanded: list[str] = []
    for chain in requested:
        if chain in {"*", "?"}:
            expanded.extend(sorted(available))
        elif chain not in available:
            raise ValueError(f"{name}: original-PDB chain {chain!r} is not mapped")
        else:
            expanded.append(chain)
    if len(expanded) != len(set(expanded)):
        raise ValueError(f"{name}: ::CHAIN selector contains duplicate chains")
    return expanded


def _select_parts(token: str, records: list[_MappedResidue], system: str) -> list[int]:
    selected: list[int] = []
    for part in token.split(","):
        start, end = _range_parts(part)
        if end is None:
            selected.extend(_one_identifier(start, records, system))
            continue
        start_matches = _one_identifier(start, records, system)
        end_matches = _one_identifier(end, records, system)
        if len(start_matches) != 1 or len(end_matches) != 1:
            raise ValueError(f"{system}: range {part!r} has an ambiguous original-PDB endpoint")
        lower, upper = sorted((start_matches[0], end_matches[0]))
        selected.extend(record.topology_index for record in records if lower <= record.topology_index <= upper)
    return selected


def _range_parts(part: str) -> tuple[str, str | None]:
    match = re.fullmatch(rf"({_PART})-({_PART})", part)
    if match is None:
        return part, None
    return match.group(1), match.group(2)


def _one_identifier(identifier: str, records: list[_MappedResidue], system: str) -> list[int]:
    if identifier.startswith(("?", "*")):
        expression = "^" + re.escape(identifier).replace(r"\?", ".").replace(r"\*", ".*") + "$"
        matches = [record.topology_index for record in records if re.fullmatch(expression, record.identifier)]
    else:
        matches = [record.topology_index for record in records if record.identifier == identifier]
    if not matches:
        raise ValueError(f"{system}: original-PDB residue {identifier!r} is not mapped")
    return matches


def _compress(indices: list[int]) -> str:
    runs: list[tuple[int, int]] = []
    for index in indices:
        if runs and index == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], index)
        else:
            runs.append((index, index))
    return ",".join(str(first) if first == last else f"{first}-{last}" for first, last in runs)


__all__ = ["convert_sele"]
