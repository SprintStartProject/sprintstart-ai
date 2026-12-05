"""Knowledge probes: the places in a project where knowledge nobody wrote down
leaves a trace, so an exit interview can ask "line 142: why 37?".

Detection is deterministic and needs no model. It reads files the caller hands
over, because exact line numbers are the point and the index does not keep files
as they are.
"""

from collections.abc import Sequence

from insights.probes.comments import context_less_comments
from insights.probes.config import unexplained_config
from insights.probes.model import FileRole, Probe, ProbeKind, SourceFile, role_of
from insights.probes.numbers import magic_numbers
from insights.probes.tests_disabled import disabled_tests

__all__ = ["FileRole", "Probe", "ProbeKind", "SourceFile", "find_probes"]

_MIN_STRENGTH = 0.4


def _directory(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else ""


def _probes_in(file: SourceFile, files: Sequence[SourceFile]) -> list[Probe]:
    """Every detector that applies to this kind of file."""
    role = role_of(file.path)
    if role is FileRole.CONFIG:
        siblings = [
            other
            for other in files
            if other is not file
            and role_of(other.path) is FileRole.CONFIG
            and _directory(other.path) == _directory(file.path)
        ]
        return [*unexplained_config(file, siblings), *context_less_comments(file)]
    if role is FileRole.TEST:
        return disabled_tests(file)
    if role is FileRole.CODE:
        return [*magic_numbers(file), *context_less_comments(file)]
    return []


def _strongest_per_line(probes: list[Probe]) -> list[Probe]:
    """One probe per line: the strongest, so a line is never asked about twice."""
    best: dict[tuple[str, str, int], Probe] = {}
    for probe in probes:
        key = (probe.repository, probe.path, probe.line)
        if key not in best or probe.strength > best[key].strength:
            best[key] = probe
    return list(best.values())


def find_probes(files: Sequence[SourceFile], limit: int) -> list[Probe]:
    """The ``limit`` strongest probes across ``files``, strongest first."""
    found = [probe for file in files for probe in _probes_in(file, files)]
    kept = [p for p in _strongest_per_line(found) if p.strength >= _MIN_STRENGTH]
    kept.sort(key=lambda p: (-p.strength, p.repository, p.path, p.line))
    return kept[:limit]
