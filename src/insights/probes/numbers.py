"""Numbers, hard-coded ids and paths in code that nothing around them explains."""

import re
from dataclasses import dataclass

from insights.probes.comments import has_comment_near
from insights.probes.model import Probe, ProbeKind, SourceFile, excerpt_of

_STRING = re.compile(r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`")
_NUMERIC_STRING = re.compile(r"[\"'](\d+(?:\.\d+)?)[\"']")
_NUMBER = re.compile(r"(?<![\w.$#])(\d[\d_]*(?:\.\d+)?)(?![\w.])")
_ID = re.compile(r"[\"']((?!SHA|UTF|ISO|AES|RSA|TLS)[A-Z]{1,4}-\d{4,})[\"']")
_FS_PATH = re.compile(r"[\"'](/(?:var|etc|opt|tmp|srv|mnt|home|data)/[^\"']+)[\"']")
_SKIP_LINE = re.compile(r"^\s*(?:import|package|from\s+\S+\s+import)\b")
_COMPARISON = re.compile(r"[<>]=?\s*-?\d|\d\s*[<>]=?|[=!]=\s*-?\d")
_TIMING = re.compile(
    r"\bof(?:Hours|Minutes|Days|Seconds|Millis)\b|\bdelay\(|\bsleep\(|setTimeout"
    r"|timeout|\bchunked\(|\btake\(|\blimit|\brepeat\(|LocalDate\.of|\bDAY\b"
    r"|tolerance|threshold|retention|\bmax|\bmin",
    re.IGNORECASE,
)
_SLICING = re.compile(r"\b(?:drop|skip|dropLast|takeLast|subList|slice)\(\s*\d")
_CONSTANT = re.compile(r"\b(?:const\s+val|val|const)\s+[A-Z][A-Z0-9_]*\s*=")
_TRIVIAL = {0.0, 1.0, 2.0}
_HTTP = {200.0, 201.0, 204.0, 400.0, 401.0, 403.0, 404.0, 409.0, 410.0, 422.0}
_HTTP_SERVER = {429.0, 500.0, 502.0, 503.0}
_UNITS = {24.0, 60.0, 1000.0, 3600.0, 7.0, 365.0}


@dataclass(frozen=True)
class _Line:
    """One line of code with its strings blanked out and its numbers read.

    ``before`` is the two lines above, because a call often opens there
    (``setTimeout(() => {`` ... ``}, 1500)``).
    """

    text: str
    code: str
    before: str
    numbers: list[float]


def _read(text: str, before: str) -> _Line:
    """Blanks string literals, keeping numbers written as strings."""
    in_strings = [float(m) for m in _NUMERIC_STRING.findall(text)]
    code = _STRING.sub('""', text)
    numbers = [float(m.replace("_", "")) for m in _NUMBER.findall(code)]
    return _Line(text, code, _STRING.sub('""', before), numbers + in_strings)


def _is_unit_conversion(line: _Line) -> bool:
    """Lines like ``24 * 60 * 60 * 1000`` or ``millis / 1000`` only spell out a unit."""
    arithmetic = "*" in line.code or "/" in line.code
    return arithmetic and set(line.numbers) <= _UNITS


def _interesting(line: _Line) -> list[float]:
    """The numbers worth asking about: not trivial, not a status code.

    In a slicing call even 2 counts: skipping two lines of a file is a decision.
    """
    trivial = {0.0, 1.0} if _SLICING.search(line.code) else _TRIVIAL
    status = _HTTP | _HTTP_SERVER
    return [n for n in line.numbers if n not in trivial and n not in status]


def _strength(line: _Line, commented: bool) -> float:
    """How strongly a line's numbers suggest a reason someone has to know."""
    strength = 0.35
    if _COMPARISON.search(line.code):
        strength += 0.3
    if _TIMING.search(line.code) or _TIMING.search(line.before):
        strength += 0.25
    if _SLICING.search(line.code):
        strength += 0.25
    if _CONSTANT.search(line.code):
        strength += 0.05
    return round(strength * (0.4 if commented else 1.0), 2)


def _probe(file: SourceFile, index: int, reason: str, strength: float) -> Probe:
    """A magic-number probe for the line at ``index``."""
    return Probe(
        kind=ProbeKind.MAGIC_NUMBER,
        repository=file.repository,
        path=file.path,
        line=index + 1,
        excerpt=excerpt_of(file.lines[index]),
        reason=reason,
        strength=strength,
    )


def _number_probe(file: SourceFile, index: int, line: _Line) -> Probe | None:
    """The probe for one line's most telling number, or None."""
    interesting = _interesting(line)
    if not interesting or _is_unit_conversion(line):
        return None
    commented = has_comment_near(file.lines, index)
    value = max(interesting)
    shown = int(value) if value.is_integer() else value
    nearby = "a comment nearby that may not say why" if commented else "no comment"
    reason = f"the literal {shown} in code, with {nearby}"
    return _probe(file, index, reason, _strength(line, commented))


def _literal_probe(file: SourceFile, index: int) -> Probe | None:
    """The probe for a hard-coded id or filesystem path, or None."""
    text = file.lines[index]
    found = _ID.search(text) or _FS_PATH.search(text)
    if found is None:
        return None
    what = "id" if found.re is _ID else "filesystem path"
    strength = 0.3 if has_comment_near(file.lines, index) else 0.7
    return _probe(file, index, f"the hard-coded {what} {found.group(1)}", strength)


def _call_opened_above(lines: list[str], index: int) -> str:
    """The two code lines above, when the line at ``index`` continues a call there
    (it starts with ``}``, ``)``, ``,`` or ``.``); otherwise nothing."""
    if not lines[index].lstrip().startswith(("}", ")", ",", ".")):
        return ""
    above = [
        line
        for line in lines[max(0, index - 2) : index]
        if not line.strip().startswith(("//", "*", "/*", "#"))
    ]
    return "\n".join(above)


def magic_numbers(file: SourceFile) -> list[Probe]:
    """At most one probe per line: a hard-coded id or path, else its telling number."""
    probes: list[Probe] = []
    lines = file.lines
    for index, text in enumerate(lines):
        if _SKIP_LINE.match(text) or text.strip().startswith(("//", "*", "/*", "#")):
            continue
        before = _call_opened_above(lines, index)
        probe = _literal_probe(file, index) or _number_probe(
            file, index, _read(text, before)
        )
        if probe is not None:
            probes.append(probe)
    return probes
