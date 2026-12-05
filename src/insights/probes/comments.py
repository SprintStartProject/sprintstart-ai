"""Comments that warn or apologise without saying why, and how far a line is
from any comment at all."""

import re

from insights.probes.model import Probe, ProbeKind, SourceFile, excerpt_of

_COMMENT = re.compile(r"(?://|#|/\*|\*|<!--)\s*(.*)$")
_WARNING = re.compile(
    r"\b(?:do\s*n[o']t|never)\s+(?:touch|change|remove|reorder|modify|move|edit)\b"
    r"|\bkeep\s+(?:at|this|it)\b|\bhack\b|\bwork-?around\b|\btemporary\b|\btemp fix\b"
    r"|\bxxx\b|\bfixme\b|\btodo\b|\bsee ticket\b|\bask \w+\b|!!",
    re.IGNORECASE,
)
_TICKET = re.compile(r"\b[A-Z][A-Z0-9]+-\d+\b")
_EXPLAINS = 12


def comment_text(line: str) -> str | None:
    """The words of a line's comment, or None when the line has none.

    A ``#`` only counts at the start of a line or after a space, so URLs and
    colour codes in code are not taken for comments.
    """
    stripped = line.strip()
    if stripped.startswith(("//", "#", "/*", "*", "<!--")):
        found = _COMMENT.match(stripped)
        return found.group(1) if found else ""
    for marker in (" //", " # "):
        if marker in line:
            return line.split(marker, 1)[1].strip()
    return None


def has_comment_near(lines: list[str], index: int) -> bool:
    """Whether a comment belongs to the line at ``index``: on the line itself, or a
    comment block that ends right above it.

    A class's doc comment three lines up explains the class, not the literal in its
    constructor, so only an unbroken block directly above counts.
    """
    if comment_text(lines[index]):
        return True
    above = index - 1
    while above >= 0 and lines[above].strip().startswith(("@",)):
        above -= 1
    return above >= 0 and comment_text(lines[above]) is not None


def _warning_probe(file: SourceFile, number: int, words: str) -> Probe | None:
    """A probe for a warning comment that names no reason, or None."""
    if not _WARNING.search(words) or _TICKET.search(words):
        return None
    explained = len(words.split()) >= _EXPLAINS
    return Probe(
        kind=ProbeKind.CONTEXT_LESS_COMMENT,
        repository=file.repository,
        path=file.path,
        line=number,
        excerpt=excerpt_of(words),
        reason="a warning comment that does not say why",
        strength=0.45 if explained else 0.8,
    )


def context_less_comments(file: SourceFile) -> list[Probe]:
    """Warnings, workarounds and to-dos whose comment gives no reason or ticket."""
    probes: list[Probe] = []
    for number, line in enumerate(file.lines, 1):
        words = comment_text(line)
        probe = _warning_probe(file, number, words) if words else None
        if probe is not None:
            probes.append(probe)
    return probes
