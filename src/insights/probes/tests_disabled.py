"""Tests someone switched off without writing down why."""

import re

from insights.probes.model import Probe, ProbeKind, SourceFile, excerpt_of

_SWITCHED_OFF = re.compile(
    r"@(?:Disabled|Ignore)\b(?!\s*\(\s*[\"'])"
    r"|\b(?:it|test|describe)\.skip\(|\bxit\(|\bxdescribe\("
    r"|@pytest\.mark\.skip\b(?!\s*\(\s*reason)"
)


def disabled_tests(file: SourceFile) -> list[Probe]:
    """Disabled or skipped tests that carry no reason string."""
    return [
        Probe(
            kind=ProbeKind.DISABLED_TEST,
            repository=file.repository,
            path=file.path,
            line=number,
            excerpt=excerpt_of(line),
            reason="a test is switched off without a reason",
            strength=0.85,
        )
        for number, line in enumerate(file.lines, 1)
        if _SWITCHED_OFF.search(line)
    ]
