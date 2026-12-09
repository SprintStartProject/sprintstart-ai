"""A knowledge packet as the benchmark sees it: what an interview design recorded.

Only the fields the metrics read. Packets are immutable and hashable, so a search
result can be matched against the packets a run recorded.
"""

from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from benchmarks.exit_interview.catalog import PersonaKey


class PacketKind(StrEnum):
    """What sort of knowledge a packet holds."""

    DECISION = "decision"
    RATIONALE = "rationale"
    PROCESS = "process"
    GOTCHA = "gotcha"
    SYSTEM = "system"
    CONTACT = "contact"
    WORKAROUND = "workaround"
    OPEN_ISSUE = "open_issue"


class Anchor(BaseModel):
    """The file, and line within it, a packet is about."""

    model_config = ConfigDict(frozen=True)

    path: str | None = None
    line: int | None = None


class Packet(BaseModel):
    """One claim of a leaver, filed under the person it came from."""

    model_config = ConfigDict(frozen=True)

    subject: PersonaKey
    kind: PacketKind
    statement: str
    anchors: tuple[Anchor, ...] = ()


class PacketIndex(Protocol):
    """Finds recorded packets; a real knowledge store in runs, a stub in tests."""

    def search(self, query: str, person: PersonaKey | None, limit: int) -> list[Packet]:
        """The best ``limit`` packets for ``query``, of ``person`` only when given."""
        ...
