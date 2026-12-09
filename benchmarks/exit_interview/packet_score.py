"""Numbers for the knowledge packets an interview design recorded.

Deterministic like :mod:`benchmarks.exit_interview.score`: the judge says which facts
each recorded statement states, and everything here is arithmetic on that.
"""

from dataclasses import dataclass
from statistics import mean, pstdev

from pydantic import BaseModel

from benchmarks.exit_interview.catalog import (
    Fact,
    FactId,
    LineSpan,
    PersonaKey,
    line_span,
)
from benchmarks.exit_interview.judge import Judgment
from benchmarks.exit_interview.packets import Packet, PacketIndex
from benchmarks.exit_interview.score import LINE_SLACK, Scope, share
from benchmarks.exit_interview.transcript import Transcript


class PacketScore(BaseModel):
    """The quality of the packets of one run."""

    packets: int
    fidelity: float
    anchor_file: float
    anchor_line: float
    subject_accuracy: float


class PersonRecall(BaseModel):
    """Share of facts found by searching, with and without naming the person."""

    scoped: float
    unscoped: float


@dataclass(frozen=True)
class StatedPacket:
    """A recorded packet and the facts the judge found its statement to state."""

    packet: Packet
    facts: frozenset[FactId]


@dataclass(frozen=True)
class RecallQuery:
    """Which facts to search for, whose, and how many results to look at."""

    facts: list[Fact]
    person: PersonaKey
    limit: int


def stated_packets(
    transcript: Transcript, judgments: list[Judgment]
) -> list[StatedPacket]:
    """The packets of a run, each with the facts its statement was judged to state."""
    pairs = zip(transcript.turns, judgments, strict=True)
    return [
        StatedPacket(turn.packet, frozenset(judgment.answer_facts))
        for turn, judgment in pairs
        if turn.packet is not None
    ]


def spans_of(stated: StatedPacket, scope: Scope) -> list[LineSpan]:
    """The file lines the packet's facts leave a trace at."""
    facts = [scope.all_facts[f] for f in stated.facts if f in scope.all_facts]
    spans = (line_span(fact) for fact in facts)
    return [span for span in spans if span is not None]


def anchor_hits(packet: Packet, spans: list[LineSpan]) -> tuple[bool, bool]:
    """Whether an anchor names one of the spans' files, and a line close to it."""
    file_hit = any(a.path == s.path for a in packet.anchors for s in spans)
    line_hit = any(
        a.path == s.path and a.line is not None and s.covers(a.line, LINE_SLACK)
        for a in packet.anchors
        for s in spans
    )
    return file_hit, line_hit


def score_packets(
    transcript: Transcript, judgments: list[Judgment], scope: Scope
) -> PacketScore:
    """All packet numbers of one run; zeros when it recorded no packets."""
    stated = stated_packets(transcript, judgments)
    traced = [(s, spans_of(s, scope)) for s in stated]
    hits = [anchor_hits(s.packet, spans) for s, spans in traced if spans]
    person = PersonaKey(transcript.persona)
    return PacketScore(
        packets=len(stated),
        fidelity=share([bool(s.facts) for s in stated]),
        anchor_file=share([file for file, _ in hits]),
        anchor_line=share([line for _, line in hits]),
        subject_accuracy=share([s.packet.subject == person for s in stated]),
    )


def _recall(
    index: PacketIndex,
    stated: list[StatedPacket],
    query: RecallQuery,
    person: PersonaKey | None,
) -> float:
    found = 0
    for fact in query.facts:
        hits = set(index.search(fact.topic, person, query.limit))
        found += any(s.packet in hits and fact.id in s.facts for s in stated)
    return found / len(query.facts) if query.facts else 0.0


def person_recall(
    index: PacketIndex, stated: list[StatedPacket], query: RecallQuery
) -> PersonRecall:
    """Facts found by searching each fact's topic, naming the person and not."""
    return PersonRecall(
        scoped=_recall(index, stated, query, query.person),
        unscoped=_recall(index, stated, query, None),
    )


def packet_table(design: str, scores: list[PacketScore]) -> str:
    """A plain-text table of mean ± spread per packet metric."""
    columns = {
        "fidelity": [s.fidelity for s in scores],
        "anchor (file)": [s.anchor_file for s in scores],
        "anchor (line)": [s.anchor_line for s in scores],
        "subject": [s.subject_accuracy for s in scores],
        "packets": [float(s.packets) for s in scores],
    }
    rows = [f"{design} packets: {len(scores)} run(s)"]
    for name, values in columns.items():
        rows.append(f"  {name:<18} {mean(values):8.2f} ± {pstdev(values):.2f}")
    return "\n".join(rows)
