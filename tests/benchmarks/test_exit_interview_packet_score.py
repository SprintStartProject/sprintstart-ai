from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from benchmarks.exit_interview.catalog import (
    FactId,
    PersonaKey,
    facts_held_by,
    line_span,
    load_facts,
    load_personas,
)
from benchmarks.exit_interview.judge import Judgment
from benchmarks.exit_interview.packet_score import (
    RecallQuery,
    packet_table,
    person_recall,
    score_packets,
    stated_packets,
)
from benchmarks.exit_interview.packets import Anchor, Packet, PacketKind
from benchmarks.exit_interview.score import Scope
from benchmarks.exit_interview.transcript import Transcript, Turn, load, save

START = datetime(2026, 12, 9, 9, 0, tzinfo=UTC)
ENGINE = "settlement/src/main/kotlin/bench/payments/settlement/SettlementEngine.kt"
HIRO = PersonaKey("hiro")
FELIX = PersonaKey("felix")


def packet(
    statement: str,
    anchors: tuple[Anchor, ...] = (),
    subject: PersonaKey = HIRO,
) -> Packet:
    return Packet(
        subject=subject,
        kind=PacketKind.GOTCHA,
        statement=statement,
        anchors=anchors,
    )


def turn(n: int, recorded: Packet | None) -> Turn:
    at = START + timedelta(minutes=n)
    return Turn(
        question=f"question {n}",
        answer="...",
        recorded=recorded.statement if recorded else None,
        packet=recorded,
        asked_at=at,
        answered_at=at + timedelta(seconds=30),
    )


def transcript_of(*packets: Packet | None) -> Transcript:
    turns = [turn(n, p) for n, p in enumerate(packets)]
    return Transcript(design="b1", persona="hiro", run=1, turns=turns)


def judged(*facts: str) -> Judgment:
    return Judgment(answer_facts=[FactId(f) for f in facts])


def hiro_scope() -> Scope:
    tellable = {f.id: f for f in facts_held_by(load_personas()[HIRO], False)}
    return Scope(tellable=tellable, all_facts=load_facts())


def span_of(fact_id: str):
    span = line_span(load_facts()[FactId(fact_id)])
    assert span is not None
    return span


def test_fidelity_is_the_share_of_packets_that_state_a_fact():
    transcript = transcript_of(packet("37 is Paynova's limit"), packet("vague"))

    score = score_packets(transcript, [judged("F01"), judged()], hiro_scope())

    assert score.packets == 2
    assert score.fidelity == pytest.approx(1 / 2)


def test_turns_without_a_packet_are_not_counted():
    transcript = transcript_of(packet("37 is Paynova's limit"), None)

    score = score_packets(transcript, [judged("F01"), judged()], hiro_scope())

    assert score.packets == 1
    assert score.fidelity == 1


def test_an_anchor_on_the_right_file_and_line_counts_for_both():
    span = span_of("F01")
    anchor = Anchor(path=span.path, line=span.first + 2)
    transcript = transcript_of(packet("37 is the limit", (anchor,)))

    score = score_packets(transcript, [judged("F01")], hiro_scope())

    assert (score.anchor_file, score.anchor_line) == (1, 1)


def test_the_right_file_on_a_far_line_counts_for_the_file_only():
    span = span_of("F01")
    anchor = Anchor(path=span.path, line=span.first + 50)
    transcript = transcript_of(packet("37 is the limit", (anchor,)))

    score = score_packets(transcript, [judged("F01")], hiro_scope())

    assert (score.anchor_file, score.anchor_line) == (1, 0)


def test_an_anchor_on_another_file_or_none_counts_for_neither():
    wrong = Anchor(path="web/src/App.tsx", line=1)
    transcript = transcript_of(packet("a", (wrong,)), packet("b"))

    score = score_packets(transcript, [judged("F01"), judged("F01")], hiro_scope())

    assert (score.anchor_file, score.anchor_line) == (0, 0)


def test_packets_whose_fact_has_no_file_trace_are_left_out_of_anchor_shares():
    commit_only = "F05"
    assert line_span(load_facts()[FactId(commit_only)]) is None
    span = span_of("F01")
    right = Anchor(path=span.path, line=span.first)
    transcript = transcript_of(packet("reverted", ()), packet("37", (right,)))

    score = score_packets(
        transcript, [judged(commit_only), judged("F01")], hiro_scope()
    )

    assert (score.anchor_file, score.anchor_line) == (1, 1)


def test_subject_accuracy_is_the_share_filed_under_the_interviewed_person():
    transcript = transcript_of(packet("a"), packet("b", subject=FELIX))

    score = score_packets(transcript, [judged("F01"), judged("F02")], hiro_scope())

    assert score.subject_accuracy == pytest.approx(1 / 2)


def test_a_run_without_packets_scores_zero():
    score = score_packets(transcript_of(None), [judged()], hiro_scope())

    assert score.packets == 0
    assert (score.fidelity, score.anchor_line, score.subject_accuracy) == (0, 0, 0)


class StubIndex:
    """Returns packets in storage order, filtered by person when one is given."""

    def __init__(self, packets: list[Packet]) -> None:
        self._packets = packets

    def search(self, query: str, person: PersonaKey | None, limit: int) -> list[Packet]:
        hits = [p for p in self._packets if person is None or p.subject == person]
        return hits[:limit]


def test_filtering_by_person_finds_facts_a_flat_search_misses():
    felix_noise = packet("fx rounding rule", subject=FELIX)
    hiro_fact = packet("37 is Paynova's limit")
    transcript = transcript_of(hiro_fact)
    stated = stated_packets(transcript, [judged("F01")])
    facts = [load_facts()[FactId("F01")]]
    index = StubIndex([felix_noise, hiro_fact])

    recall = person_recall(index, stated, RecallQuery(facts, HIRO, limit=1))

    assert (recall.scoped, recall.unscoped) == (1, 0)


def test_recall_is_over_the_facts_asked_for():
    stated = stated_packets(transcript_of(packet("37")), [judged("F01")])
    facts = [load_facts()[FactId("F01")], load_facts()[FactId("F02")]]
    index = StubIndex([stated[0].packet])

    recall = person_recall(index, stated, RecallQuery(facts, HIRO, limit=5))

    assert recall.scoped == pytest.approx(1 / 2)


def test_recall_without_facts_is_zero():
    index = StubIndex([])

    recall = person_recall(index, [], RecallQuery([], HIRO, limit=5))

    assert (recall.scoped, recall.unscoped) == (0, 0)


def test_a_packet_survives_the_transcript_file(tmp_path: Path):
    span = span_of("F01")
    original = packet("37", (Anchor(path=span.path, line=span.first),))
    transcript = transcript_of(original)

    restored = load(save(transcript, tmp_path))

    assert restored.turns[0].packet == original


def test_the_packet_table_lists_every_metric_with_its_spread():
    span = span_of("F01")
    anchor = Anchor(path=span.path, line=span.first)
    transcript = transcript_of(packet("37", (anchor,)))
    score = score_packets(transcript, [judged("F01")], hiro_scope())

    text = packet_table("b1", [score, score])

    assert "b1 packets: 2 run(s)" in text
    for name in ("fidelity", "anchor (file)", "anchor (line)", "subject"):
        assert name in text
    assert "± 0.00" in text
