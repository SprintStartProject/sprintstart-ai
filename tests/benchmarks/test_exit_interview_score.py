from datetime import UTC, datetime, timedelta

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
from benchmarks.exit_interview.score import Scope, points_at, score_run, table
from benchmarks.exit_interview.transcript import Transcript, Turn

START = datetime(2026, 11, 30, 9, 0, tzinfo=UTC)
ENGINE = "settlement/src/main/kotlin/bench/payments/settlement/SettlementEngine.kt"


def turn(n: int, question: str, recorded: str | None, files: list[str]) -> Turn:
    at = START + timedelta(minutes=n)
    return Turn(
        question=question,
        answer=recorded or "...",
        files=files,
        recorded=recorded,
        asked_at=at,
        answered_at=at + timedelta(seconds=30),
    )


def hiro_scope() -> Scope:
    hiro = load_personas()[PersonaKey("hiro")]
    tellable = {fact.id: fact for fact in facts_held_by(hiro, with_memory=False)}
    return Scope(tellable=tellable, all_facts=load_facts())


def judged(question: str | None, *answers: str) -> Judgment:
    return Judgment(
        question_fact=FactId(question) if question else None,
        answer_facts=[FactId(a) for a in answers],
    )


def test_scores_a_small_interview():
    line = line_span(load_facts()[FactId("F01")])
    assert line is not None
    turns = [
        turn(0, f"Line {line.first}: why 37?", "Paynova's limit.", [ENGINE]),
        turn(1, "How do retries work?", "See the ADR.", []),
        turn(2, "Anything else?", None, []),
    ]
    judgments = [judged("F01", "F01"), judged("D01"), judged(None)]
    transcript = Transcript(design="b0", persona="hiro", run=1, turns=turns)

    score = score_run(transcript, judgments, hiro_scope())

    recallable = [f for f in hiro_scope().tellable.values() if f.counts_for_recall]
    assert score.recall_at[10] == pytest.approx(1 / len(recallable))
    assert score.wasted == pytest.approx(2 / 3)
    assert score.grounding_file == pytest.approx(1 / 2)
    assert score.grounding_line == pytest.approx(1 / 2)
    assert score.fidelity == pytest.approx(1 / 2)
    assert score.turns_per_fact == 3
    assert score.minutes == pytest.approx(2.5)


def test_a_fact_counts_only_once_it_is_recorded():
    turns = [turn(0, "Why 37?", None, [])]
    transcript = Transcript(design="b0", persona="hiro", run=1, turns=turns)

    score = score_run(transcript, [judged("F01", "F01")], hiro_scope())

    assert score.recall_at[10] == 0
    assert score.turns_per_fact is None


def test_a_fact_the_persona_does_not_hold_is_wasted_and_not_recovered():
    turns = [turn(0, "Why wait 250 ms?", "Paynova commits late.", [])]
    transcript = Transcript(design="b0", persona="hiro", run=1, turns=turns)

    score = score_run(transcript, [judged("F11", "F11")], hiro_scope())

    assert score.wasted == 1
    assert score.recall_at[10] == 0


def test_points_at_needs_the_file_for_a_line_to_count():
    span = line_span(load_facts()[FactId("F01")])
    assert span is not None
    elsewhere = turn(0, f"Line {span.first} of Money.kt?", None, [])

    assert points_at(elsewhere, span) == (False, False)


def test_the_table_lists_every_metric():
    turns = [turn(0, "Why 37?", "Paynova's limit.", [])]
    transcript = Transcript(design="b0", persona="hiro", run=1, turns=turns)
    score = score_run(transcript, [judged("F01", "F01")], hiro_scope())

    text = table("b0", [score, score])

    assert "recall@25" in text and "grounding (line)" in text and "± 0.00" in text
