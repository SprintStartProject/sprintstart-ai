from datetime import UTC, datetime

from benchmarks.exit_interview.catalog import FactId, load_facts
from benchmarks.exit_interview.judge import (
    INSTRUCTIONS,
    Judgment,
    LLMJudge,
    key_listing,
    parse_judgment,
    unlocked_only,
)
from benchmarks.exit_interview.transcript import Turn
from tests.stubs.llm import StubLLMClient

KNOWN = {FactId("F01"), FactId("F02")}
NOW = datetime(2026, 11, 30, tzinfo=UTC)


def test_reads_the_ids_the_judge_names():
    raw = '{"question_fact": "F01", "answer_facts": ["F01", "F02"], "evidence": "x"}'

    judgment = parse_judgment(raw, KNOWN)

    assert judgment.question_fact == "F01"
    assert judgment.answer_facts == ["F01", "F02"]
    assert not judgment.parse_failed


def test_drops_ids_outside_the_key_and_repeats():
    raw = '{"question_fact": "F99", "answer_facts": ["F02", "F02", "Z1"]}'

    judgment = parse_judgment(raw, KNOWN)

    assert judgment.question_fact is None
    assert judgment.answer_facts == ["F02"]


def test_an_unreadable_answer_counts_as_nothing_found():
    judgment = parse_judgment("I think it is F01.", KNOWN)

    assert judgment.parse_failed
    assert judgment.answer_facts == []


def test_the_llm_judge_reads_its_model_answer():
    llm = StubLLMClient('```json\n{"question_fact": "F01", "answer_facts": []}\n```')
    judge = LLMJudge(llm, list(load_facts().values()))
    turn = Turn(question="Why 37?", answer="No idea.", asked_at=NOW, answered_at=NOW)

    assert judge.judge(turn).question_fact == "F01"


def turn(question: str) -> Turn:
    return Turn(question=question, answer="", asked_at=NOW, answered_at=NOW)


def test_a_credit_counts_only_once_a_question_has_unlocked_the_fact():
    facts = load_facts()
    turns = [turn("What about Paynova?"), turn("Why exactly 37 per second?")]
    judgments = [
        Judgment(answer_facts=[FactId("F01")]),
        Judgment(answer_facts=[FactId("F01")]),
    ]

    gated = unlocked_only(turns, judgments, facts)

    assert [(j.answer_facts, j.locked_facts) for j in gated] == [
        ([], ["F01"]),
        (["F01"], []),
    ]


def test_the_key_shows_each_topic_as_not_enough():
    fact = load_facts()[FactId("F10")]

    assert key_listing([fact]) == (
        f"F10: {fact.statement} (topic alone, not enough: {fact.topic})"
    )


def test_the_judge_is_told_to_grade_the_record_not_a_bare_confirmation():
    assert "Grade the\n  Recorded text, not the Answer" in INSTRUCTIONS
