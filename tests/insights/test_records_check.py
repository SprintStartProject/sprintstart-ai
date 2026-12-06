import json

import pytest

from corpus.types import RetrievalFilters, ScoredChunk
from insights import records_check
from insights.interview_prompts import Coverage
from insights.records_check import RecordQuery, Records, check_records
from llm.base import LLMClient, Message
from store.base import VectorStore
from tests.stubs.llm import StubLLMClient
from tests.stubs.store import StubVectorStore

_FILTERS = RetrievalFilters(project_id="p1")


class RecordingLLM(StubLLMClient):
    def __init__(self, answers: list[str]) -> None:
        super().__init__()
        self.answers = answers
        self.prompts: list[list[Message]] = []

    def generate(
        self, messages: list[Message], *, temperature: float | None = None
    ) -> str:
        self.prompts.append(messages)
        return self.answers.pop(0)


@pytest.fixture
def queries_seen(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    def fake_retrieve(
        question: str,
        llm: LLMClient,
        store: VectorStore,
        top_k: int = 5,
        filters: RetrievalFilters | None = None,
    ) -> list[ScoredChunk]:
        assert filters == _FILTERS
        seen.append(question)
        return [ScoredChunk("c1", "a1", "retry.md", "Backoff starts at 1m.", 0.9)]

    monkeypatch.setattr(records_check, "retrieve", fake_retrieve)
    return seen


def verdicts(*coverages: str) -> str:
    entries = [
        {"index": i, "coverage": c, "answer": "From the ADR.", "sources": ["retry.md"]}
        for i, c in enumerate(coverages)
    ]
    return json.dumps({"verdicts": entries})


def records(llm: StubLLMClient) -> Records:
    return Records(llm, StubVectorStore(), _FILTERS)


def test_a_hint_is_searched_along_with_the_question(queries_seen: list[str]) -> None:
    llm = RecordingLLM([verdicts("answered")])
    query = RecordQuery("Why 1 minute?", "RetryPolicy.kt Duration.ofMinutes(1)")

    result = check_records(records(llm), [query])

    assert queries_seen == ["Why 1 minute? RetryPolicy.kt Duration.ofMinutes(1)"]
    assert result[0].coverage == Coverage.ANSWERED
    assert result[0].sources == ("retry.md",)


def test_questions_are_judged_in_batches_of_eight(queries_seen: list[str]) -> None:
    llm = RecordingLLM([verdicts(*["open"] * 8), verdicts("partial", "answered")])
    queries = [RecordQuery(f"Q{n}?") for n in range(10)]

    result = check_records(records(llm), queries)

    assert len(llm.prompts) == 2
    assert [v.coverage for v in result[8:]] == [Coverage.PARTIAL, Coverage.ANSWERED]
    assert len(result) == 10


def test_an_unreadable_judge_answer_leaves_its_batch_open(
    queries_seen: list[str],
) -> None:
    llm = RecordingLLM(["I think they are answered."])

    result = check_records(records(llm), [RecordQuery("A?"), RecordQuery("B?")])

    assert [v.coverage for v in result] == [Coverage.OPEN, Coverage.OPEN]


def test_the_judge_is_told_that_showing_the_value_is_no_reason(
    queries_seen: list[str],
) -> None:
    llm = RecordingLLM([verdicts("open")])

    check_records(records(llm), [RecordQuery("Why 37?")])

    assert (
        "merely shows the code, the value or the file" in llm.prompts[0][0]["content"]
    )


def test_documentation_keeps_its_place_among_the_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ranked = [
        ScoredChunk("c1", "a1", "Retry.kt", "val attempts = 7", 0.9, kind="code"),
        ScoredChunk("c2", "a2", "app.yml", "max-attempts: 7", 0.8),
        ScoredChunk("c3", "a3", "Client.kt", "retry()", 0.7, kind="code"),
        ScoredChunk("c4", "a4", "0003-retry.md", "Backoff from 1m.", 0.2),
    ]
    monkeypatch.setattr(records_check, "retrieve", lambda *a, **k: ranked)

    evidence = records(StubLLMClient()).evidence("Why 7?")

    assert [e.filename for e in evidence] == ["0003-retry.md", "Retry.kt", "app.yml"]


def test_no_questions_no_model_call(queries_seen: list[str]) -> None:
    llm = RecordingLLM([])

    assert check_records(records(llm), []) == []
    assert llm.prompts == []
