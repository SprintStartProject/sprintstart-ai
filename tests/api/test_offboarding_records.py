import json
from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from api.app import app
from api.dependencies import get_llm, get_store
from llm.base import Message
from llm.errors import LLMUnavailableError
from tests.stubs.llm import StubLLMClient
from tests.stubs.store import StubVectorStore

_URL = "/api/v1/offboarding/records-check"
_BODY = {
    "projectId": "p1",
    "items": [
        {"question": "Why does it retry 7 times?", "path": "app.yml", "excerpt": "7"},
        {"question": "Who to call at the bank?"},
    ],
}


class UnavailableLLM(StubLLMClient):
    def generate(
        self, messages: list[Message], *, temperature: float | None = None
    ) -> str:
        raise LLMUnavailableError("model", None)


@pytest.fixture
def client() -> Generator[TestClient]:
    yield TestClient(app)
    app.dependency_overrides.clear()


def use(llm: StubLLMClient) -> None:
    app.dependency_overrides[get_llm] = lambda: llm
    app.dependency_overrides[get_store] = StubVectorStore


def test_returns_one_verdict_per_item_in_order(client: TestClient) -> None:
    answer = {
        "verdicts": [
            {
                "index": 0,
                "coverage": "answered",
                "answer": "ADR 3.",
                "sources": ["a.md"],
            }
        ]
    }
    use(StubLLMClient(json.dumps(answer)))

    response = client.post(_URL, json=_BODY)

    assert response.status_code == 200
    assert response.json()["verdicts"] == [
        {"coverage": "answered", "answer": "ADR 3.", "sources": ["a.md"]},
        {"coverage": "open", "answer": None, "sources": []},
    ]


def test_an_unavailable_model_is_a_503(client: TestClient) -> None:
    use(UnavailableLLM())

    assert client.post(_URL, json=_BODY).status_code == 503


def test_a_request_without_items_is_rejected(client: TestClient) -> None:
    use(StubLLMClient())

    assert client.post(_URL, json={"projectId": "p1", "items": []}).status_code == 422
