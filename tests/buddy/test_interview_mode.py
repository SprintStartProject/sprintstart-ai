from collections.abc import Generator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api.app import app
from api.dependencies import get_llm, get_source_state_store, get_store
from buddy.agent import run_agent_turn
from buddy.interview_persona import InterviewTool, interview_prompt
from llm.base import Message, ToolSpec
from store.source_state_store import SourceStateStore
from tests.stubs.llm import ScriptedLLMClient, StubLLMClient
from tests.stubs.store import StubVectorStore


def _tool(name: str) -> ToolSpec:
    return {
        "name": name,
        "description": f"The {name} tool.",
        "parameters": {"type": "object", "properties": {}},
    }


def test_an_interview_turn_runs_under_the_interview_persona() -> None:
    llm = ScriptedLLMClient([])

    run_agent_turn(
        [Message(role="user", content="Ready when you are.")],
        [_tool(t.value) for t in InterviewTool],
        llm,
        StubVectorStore(),
        interview_mode=True,
    )

    system = llm.chat_calls[0][0]
    assert system["role"] == "system"
    assert "You are interviewing a developer" in (system.get("content") or "")


@pytest.fixture
def client() -> Generator[TestClient, Any, None]:
    llm = StubLLMClient(generate_response="condensed memory note")
    store = StubVectorStore()
    app.dependency_overrides[get_llm] = lambda: llm
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_source_state_store] = lambda: SourceStateStore(
        ":memory:"
    )
    yield TestClient(app)
    app.dependency_overrides.clear()


def _persona_of(client: TestClient, **extra: object) -> str:
    response = client.post(
        "/api/v1/onboarding/buddy/agent",
        json={"messages": [{"role": "user", "content": "Ready."}], **extra},
    )
    assert response.status_code == 200
    return response.json()["messages"][0]["content"]


def test_the_request_asks_for_the_interview_persona_and_nothing_of_the_buddys(
    client: TestClient,
) -> None:
    persona = _persona_of(client, interview_mode=True)

    assert persona.startswith(interview_prompt())
    assert "onboarding buddy" not in persona


def test_a_request_without_interview_mode_is_the_buddy(client: TestClient) -> None:
    persona = _persona_of(client)

    assert not persona.startswith(interview_prompt())
    assert "You are interviewing a developer" not in persona


def test_the_interview_persona_comes_back_on_every_hop_with_the_summary(
    client: TestClient,
) -> None:
    persona = _persona_of(client, interview_mode=True, prior_summary="earlier notes")

    assert persona.startswith(interview_prompt())
    assert "earlier notes" in persona
