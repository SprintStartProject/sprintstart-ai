from buddy.agent import run_agent_turn
from buddy.interview_persona import InterviewTool, interview_prompt
from buddy.persona import build_persona
from llm.base import Message, ToolSpec
from tests.stubs.llm import ScriptedLLMClient
from tests.stubs.store import StubVectorStore


def _tool(name: str) -> ToolSpec:
    return {
        "name": name,
        "description": f"The {name} tool.",
        "parameters": {"type": "object", "properties": {}},
    }


def test_interview_mode_is_the_interview_prompt_not_the_buddy() -> None:
    persona = build_persona([t.value for t in InterviewTool], interview_mode=True)

    assert persona.startswith(interview_prompt())
    assert "onboarding buddy" not in persona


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
