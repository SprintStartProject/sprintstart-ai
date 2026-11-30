from fastapi.testclient import TestClient

from api.app import app
from buddy.interview_persona import InterviewTool, interview_prompt


def test_the_prompt_names_every_tool_it_relies_on() -> None:
    prompt = interview_prompt()

    for tool in InterviewTool:
        assert f"`{tool.value}`" in prompt


def test_records_are_checked_before_asking_and_answers_confirmed_before_saving() -> (
    None
):
    prompt = interview_prompt()

    check = prompt.index(f"`{InterviewTool.CHECK_RECORDS}`")
    ask = prompt.index("Ask about one thing at a time")
    confirm = prompt.index("ask whether that is right")
    record = prompt.index(f"`{InterviewTool.RECORD_ANSWER}`")
    assert check < ask < confirm < record


def test_the_endpoint_serves_the_same_prompt_and_tools() -> None:
    response = TestClient(app).get("/api/v1/offboarding/interview-prompt")

    assert response.status_code == 200
    assert response.json() == {
        "prompt": interview_prompt(),
        "tools": [tool.value for tool in InterviewTool],
    }
