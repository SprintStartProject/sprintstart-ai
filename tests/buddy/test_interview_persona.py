from fastapi.testclient import TestClient

from api.app import app
from buddy.interview_persona import InterviewTool, interview_prompt


def test_the_prompt_names_every_tool_it_relies_on() -> None:
    prompt = interview_prompt()

    for tool in InterviewTool:
        assert f"`{tool.value}`" in prompt


def test_identity_steps_and_rules_are_separate_paragraphs() -> None:
    paragraphs = interview_prompt().split("\n\n")

    assert [p.splitlines()[0][:20] for p in paragraphs] == [
        "You are interviewing",
        "How you work:",
        "Rules:",
    ]


def test_records_are_checked_before_asking_and_answers_confirmed_before_saving() -> (
    None
):
    prompt = interview_prompt()

    check = prompt.index(f"`{InterviewTool.CHECK_RECORDS}`")
    ask = prompt.index("Ask about one thing at a time")
    confirm = prompt.index("ask whether that is right")
    record = prompt.index(f"`{InterviewTool.RECORD_ANSWER}`")
    assert check < ask < confirm < record


def test_used_up_probes_lead_to_new_probes_not_to_the_end() -> None:
    prompt = interview_prompt()

    progress = prompt.index(f"`{InterviewTool.INTERVIEW_PROGRESS}`")
    more = prompt.index(f"`{InterviewTool.KNOWLEDGE_PROBES}`", progress)
    end = prompt.index("End only when the person says they have to go")
    assert progress < more < end


def test_an_answer_the_person_does_not_know_is_left_open() -> None:
    prompt = interview_prompt()

    record = prompt.index(f"`{InterviewTool.RECORD_ANSWER}`")
    assert prompt.index("If they do not know, record nothing", record) > record


def test_a_long_answer_without_a_reason_is_not_recorded() -> None:
    prompt = interview_prompt()

    no_reason = prompt.index("If they do not know, record nothing")
    assert prompt.index("however long the answer is", no_reason) > no_reason


def test_file_questions_stop_after_three_answers_from_outside_their_knowledge() -> None:
    prompt = interview_prompt()

    more_probes = prompt.index(f"`{InterviewTool.KNOWLEDGE_PROBES}` again")
    assert prompt.index("three answers in a row", more_probes) > more_probes


def test_open_topics_come_after_the_files_and_before_the_end() -> None:
    prompt = interview_prompt()

    files = prompt.index("three answers in a row")
    topics = prompt.index("what never appears in code")
    end = prompt.index("End only when the person says they have to go")
    assert files < topics < end
    assert "what their coding assistant remembers" in prompt[topics:end]


def test_every_probe_question_carries_its_file_line_and_link() -> None:
    rules = interview_prompt().split("\n\n")[2].replace("\n", " ")

    assert "names its file and line and gives its link" in rules


def test_the_endpoint_serves_the_same_prompt_and_tools() -> None:
    response = TestClient(app).get("/api/v1/offboarding/interview-prompt")

    assert response.status_code == 200
    assert response.json() == {
        "prompt": interview_prompt(),
        "tools": [tool.value for tool in InterviewTool],
    }
