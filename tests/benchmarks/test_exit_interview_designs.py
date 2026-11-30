from benchmarks.exit_interview.backend import InterviewPlan, PlannedQuestion
from benchmarks.exit_interview.designs import FixedQuestionList


class EchoInterviewee:
    def __init__(self) -> None:
        self.asked: list[str] = []

    def answer(self, question: str) -> str:
        self.asked.append(question)
        return f"answer {len(self.asked)}"


def planned(n: int, files: list[str] | None = None) -> PlannedQuestion:
    return PlannedQuestion(
        component="payments", text=f"Question {n}?", type="rationale", files=files or []
    )


def test_b0_asks_each_planned_question_once_and_records_the_answer():
    interviewee = EchoInterviewee()
    design = FixedQuestionList(lambda: [planned(1, ["a.kt"]), planned(2)])

    turns = design.run(interviewee, budget=10)

    assert interviewee.asked == ["Question 1? (Files: a.kt)", "Question 2?"]
    assert [t.recorded for t in turns] == ["answer 1", "answer 2"]
    assert turns[0].files == ["a.kt"]


def test_b0_stops_at_the_budget():
    design = FixedQuestionList(lambda: [planned(n) for n in range(5)])

    assert len(design.run(EchoInterviewee(), budget=2)) == 2


def test_the_plan_reads_the_backend_wire_names():
    plan = InterviewPlan.model_validate(
        {
            "questions": [{"component": "c", "text": "t", "type": "gotcha"}],
            "answeredByRecords": [{"component": "c", "text": "u", "type": "rationale"}],
            "files": 3,
        }
    )

    assert plan.answered_by_records[0].text == "u"
