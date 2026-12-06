"""B2: an agent runs the interview with the interview prompt and the five tools.

The model's questions are put to the simulated leaver; its tool calls are answered
by :class:`InterviewTools`. A message that asks nothing ("Recording that now.") gets
a nod and is not counted as a question; three in a row end the interview. An empty
message is not kept in the conversation and the model is asked again: kept, the
empty messages teach the model to send more of them. After two in a row it gets a
short reminder of what it can do. An answer the model records belongs to the turn
just before it, where the person confirmed it.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass

from benchmarks.exit_interview.agent_tools import SPECS, InterviewTools
from benchmarks.exit_interview.designs import DesignName, Interviewee, ask
from benchmarks.exit_interview.transcript import Turn
from llm.base import LLMClient, Message, ToolCall, ToolSpec

OPENING = "Hi, I'm ready for the handover interview. I have about an hour."
STEPS_PER_QUESTION = 4
NOD = "Sure. What's your next question?"
WRAP_UP = 3
REMIND_AFTER = 2
REMINDER = (
    "Nothing came through. Ask your next question, call a tool, or end the "
    "interview with a short summary."
)
logger = logging.getLogger(__name__)


@dataclass
class _Conversation:
    """The agent's messages and the interview's turns so far."""

    messages: list[Message]
    turns: list[Turn]

    def tool_round(
        self, text: str, calls: list[ToolCall], tools: InterviewTools
    ) -> None:
        """Runs the model's tool calls and files what they recorded on the last turn."""
        self.messages.append(
            {"role": "assistant", "content": text, "tool_calls": calls}
        )
        before = len(tools.recorded)
        for call in calls:
            result = tools.run(call)
            self.messages.append(
                {
                    "role": "tool",
                    "content": result,
                    "tool_call_id": call.id,
                    "name": call.name,
                }
            )
        new = tools.recorded[before:]
        if new and self.turns:
            last = self.turns[-1]
            kept = "\n".join([*filter(None, [last.recorded]), *new])
            self.turns[-1] = last.model_copy(update={"recorded": kept})

    def question_round(self, question: str, interviewee: Interviewee) -> None:
        """Puts the model's message to the leaver and appends the reply."""
        turn, answer = ask(interviewee, question, [])
        self.turns.append(turn)
        self.messages.append({"role": "assistant", "content": question})
        self.messages.append({"role": "user", "content": answer})

    def statement_round(self, text: str) -> None:
        """A message that asks nothing: the leaver nods, and no question is counted."""
        logger.info("Agent statement: %.200s", text)
        self.messages.append({"role": "assistant", "content": text})
        self.messages.append({"role": "user", "content": NOD})


class AgentInterview:
    """B2: the interview prompt and its tools, driven by a tool-calling model.

    With B1's prompt and tools (``b1_prompt``, ``B1_SPECS``) the same loop is B1.
    """

    def __init__(
        self,
        llm: LLMClient,
        prompt: str,
        tools: Callable[[], InterviewTools],
        specs: list[ToolSpec] = SPECS,
        name: DesignName = DesignName.B2,
    ) -> None:
        self.llm = llm
        self.prompt = prompt
        self.tools = tools
        self.specs = specs
        self.name = name

    def run(self, interviewee: Interviewee, budget: int) -> list[Turn]:
        """Interviews until ``budget`` questions are asked or the agent wraps up."""
        tools = self.tools()
        talk = _Conversation(
            [
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": OPENING},
            ],
            [],
        )
        statements = 0
        empties = 0
        for _ in range(budget * STEPS_PER_QUESTION):
            if len(talk.turns) >= budget or statements >= WRAP_UP:
                break
            result = self.llm.chat(talk.messages, self.specs)
            text = result.text.strip()
            empties = 0 if result.tool_calls or text else empties + 1
            if result.tool_calls:
                talk.tool_round(result.text, result.tool_calls, tools)
            elif not text:
                if empties >= REMIND_AFTER:
                    logger.info("Empty messages in a row: reminding the agent")
                    talk.messages.append({"role": "user", "content": REMINDER})
                    empties = 0
            elif "?" in text:
                statements = 0
                talk.question_round(text, interviewee)
            else:
                statements += 1
                talk.statement_round(text)
        return talk.turns
