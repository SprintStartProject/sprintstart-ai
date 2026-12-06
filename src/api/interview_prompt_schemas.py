"""Response of ``GET /offboarding/interview-prompt``."""

from pydantic import BaseModel, Field


class InterviewPromptResponse(BaseModel):
    prompt: str = Field(description="The system prompt of an exit interview.")
    tools: list[str] = Field(description="The tools the prompt relies on, by name.")
