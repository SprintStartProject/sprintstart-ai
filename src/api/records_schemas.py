"""Request and response of ``POST /offboarding/records-check``.

Called by the backend's ``offboarding`` module (the ``check_records`` interview tool)
before a question is put to the leaver, so nobody is asked what is written down.
"""

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from api.schemas import ProjectScopedRequest
from insights.interview_prompts import Coverage

_CAMEL = ConfigDict(alias_generator=to_camel, populate_by_name=True)
_MAX_ITEMS = 50


class RecordsCheckItem(BaseModel):
    model_config = _CAMEL

    question: str = Field(
        min_length=1, description="The question as it would be asked."
    )
    path: str | None = Field(
        default=None, description="The file the question is about."
    )
    excerpt: str | None = Field(default=None, description="The line it is about.")

    @property
    def hint(self) -> str:
        """What is searched along with the question."""
        return " ".join(part for part in (self.path, self.excerpt) if part)


class RecordsCheckRequest(ProjectScopedRequest):
    model_config = _CAMEL

    items: list[RecordsCheckItem] = Field(min_length=1, max_length=_MAX_ITEMS)


class RecordsVerdictSchema(BaseModel):
    model_config = _CAMEL

    coverage: Coverage = Field(description="answered, partial or open.")
    answer: str | None = Field(
        default=None, description="What the records say, for answered and partial."
    )
    sources: list[str] = Field(
        default_factory=list[str], description="Files the answer comes from."
    )


class RecordsCheckResponse(BaseModel):
    model_config = _CAMEL

    verdicts: list[RecordsVerdictSchema] = Field(description="One per item, in order.")
