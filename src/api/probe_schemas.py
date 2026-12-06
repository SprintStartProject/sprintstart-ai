"""Request and response of ``POST /offboarding/knowledge-probes``.

Mirrored by the backend's ``offboarding`` module, which sends the files of the leaver's
riskiest areas as it read them at one revision, and turns each probe into a question
with a link to its line.
"""

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from insights.probes import ProbeKind

_CAMEL = ConfigDict(alias_generator=to_camel, populate_by_name=True)
_MAX_FILES = 200
_MAX_PROBES = 200


class ProbeFileSchema(BaseModel):
    model_config = _CAMEL

    repository: str = Field(description="Repository key, e.g. acme/payments.")
    path: str = Field(description="File path inside the repository.")
    content: str = Field(description="The file's text at the revision it was read.")


class KnowledgeProbesRequest(BaseModel):
    model_config = _CAMEL

    files: list[ProbeFileSchema] = Field(max_length=_MAX_FILES)
    limit: int = Field(default=50, ge=1, le=_MAX_PROBES)


class ProbeSchema(BaseModel):
    model_config = _CAMEL

    kind: ProbeKind
    repository: str
    path: str
    line: int = Field(ge=1, description="1-based line of the file as sent.")
    excerpt: str = Field(description="The line, trimmed.")
    reason: str = Field(description="Why this place may hide unwritten knowledge.")
    strength: float = Field(ge=0, le=1, description="For ordering, not a probability.")


class KnowledgeProbesResponse(BaseModel):
    model_config = _CAMEL

    probes: list[ProbeSchema]
