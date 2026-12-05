"""Talks to a running SprintStart backend on behalf of the benchmark.

Settings come from the environment:

- ``BENCH_BACKEND_URL``  base URL of the backend, e.g. ``http://localhost:8080``
- ``BENCH_PROJECT_ID``   the project the benchmark repository is ingested into
- ``BENCH_TOKEN``        a bearer token, or instead:
- ``BENCH_KEYCLOAK_URL``, ``BENCH_USER``, ``BENCH_PASSWORD``  to fetch one
  (realm ``sprintstart``, client ``sprintstart-frontend``)
"""

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import NewType

import httpx
from pydantic import BaseModel, Field

ProjectRef = NewType("ProjectRef", str)
TIMEOUT = httpx.Timeout(900.0)


class PlannedQuestion(BaseModel):
    """One question of the backend's interview plan."""

    component: str
    text: str
    type: str
    files: list[str] = []
    priority: float = 0.0


class InterviewPlan(BaseModel):
    """The backend's interview plan for a departure."""

    questions: list[PlannedQuestion]
    answered_by_records: list[PlannedQuestion] = Field(
        default_factory=list[PlannedQuestion], alias="answeredByRecords"
    )


@dataclass(frozen=True)
class BackendSettings:
    """Where the backend is and how to authenticate against it."""

    url: str
    project: ProjectRef
    token: Callable[[], str]

    @staticmethod
    def from_env() -> "BackendSettings":
        """Reads the settings.

        Keycloak's access tokens live a few minutes and a run takes longer, so with
        ``BENCH_USER`` a fresh token is fetched for every call.
        """
        fixed = os.getenv("BENCH_TOKEN")
        return BackendSettings(
            url=os.environ["BENCH_BACKEND_URL"].rstrip("/"),
            project=ProjectRef(os.environ["BENCH_PROJECT_ID"]),
            token=(lambda: fixed) if fixed else password_token,
        )


def password_token() -> str:
    """A token for ``BENCH_USER`` from Keycloak's password grant."""
    realm = os.environ["BENCH_KEYCLOAK_URL"].rstrip("/") + "/realms/sprintstart"
    response = httpx.post(
        f"{realm}/protocol/openid-connect/token",
        data={
            "grant_type": "password",
            "client_id": "sprintstart-frontend",
            "username": os.environ["BENCH_USER"],
            "password": os.environ["BENCH_PASSWORD"],
        },
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    return str(response.json()["access_token"])


def interview_plan(settings: BackendSettings, leaver: str, limit: int) -> InterviewPlan:
    """The backend's interview plan for one leaving person."""
    url = f"{settings.url}/api/v1/projects/{settings.project}/offboarding"
    response = httpx.post(
        f"{url}/interview-questions",
        params={"leaving": leaver, "limit": limit},
        headers={"Authorization": f"Bearer {settings.token()}"},
        json={},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    return InterviewPlan.model_validate(response.json())


class RiskFile(BaseModel):
    """One file of the backend's risk map for a departure."""

    path: str
    score: float
    reasons: list[str] = []


class RiskMap(BaseModel):
    """The backend's risk map: the files a departure puts at risk, riskiest first."""

    files: list[RiskFile]


def risk_map(settings: BackendSettings, leaver: str, limit: int) -> RiskMap:
    """The files whose knowledge leaves with ``leaver``."""
    url = f"{settings.url}/api/v1/projects/{settings.project}/offboarding/risk"
    response = httpx.get(
        url,
        params={"leaving": leaver, "limit": limit},
        headers={"Authorization": f"Bearer {settings.token()}"},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    return RiskMap.model_validate(response.json())
