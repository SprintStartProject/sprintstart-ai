"""The agent request of an exit interview."""

from pydantic import Field

from api.schemas import BuddyAgentRequest


class InterviewAgentRequest(BuddyAgentRequest):
    interview_mode: bool = Field(
        default=False,
        description=(
            "True when the agent is running a leaving person's exit interview. The "
            "persona is then the interview prompt "
            "(`GET /offboarding/interview-prompt`) and none of the buddy's own, and "
            "`backend_tools` are the interview's tools. Send it on every hop, for "
            "the same reason as `team_mode`."
        ),
    )
