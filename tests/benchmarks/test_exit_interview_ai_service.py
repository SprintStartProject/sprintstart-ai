import httpx

from benchmarks.exit_interview.ai_service import transient


def test_a_503_or_a_dropped_connection_is_transient_other_errors_are_not() -> None:
    request = httpx.Request("POST", "http://ai/records-check")

    def status(code: int) -> httpx.HTTPStatusError:
        response = httpx.Response(code, request=request)
        return httpx.HTTPStatusError("x", request=request, response=response)

    assert transient(status(503))
    assert transient(httpx.ConnectError("refused", request=request))
    assert not transient(status(500))
    assert not transient(ValueError("bad json"))
