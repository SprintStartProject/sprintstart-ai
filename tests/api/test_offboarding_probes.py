from fastapi.testclient import TestClient

from api.app import app

_URL = "/api/v1/offboarding/knowledge-probes"

client = TestClient(app)


def test_returns_the_probes_of_the_files_sent_with_their_lines() -> None:
    body = {
        "files": [
            {
                "repository": "acme/payments",
                "path": "src/Settle.kt",
                "content": "fun settle() {\n    if (lines.size > 37) chunk()\n}\n",
            }
        ],
        "limit": 10,
    }

    response = client.post(_URL, json=body)

    assert response.status_code == 200
    probe = response.json()["probes"][0]
    assert probe["kind"] == "magic_number"
    assert probe["path"] == "src/Settle.kt"
    assert probe["line"] == 2
    assert probe["excerpt"] == "if (lines.size > 37) chunk()"


def test_no_files_no_probes() -> None:
    response = client.post(_URL, json={"files": []})

    assert response.status_code == 200
    assert response.json() == {"probes": []}


def test_the_limit_is_bounded() -> None:
    assert client.post(_URL, json={"files": [], "limit": 0}).status_code == 422
