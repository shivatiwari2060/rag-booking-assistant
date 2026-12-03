from datetime import date, timedelta
from unittest.mock import patch

import groq
import httpx
from fastapi.testclient import TestClient

from tests.conftest import groq_reply, mocked_create, use_llm_replies

DOC = b"The internship lasts six months.\n\nThe stipend is 30,000 INR per month."


def test_ingest_rejects_wrong_type_and_empty_file(client: TestClient) -> None:
    r = client.post("/ingest", files={"file": ("notes.docx", b"hello")})
    assert r.status_code == 400 and "Unsupported" in r.json()["detail"]

    r = client.post("/ingest", files={"file": ("empty.txt", b"")})
    assert r.status_code == 400 and "empty" in r.json()["detail"]


def test_full_conversation_with_follow_up_and_booking(client: TestClient) -> None:
    r = client.post(
        "/ingest", files={"file": ("handbook.txt", DOC)}, data={"strategy": "paragraph"}
    )
    assert r.status_code == 200
    assert r.json()["num_chunks"] == 1
    assert client.get("/documents").json()[0]["filename"] == "handbook.txt"

    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    use_llm_replies(
        [
            "It lasts six months [1].",  
            "What is the internship stipend?",
            "30,000 INR per month [1].",
            '{"wants_booking": true, "name": "Asha Rao"}',
            f'{{"wants_booking": true, "email": "asha@example.com", "date": "{tomorrow}", '
            '"time": "15:00"}',
        ]
    )

    r = client.post("/chat", json={"message": "How long is the internship?"})
    body = r.json()
    session_id = body["session_id"]
    assert body["mode"] == "rag" and body["sources"][0]["filename"] == "handbook.txt"

    r = client.post("/chat", json={"session_id": session_id, "message": "and what does it pay?"})
    assert r.json()["standalone_question"] == "What is the internship stipend?"

    r = client.post(
        "/chat", json={"session_id": session_id, "message": "Book an interview, I'm Asha Rao"}
    )
    assert r.json()["mode"] == "booking"

    r = client.post(
        "/chat", json={"session_id": session_id, "message": "asha@example.com, tomorrow 3pm"}
    )
    assert r.json()["booking"]["name"] == "Asha Rao"

    bookings = client.get("/bookings").json()
    assert len(bookings) == 1 and bookings[0]["interview_time"] == "15:00:00"

    history = client.get(f"/chat/{session_id}/history").json()["messages"]
    assert len(history) == 8


def test_unknown_session_returns_404(client: TestClient) -> None:
    r = client.post("/chat", json={"session_id": "does-not-exist", "message": "hi"})
    assert r.status_code == 404


def test_groq_rate_limit_returns_429(client: TestClient) -> None:
    llm = use_llm_replies([])
    rate_limited = groq.RateLimitError(
        "rate limited",
        response=httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com")),
        body=None,
    )
    mocked_create(llm).side_effect = [rate_limited] * 3

    client.post("/ingest", files={"file": ("a.txt", DOC)})
    with patch("app.llm.time.sleep") as fake_sleep:
        r = client.post("/chat", json={"message": "How long is the internship?"})

    assert r.status_code == 429
    assert "rate limit" in r.json()["detail"]
    assert [c.args[0] for c in fake_sleep.call_args_list] == [1, 2]


def test_groq_recovers_after_one_429(client: TestClient) -> None:
    llm = use_llm_replies([])
    rate_limited = groq.RateLimitError(
        "rate limited",
        response=httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com")),
        body=None,
    )
    mocked_create(llm).side_effect = [rate_limited, groq_reply("Six months.")]

    client.post("/ingest", files={"file": ("a.txt", DOC)})
    with patch("app.llm.time.sleep"):
        r = client.post("/chat", json={"message": "How long is the internship?"})
    assert r.status_code == 200 and r.json()["answer"] == "Six months."
