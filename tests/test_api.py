import os

from fastapi.testclient import TestClient

from backend.main import create_app


def test_healthz_ok():
    app = create_app()
    client = TestClient(app)
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert "env" in body


def test_chat_requires_api_key_when_configured(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    app = create_app()
    client = TestClient(app)

    r = client.post("/v1/chat", json={"question": "hi"})
    assert r.status_code == 401

    # Patch the actual function used by route module
    import backend.api.chat as chat_api

    monkeypatch.setattr(chat_api, "answer", lambda _prompt: "ok")
    r2 = client.post(
        "/v1/chat",
        headers={"X-API-Key": "secret"},
        json={"question": "hi", "deep_thought": False, "user_location": "深圳(440300)"},
    )
    assert r2.status_code == 200
    assert r2.json()["answer"] == "ok"


def test_rag_summarize(monkeypatch):
    monkeypatch.setenv("API_KEY", "")
    app = create_app()
    client = TestClient(app)

    import backend.api.rag as rag_api

    monkeypatch.setattr(rag_api, "summarize", lambda q: f"ans:{q}")
    r = client.post("/v1/rag/summarize", json={"query": "q"})
    assert r.status_code == 200
    assert r.json()["answer"] == "ans:q"


def test_knowledge_ingest(monkeypatch):
    app = create_app()
    client = TestClient(app)

    import backend.api.knowledge as knowledge_api

    monkeypatch.setattr(
        knowledge_api,
        "ingest",
        lambda: {
            "scan_path": "x",
            "scanned_files": 1,
            "skipped_existing": 0,
            "ingested_files": 1,
            "errors": 0,
            "bm25_rebuilt": False,
            "has_new_data": True,
        },
    )
    r = client.post("/v1/knowledge/ingest")
    assert r.status_code == 200
    assert r.json()["has_new_data"] is True

