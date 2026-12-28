import pytest
from fastapi.testclient import TestClient

from compliance_rag.api import create_app


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def ask(client, question, key):
    return client.post("/ask", json={"question": question}, headers={"X-API-Key": key})


def test_key_is_required(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 401
    assert ask(client, "hi", "wrong").status_code == 401


def test_ask_and_audit(client):
    assert ask(client, "What is the minimum CET1 ratio?", "demo-guest").json()["decision"] == "answered"
    assert client.get("/audit", headers={"X-API-Key": "demo-guest"}).status_code == 403
    data = client.get("/audit", headers={"X-API-Key": "demo-officer"}).json()
    assert data["valid"] and data["entries"][0]["user"] == "gita"


def test_page_loads(client):
    assert "Compliance RAG" in client.get("/").text
