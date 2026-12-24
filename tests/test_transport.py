import base64
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nova_avatar.application import create_app
from nova_avatar.transport.messages import MAX_FRAME_BYTES
from tests.test_config import make_settings


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = make_settings(GEMINI_API_KEY="sk-secret-value", database_path=tmp_path / "nova.db")
    with TestClient(create_app(settings, provider_overrides={})) as client:
        yield client


def test_health_reports_booleans_only(client: TestClient) -> None:
    response = client.get("/api/health")
    body = response.json()
    assert response.status_code == 200
    assert "sk-secret-value" not in response.text
    assert all(isinstance(value, bool) for value in body["capabilities"].values())
    assert body["knowledge_concepts"] > 0


def test_frontend_index_is_served(client: TestClient) -> None:
    assert client.get("/").status_code == 200


def test_invalid_json_message_yields_notice_and_keeps_socket(client: TestClient) -> None:
    with client.websocket_connect("/ws") as socket:
        socket.send_text("{not json")
        assert socket.receive_json()["type"] == "notice"
        socket.send_text(json.dumps({"type": "launch"}))
        assert socket.receive_json()["type"] == "notice"
        socket.send_text(json.dumps({"type": "set_participant", "name": "Pritam"}))
        assert socket.receive_json() == {
            "type": "participants",
            "items": ["Pritam"],
            "current": "Pritam",
        }


def test_oversize_frame_is_rejected_with_notice(client: TestClient) -> None:
    oversize = base64.b64encode(b"\xff" * (MAX_FRAME_BYTES + 10)).decode()
    with client.websocket_connect("/ws") as socket:
        socket.send_text(json.dumps({"type": "frame", "request_id": "r1", "jpeg_b64": oversize}))
        assert socket.receive_json()["type"] == "notice"


def test_oversize_audio_frame_is_rejected_with_notice(client: TestClient) -> None:
    with client.websocket_connect("/ws") as socket:
        socket.send_bytes(b"\x00" * 100_000)
        assert socket.receive_json()["type"] == "notice"


def test_start_without_configured_provider_reports_error(client: TestClient) -> None:
    with client.websocket_connect("/ws") as socket:
        socket.send_text(json.dumps({"type": "start"}))
        messages = [socket.receive_json() for _ in range(4)]
        assert {"type": "state", "state": "ERROR"} in messages
        assert any(m["type"] == "notice" and m["level"] == "error" for m in messages)
