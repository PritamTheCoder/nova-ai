import base64
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from nova_avatar.application import create_app
from nova_avatar.transport.messages import MAX_FRAME_BYTES
from nova_avatar.transport.websocket import is_allowed
from tests.test_config import make_settings

# The test client defaults to the host "testserver", which the socket rightly refuses.
SOCKET = "ws://127.0.0.1:8765/ws"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = make_settings(GEMINI_API_KEY="sk-secret-value", database_path=tmp_path / "nova.db")
    app = create_app(settings, provider_overrides={})
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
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
    with client.websocket_connect(SOCKET) as socket:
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
    with client.websocket_connect(SOCKET) as socket:
        socket.send_text(json.dumps({"type": "frame", "request_id": "r1", "jpeg_b64": oversize}))
        assert socket.receive_json()["type"] == "notice"


def test_oversize_audio_frame_is_rejected_with_notice(client: TestClient) -> None:
    with client.websocket_connect(SOCKET) as socket:
        socket.send_bytes(b"\x00" * 100_000)
        assert socket.receive_json()["type"] == "notice"


def test_start_without_configured_provider_reports_error(client: TestClient) -> None:
    with client.websocket_connect(SOCKET) as socket:
        socket.send_text(json.dumps({"type": "start"}))
        messages = [socket.receive_json() for _ in range(4)]
        assert {"type": "state", "state": "ERROR"} in messages
        assert any(m["type"] == "notice" and m["level"] == "error" for m in messages)


def test_the_socket_admits_novas_own_page(client: TestClient) -> None:
    with client.websocket_connect(SOCKET, headers={"origin": "http://127.0.0.1:8765"}) as socket:
        socket.send_text("{not json")
        assert socket.receive_json()["type"] == "notice"


@pytest.mark.parametrize(
    "origin", ["https://evil.example", "http://127.0.0.1:9999", "null", "file://"]
)
def test_the_socket_refuses_other_web_pages(client: TestClient, origin: str) -> None:
    # Browsers let any website open a socket to 127.0.0.1; it must not reach NOVA.
    with (
        pytest.raises(WebSocketDisconnect) as refused,
        client.websocket_connect(SOCKET, headers={"origin": origin}),
    ):
        pass
    assert refused.value.code == 1008


@pytest.mark.parametrize(
    ("host", "origin", "extra", "allowed"),
    [
        ("127.0.0.1:8765", None, (), True),  # a local program, not a web page
        ("localhost:8765", "http://localhost:8765", (), True),
        ("[::1]:8765", "http://[::1]:8765", (), True),
        ("evil.example:8765", "http://evil.example:8765", (), False),  # DNS rebinding
        ("evil.example:8765", None, (), False),
        ("nova.lan:8765", "http://nova.lan:8765", ("nova.lan",), True),
        ("localhost:8765", "http://localhost:8766", (), False),
        (None, None, (), False),
    ],
)
def test_socket_policy(
    host: str | None, origin: str | None, extra: tuple[str, ...], allowed: bool
) -> None:
    assert is_allowed(host, origin, extra) is allowed
