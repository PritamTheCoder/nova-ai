"""The /ws endpoint: binary frames carry audio, text frames carry validated JSON messages."""

import logging
from collections.abc import Callable, Iterable, Mapping
from typing import Final
from urllib.parse import urlsplit

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from nova_avatar.conversation.orchestrator import Orchestrator, SendAudio, SendJson
from nova_avatar.transport.messages import CLIENT_MESSAGE_ADAPTER

logger = logging.getLogger(__name__)

# 20 ms of 16 kHz PCM16 is 640 bytes; anything far larger is not a mic frame.
MAX_AUDIO_FRAME_BYTES: Final = 32 * 1024

type OrchestratorFactory = Callable[[SendJson, SendAudio], Orchestrator]

# Browsers let any website open a WebSocket to 127.0.0.1, so the socket admits only NOVA's own
# page: the Host must be this computer (which also stops DNS rebinding), and a browser's Origin
# must be that same host. Clients without an Origin are local programs, not web pages.
LOOPBACK_HOSTS: Final = frozenset({"127.0.0.1", "localhost", "::1"})
POLICY_VIOLATION: Final = 1008


def _hostname(netloc: str) -> str:
    return (urlsplit(f"//{netloc}").hostname or "").lower()


def is_allowed(host: str | None, origin: str | None, allowed_hosts: Iterable[str]) -> bool:
    allowed = LOOPBACK_HOSTS | {name.lower() for name in allowed_hosts}
    if host is None or _hostname(host) not in allowed:
        return False
    if origin is None:
        return True
    parts = urlsplit(origin)
    return parts.scheme in {"http", "https"} and parts.netloc.lower() == host.lower()


def create_router(
    make_orchestrator: OrchestratorFactory, allowed_hosts: Iterable[str] = ()
) -> APIRouter:
    router = APIRouter()
    extra_hosts = tuple(allowed_hosts)

    @router.websocket("/ws")
    async def conversation_socket(websocket: WebSocket) -> None:  # pyright: ignore[reportUnusedFunction]
        host, origin = websocket.headers.get("host"), websocket.headers.get("origin")
        if not is_allowed(host, origin, extra_hosts):
            logger.warning("websocket refused", extra={"host": host, "origin": origin})
            await websocket.close(code=POLICY_VIOLATION)
            return
        await websocket.accept()
        is_open = True

        async def send_json(message: Mapping[str, object]) -> None:
            nonlocal is_open
            if not is_open:
                return
            try:
                await websocket.send_json(dict(message))
            except (WebSocketDisconnect, RuntimeError):
                is_open = False

        async def send_audio(pcm: bytes) -> None:
            nonlocal is_open
            if not is_open:
                return
            try:
                await websocket.send_bytes(pcm)
            except (WebSocketDisconnect, RuntimeError):
                is_open = False

        orchestrator = make_orchestrator(send_json, send_audio)
        logger.info("client connected", extra={"session_id": orchestrator.session_id})
        try:
            while True:
                incoming = await websocket.receive()
                if incoming["type"] == "websocket.disconnect":
                    break
                audio: bytes | None = incoming.get("bytes")
                text: str | None = incoming.get("text")
                if audio is not None:
                    if len(audio) > MAX_AUDIO_FRAME_BYTES:
                        await send_json(_notice("Ignored an oversized audio frame."))
                        continue
                    await orchestrator.handle_audio(audio)
                elif text is not None:
                    try:
                        message = CLIENT_MESSAGE_ADAPTER.validate_json(text)
                    except ValidationError as error:
                        logger.warning(
                            "invalid client message", extra={"errors": error.error_count()}
                        )
                        await send_json(_notice("Ignored an invalid message."))
                        continue
                    await orchestrator.handle_message(message)
        except WebSocketDisconnect:
            pass  # normal browser close
        finally:
            is_open = False
            await orchestrator.close()
            logger.info("client disconnected", extra={"session_id": orchestrator.session_id})

    return router


def _notice(message: str) -> dict[str, object]:
    return {"type": "notice", "level": "warning", "message": message}
