import asyncio
import base64
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from backend.memory.session_store import SessionStore
from backend.providers.base import ToolCall
from backend.providers.vision import (
    VISION_INSTRUCTION,
    WARM_UP_IMAGE,
    LocalQwenVision,
    build_vision_prompt,
)
from backend.transport.messages import CameraMessage, FrameMessage, StartMessage
from tests.conftest import settle
from tests.orchestrator_harness import make_harness


class OverlapDetector:
    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()
        self.loads = 0

    def load(self, _: Path) -> "OverlapDetector":
        self.loads += 1
        return self

    def __call__(self, jpeg: bytes, question: str) -> str:
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.05)
        with self.lock:
            self.active -= 1
        return f"saw {len(jpeg)} bytes for {question}"


async def test_local_vision_serializes_concurrent_calls() -> None:
    detector = OverlapDetector()
    vision = LocalQwenVision(Path("unused"), loader=detector.load)
    results = await asyncio.gather(
        vision.describe(b"a", "q1"), vision.describe(b"bb", "q2"), vision.describe(b"c", "q3")
    )
    assert detector.max_active == 1
    assert detector.loads == 1
    assert results[1] == "saw 2 bytes for q2"


async def test_local_vision_warm_up_loads_once_and_looks_at_a_real_image() -> None:
    # Loading alone proves nothing about image inference, and the first look is the slowest.
    detector = OverlapDetector()
    vision = LocalQwenVision(Path("unused"), loader=detector.load)
    description = await vision.warm_up(b"sample-jpeg")
    await vision.describe(b"a", "q")
    assert detector.loads == 1
    assert description.startswith("saw 11 bytes")


def test_warm_up_image_ships_with_the_backend() -> None:
    assert WARM_UP_IMAGE.read_bytes()[:2] == b"\xff\xd8"  # a JPEG


def test_vision_prompt_forbids_identification_and_emotion_reading() -> None:
    prompt = build_vision_prompt("Who is this?")
    assert prompt.startswith(VISION_INSTRUCTION)
    assert "Do not identify" in prompt
    assert "emotion" in prompt
    assert prompt.endswith("Who is this?")


@pytest.fixture
def store(tmp_path: Path) -> Iterator[SessionStore]:
    store = SessionStore(tmp_path / "nova.db")
    yield store
    store.close()


async def test_frame_reply_with_null_jpeg_reports_camera_off(store: SessionStore) -> None:
    harness = make_harness(store, vision=OverlapDetectorVision())
    await harness.orchestrator.handle_message(StartMessage(type="start"))
    await harness.orchestrator.handle_message(CameraMessage(type="camera", enabled=True))
    await settle()
    harness.provider.push(ToolCall("v1", "look_at_camera", {"question": "what is this?"}))
    await settle()
    request = harness.json_messages("request_frame")[-1]
    await harness.orchestrator.handle_message(
        FrameMessage.model_validate(
            {"type": "frame", "request_id": request["request_id"], "jpeg_b64": None}
        )
    )
    await settle()
    _, result = harness.provider.tool_results[-1]
    assert result["available"] is False
    await harness.orchestrator.close()


async def test_frame_reply_with_jpeg_reaches_vision(store: SessionStore) -> None:
    harness = make_harness(store, vision=OverlapDetectorVision())
    await harness.orchestrator.handle_message(StartMessage(type="start"))
    await harness.orchestrator.handle_message(CameraMessage(type="camera", enabled=True))
    await settle()
    harness.provider.push(ToolCall("v1", "look_at_camera", {"question": "what is this?"}))
    await settle()
    request = harness.json_messages("request_frame")[-1]
    frame = json.dumps(
        {
            "type": "frame",
            "request_id": request["request_id"],
            "jpeg_b64": base64.b64encode(b"jpeg-bytes").decode(),
        }
    )
    await harness.orchestrator.handle_message(FrameMessage.model_validate_json(frame))
    await settle()
    _, result = harness.provider.tool_results[-1]
    assert result == {
        "available": True,
        "description": "10 bytes: what is this?",
        "provenance": "single camera frame just now",
    }
    await harness.orchestrator.close()


async def test_camera_off_skips_frame_request(store: SessionStore) -> None:
    harness = make_harness(store, vision=OverlapDetectorVision())
    await harness.orchestrator.handle_message(StartMessage(type="start"))
    await settle()
    harness.provider.push(ToolCall("v1", "look_at_camera", {"question": "hi"}))
    await settle()
    assert harness.json_messages("request_frame") == []
    assert harness.provider.tool_results[-1][1]["available"] is False
    await harness.orchestrator.close()


class OverlapDetectorVision:
    name = "fake"

    async def describe(self, jpeg: bytes, question: str) -> str:
        return f"{len(jpeg)} bytes: {question}"


async def test_camera_turned_on_after_start_is_still_offered_to_the_model(
    store: SessionStore,
) -> None:
    # The camera can only be switched on after Start, so the connect-time instruction must not
    # tell the model it cannot see; the tool itself reports whether the camera is on.
    harness = make_harness(store, vision=OverlapDetectorVision())
    await harness.orchestrator.handle_message(StartMessage(type="start"))
    await settle()
    instruction = harness.provider.connects[0].system_instruction
    assert "look_at_camera" in instruction
    assert "cannot see right now" not in instruction
    await harness.orchestrator.close()


async def test_instruction_says_no_camera_when_vision_is_switched_off(
    store: SessionStore,
) -> None:
    harness = make_harness(store, vision=None)
    await harness.orchestrator.handle_message(StartMessage(type="start"))
    await settle()
    assert "Camera: unavailable" in harness.provider.connects[0].system_instruction
    await harness.orchestrator.close()
