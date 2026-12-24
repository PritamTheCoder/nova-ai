import asyncio
import base64
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from nova_avatar.memory.session_store import SessionStore
from nova_avatar.providers.base import ToolCall
from nova_avatar.providers.vision import (
    VISION_INSTRUCTION,
    WARM_UP_IMAGE,
    LocalQwenVision,
    build_vision_prompt,
)
from nova_avatar.transport.messages import CameraMessage, FrameMessage, StartMessage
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


# ----- fallback chain ---------------------------------------------------------------------


class _ScriptedVision:
    def __init__(self, name: str, answer: str | Exception) -> None:
        self.name = name
        self._answer = answer
        self.calls = 0

    async def describe(self, jpeg: bytes, question: str) -> str:
        self.calls += 1
        if isinstance(self._answer, Exception):
            raise self._answer
        return self._answer


async def test_fallback_vision_moves_on_when_a_provider_fails_or_sees_nothing() -> None:
    from nova_avatar.providers.vision import FallbackVision

    broken = _ScriptedVision("local", RuntimeError("model crashed"))
    blind = _ScriptedVision("gemini", "  ")
    working = _ScriptedVision("groq", "A red mug.")
    vision = FallbackVision((broken, blind, working))
    assert await vision.describe(b"jpeg", "What is this?") == "A red mug."
    assert (broken.calls, blind.calls, working.calls) == (1, 1, 1)


async def test_fallback_vision_stops_at_the_first_answer() -> None:
    from nova_avatar.providers.vision import FallbackVision

    first, second = _ScriptedVision("local", "A pen."), _ScriptedVision("groq", "unused")
    assert await FallbackVision((first, second)).describe(b"jpeg", "?") == "A pen."
    assert second.calls == 0


async def test_fallback_vision_reports_the_last_failure_when_all_fail() -> None:
    from nova_avatar.providers.vision import FallbackVision

    vision = FallbackVision(
        (_ScriptedVision("local", RuntimeError("a")), _ScriptedVision("groq", RuntimeError("b")))
    )
    with pytest.raises(RuntimeError, match="b"):
        await vision.describe(b"jpeg", "?")


def _vision_chain(**values: object) -> tuple[str, ...]:
    from nova_avatar.application import build_vision_chain
    from nova_avatar.config import detect_capabilities
    from tests.test_config import make_settings

    settings = make_settings(**values)
    return tuple(p.name for p in build_vision_chain(settings, detect_capabilities(settings)))


def test_without_a_local_model_groq_does_the_looking(tmp_path: Path) -> None:
    """Linux or Docker: no MLX model, so the camera works through Groq."""
    assert _vision_chain(GROQ_API_KEY="g") == ("groq",)


def test_vision_chain_runs_local_then_gemini_then_groq(tmp_path: Path) -> None:
    qwen = tmp_path / "qwen"
    qwen.mkdir()
    chain = _vision_chain(
        GEMINI_API_KEY="k", GROQ_API_KEY="g", local_vlm_path=qwen, vision_model="gemini-x"
    )
    assert chain == ("local", "gemini", "groq")


def test_gemini_first_when_chosen_and_nothing_when_off(tmp_path: Path) -> None:
    qwen = tmp_path / "qwen"
    qwen.mkdir()
    common: dict[str, object] = {
        "GEMINI_API_KEY": "k",
        "GROQ_API_KEY": "g",
        "local_vlm_path": qwen,
        "vision_model": "gemini-x",
    }
    assert _vision_chain(**common, vision_provider="gemini") == ("gemini", "local", "groq")
    assert _vision_chain(**common, vision_provider="off") == ()
