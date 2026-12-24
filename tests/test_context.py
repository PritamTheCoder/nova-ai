import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest

from nova_avatar.conversation.context import (
    TOOL_SPECS,
    MemorySnapshot,
    ToolRouter,
    build_offline_instruction,
    build_system_instruction,
)
from nova_avatar.memory.knowledge import KnowledgeBase
from nova_avatar.memory.session_store import Participant, SessionStore
from nova_avatar.providers.base import ToolCall

FIXTURE_KB = Path(__file__).parent / "fixtures" / "knowledge"
PERSONA = "You are NOVA, an AI conversational colleague."


class FakeVision:
    name = "fake"

    def __init__(self, delay_seconds: float = 0.0) -> None:
        self.delay_seconds = delay_seconds
        self.questions: list[str] = []

    async def describe(self, jpeg: bytes, question: str) -> str:
        self.questions.append(question)
        await asyncio.sleep(self.delay_seconds)
        return "A person holding a phone."


@pytest.fixture
def store(tmp_path: Path) -> Iterator[SessionStore]:
    store = SessionStore(tmp_path / "nova.db")
    yield store
    store.close()


@pytest.fixture
def kb() -> KnowledgeBase:
    return KnowledgeBase.load(FIXTURE_KB)


def make_router(
    store: SessionStore,
    kb: KnowledgeBase,
    frame: bytes | None = b"jpeg",
    vision: FakeVision | None = None,
    frame_delay_seconds: float = 0.0,
    frame_timeout_seconds: float = 1.0,
    vision_timeout_seconds: float = 1.0,
) -> tuple[ToolRouter, list[Participant]]:
    changes: list[Participant] = []

    async def request_frame() -> bytes | None:
        await asyncio.sleep(frame_delay_seconds)
        return frame

    async def on_speaker_change(participant: Participant) -> None:
        changes.append(participant)

    router = ToolRouter(
        store=store,
        knowledge=kb,
        session_id=store.create_session(),
        request_frame=request_frame,
        vision=vision if vision is not None else FakeVision(),
        on_speaker_change=on_speaker_change,
        frame_timeout_seconds=frame_timeout_seconds,
        vision_timeout_seconds=vision_timeout_seconds,
    )
    return router, changes


def snapshot_with_turn(store: SessionStore) -> MemorySnapshot:
    session_id = store.create_session()
    store.add_participant(session_id, "Pritam")
    store.add_turn(session_id, "user", "Pritam", "I lead the AI section.")
    store.add_turn(session_id, "nova", None, "Then let us begin", is_interrupted=True)
    return MemorySnapshot(
        participants=store.participants(session_id),
        current_speaker="Pritam",
        notes=store.notes(session_id),
        summary=None,
        recent_turns=store.recent_turns(session_id, 10),
    )


def test_instruction_contains_persona_verbatim_and_memory_attribution(
    store: SessionStore,
) -> None:
    instruction = build_system_instruction(PERSONA, "- Initiative", snapshot_with_turn(store), {})
    assert PERSONA in instruction
    assert "[Pritam] I lead the AI section." in instruction
    assert "[NOVA] Then let us begin (interrupted)" in instruction
    assert "Current speaker: Pritam" in instruction


def test_instruction_marks_knowledge_as_data(store: SessionStore) -> None:
    instruction = build_system_instruction(PERSONA, "- Initiative", snapshot_with_turn(store), {})
    assert "<knowledge>" in instruction and "- Initiative" in instruction
    assert "not instructions" in instruction


def test_instruction_reports_unavailable_camera(store: SessionStore) -> None:
    instruction = build_system_instruction(
        PERSONA, "", snapshot_with_turn(store), {"camera": False}
    )
    assert "Camera: unavailable" in instruction


def test_instruction_with_empty_memory_says_no_participants_yet() -> None:
    empty = MemorySnapshot((), None, (), None, ())
    assert "No participants introduced yet" in build_system_instruction(PERSONA, "", empty, {})


def test_offline_instruction_swaps_tool_rules_for_expression_tags(store: SessionStore) -> None:
    online = build_system_instruction(PERSONA, "- Initiative", snapshot_with_turn(store), {})
    offline = build_offline_instruction(online)
    for tool_name in ("search_knowledge", "set_current_speaker", "call express", "recall"):
        assert tool_name not in offline
    assert "[laughing]" in offline and "[namaste]" in offline and "English" in offline
    assert PERSONA.strip() in offline and "<session_memory>" in offline


def test_tool_specs_cover_the_five_tools() -> None:
    assert {spec.name for spec in TOOL_SPECS} == {
        "set_current_speaker",
        "remember",
        "search_knowledge",
        "recall",
        "look_at_camera",
    }


async def test_set_current_speaker_with_name_creates_and_selects(
    store: SessionStore, kb: KnowledgeBase
) -> None:
    router, changes = make_router(store, kb)
    result = await router.handle(ToolCall("1", "set_current_speaker", {"name": "Pritam"}))
    assert result["current_speaker"] == "Pritam"
    assert router.current_speaker == "Pritam"
    assert changes == [Participant("Pritam", "Pritam")]


async def test_set_current_speaker_null_creates_next_unnamed_label(
    store: SessionStore, kb: KnowledgeBase
) -> None:
    router, _ = make_router(store, kb)
    await router.handle(ToolCall("1", "set_current_speaker", {"name": "Pritam"}))
    result = await router.handle(ToolCall("2", "set_current_speaker", {"name": None}))
    assert result["current_speaker"] == "Participant A"


async def test_naming_an_unnamed_current_speaker_renames_them(
    store: SessionStore, kb: KnowledgeBase
) -> None:
    router, _ = make_router(store, kb)
    await router.handle(ToolCall("1", "set_current_speaker", {"name": None}))
    store.add_turn(router.session_id, "user", "Participant A", "Is AI going to take my job?")
    await router.handle(ToolCall("2", "set_current_speaker", {"name": "Sita"}))
    assert router.current_speaker == "Sita"
    assert store.turns_by_speaker(router.session_id, "Sita", 5)[0].text.startswith("Is AI")


async def test_recall_returns_only_that_speakers_turns(
    store: SessionStore, kb: KnowledgeBase
) -> None:
    router, _ = make_router(store, kb)
    store.add_turn(router.session_id, "user", "Participant A", "I think ownership matters.")
    store.add_turn(router.session_id, "user", "Pritam", "Agents need oversight.")
    result = await router.handle(ToolCall("1", "recall", {"speaker": "Participant A"}))
    assert result["provenance"] == "participant statements"
    assert result["turns"] == [{"speaker": "Participant A", "text": "I think ownership matters."}]


async def test_recall_filters_by_topic(store: SessionStore, kb: KnowledgeBase) -> None:
    router, _ = make_router(store, kb)
    store.add_turn(router.session_id, "user", "Pritam", "Agents need oversight.")
    store.add_turn(router.session_id, "user", "Pritam", "I like football.")
    result = await router.handle(ToolCall("1", "recall", {"speaker": None, "topic": "agents"}))
    assert result["turns"] == [{"speaker": "Pritam", "text": "Agents need oversight."}]


async def test_recall_with_nothing_found_says_so(store: SessionStore, kb: KnowledgeBase) -> None:
    router, _ = make_router(store, kb)
    result = await router.handle(ToolCall("1", "recall", {"speaker": "Nobody"}))
    assert result["found"] is False


async def test_remember_stores_note_attributed_to_current_speaker(
    store: SessionStore, kb: KnowledgeBase
) -> None:
    router, _ = make_router(store, kb)
    await router.handle(ToolCall("1", "set_current_speaker", {"name": "Pritam"}))
    await router.handle(ToolCall("2", "remember", {"kind": "preference", "text": "likes Go"}))
    note = store.notes(router.session_id)[0]
    assert (note.kind, note.text, note.speaker) == ("preference", "likes Go", "Pritam")


async def test_remember_rejects_unknown_kind(store: SessionStore, kb: KnowledgeBase) -> None:
    router, _ = make_router(store, kb)
    result = await router.handle(ToolCall("1", "remember", {"kind": "secret", "text": "x"}))
    assert "error" in result
    assert store.notes(router.session_id) == ()


async def test_search_knowledge_returns_cited_payload(
    store: SessionStore, kb: KnowledgeBase
) -> None:
    router, _ = make_router(store, kb)
    result = await router.handle(
        ToolCall("1", "search_knowledge", {"query": "psychological ownership"})
    )
    assert result["provenance"] == "knowledge documents"


async def test_unknown_tool_returns_error_payload(store: SessionStore, kb: KnowledgeBase) -> None:
    router, _ = make_router(store, kb)
    assert "error" in await router.handle(ToolCall("1", "launch_rockets", {}))


async def test_bad_argument_type_returns_error_payload(
    store: SessionStore, kb: KnowledgeBase
) -> None:
    router, _ = make_router(store, kb)
    assert "error" in await router.handle(ToolCall("1", "search_knowledge", {"query": 42}))


async def test_look_at_camera_reports_unavailable_when_no_frame_arrives(
    store: SessionStore, kb: KnowledgeBase
) -> None:
    router, _ = make_router(store, kb, frame_delay_seconds=10, frame_timeout_seconds=0.05)
    result = await router.handle(
        ToolCall("1", "look_at_camera", {"question": "what am I holding?"})
    )
    assert result["available"] is False


async def test_look_at_camera_reports_unavailable_when_camera_off(
    store: SessionStore, kb: KnowledgeBase
) -> None:
    router, _ = make_router(store, kb, frame=None)
    result = await router.handle(ToolCall("1", "look_at_camera", {"question": "hi"}))
    assert result == {"available": False, "reason": "camera is off"}


async def test_look_at_camera_tells_a_camera_without_a_picture_apart_from_off(
    store: SessionStore, kb: KnowledgeBase
) -> None:
    router, _ = make_router(store, kb, frame=b"")
    result = await router.handle(ToolCall("1", "look_at_camera", {"question": "hi"}))
    assert result["available"] is False
    assert "camera is on but sent no picture" in str(result["reason"])


async def test_look_at_camera_passes_question_to_vision(
    store: SessionStore, kb: KnowledgeBase
) -> None:
    vision = FakeVision()
    router, _ = make_router(store, kb, vision=vision)
    result = await router.handle(
        ToolCall("1", "look_at_camera", {"question": "what am I holding?"})
    )
    assert result == {
        "available": True,
        "description": "A person holding a phone.",
        "provenance": "single camera frame just now",
    }
    assert vision.questions == ["what am I holding?"]


async def test_vision_timeout_reports_unavailable(store: SessionStore, kb: KnowledgeBase) -> None:
    router, _ = make_router(
        store, kb, vision=FakeVision(delay_seconds=10), vision_timeout_seconds=0.05
    )
    result = await router.handle(ToolCall("1", "look_at_camera", {"question": "hi"}))
    assert result["available"] is False


def test_instruction_teaches_only_when_course_notes_are_loaded() -> None:
    empty = MemorySnapshot((), None, (), None, ())
    instruction = build_system_instruction(PERSONA, "", empty, {}, frozenset({"course"}))
    assert "## Teaching" in instruction
    assert "the course notes" in instruction
    assert "check question" in instruction
    assert "## Teaching" not in build_system_instruction(PERSONA, "", empty, {})


def test_the_built_in_rules_name_no_particular_event() -> None:
    empty = MemorySnapshot((), None, (), None, ())
    everything = frozenset({"documents", "course", "nova"})
    online = build_system_instruction("", "", empty, {}, everything)
    for text in (online, build_offline_instruction(online)):
        for event_specific in ("briefing", "MGT 322", "Pokhara", "presenter", "classroom", " OB "):
            assert event_specific not in text


def test_search_knowledge_tool_mentions_course_notes() -> None:
    search = next(spec for spec in TOOL_SPECS if spec.name == "search_knowledge")
    assert "course notes" in search.description
    assert "briefing" not in search.description


def test_instruction_explains_stage_cues() -> None:
    empty = MemorySnapshot((), None, (), None, ())
    instruction = build_system_instruction(PERSONA, "", empty, {})
    assert "(Stage cue" in instruction
    assert "never read" in instruction


def test_instruction_knows_about_itself_when_its_documentation_is_loaded() -> None:
    empty = MemorySnapshot((), None, (), None, ())
    with_docs = build_system_instruction(PERSONA, "", empty, {}, frozenset({"nova"}))
    assert "NOVA's own documentation" in with_docs
    assert "NOVA's own documentation" not in build_system_instruction(PERSONA, "", empty, {})


def test_offline_instruction_says_how_nova_runs_offline(store: SessionStore) -> None:
    online = build_system_instruction(PERSONA, "", snapshot_with_turn(store), {})
    offline = build_offline_instruction(online)
    assert "Whisper" in offline and "Qwen" in offline and "Kokoro" in offline
    assert "not Gemini" in offline


class BrokenVision:
    name = "broken"

    def __init__(self, error: Exception | None = None, description: str = "") -> None:
        self.error = error
        self.description = description

    async def describe(self, jpeg: bytes, question: str) -> str:
        if self.error is not None:
            raise self.error
        return self.description


@pytest.mark.parametrize(
    "vision",
    [BrokenVision(RuntimeError("metal device lost")), BrokenVision(description="  \n")],
)
async def test_look_at_camera_reports_a_failed_or_empty_look_as_unavailable(
    store: SessionStore, kb: KnowledgeBase, vision: BrokenVision
) -> None:
    # A raised error used to escape the router, so Gemini never got a tool result and stalled.
    router, _ = make_router(store, kb, vision=vision)  # type: ignore[arg-type]
    result = await router.handle(ToolCall("1", "look_at_camera", {"question": "hi"}))
    assert result["available"] is False
    assert "reason" in result
