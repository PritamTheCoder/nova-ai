import pytest

from nova_avatar.conversation.state_machine import ConversationState as S
from nova_avatar.conversation.state_machine import Trigger as T
from nova_avatar.conversation.state_machine import transition


@pytest.mark.parametrize(
    ("start", "trigger", "expected"),
    [
        (S.IDLE, T.SESSION_STARTED, S.LISTENING),
        (S.LISTENING, T.USER_SPEECH_ENDED, S.PROCESSING),
        (S.LISTENING, T.TEXT_SUBMITTED, S.PROCESSING),
        (S.LISTENING, T.FIRST_AUDIO, S.SPEAKING),
        (S.PROCESSING, T.FIRST_AUDIO, S.SPEAKING),
        (S.PROCESSING, T.TURN_COMPLETE, S.LISTENING),
        (S.SPEAKING, T.TURN_COMPLETE, S.SPEAKING),
        (S.SPEAKING, T.PLAYBACK_FINISHED, S.LISTENING),
        (S.SPEAKING, T.INTERRUPTED, S.INTERRUPTED),
        (S.INTERRUPTED, T.USER_SPEECH_ENDED, S.PROCESSING),
        (S.INTERRUPTED, T.FIRST_AUDIO, S.SPEAKING),
        (S.INTERRUPTED, T.PLAYBACK_FINISHED, S.LISTENING),
        (S.SPEAKING, T.PROVIDER_FAILED, S.ERROR),
        (S.ERROR, T.RECONNECT_STARTED, S.RECONNECTING),
        (S.RECONNECTING, T.RECONNECTED, S.LISTENING),
        (S.RECONNECTING, T.PROVIDER_FAILED, S.ERROR),
        (S.SPEAKING, T.SESSION_STOPPED, S.IDLE),
        (S.ERROR, T.SESSION_STOPPED, S.IDLE),
        (S.IDLE, T.PROVIDER_FAILED, S.ERROR),
    ],
)
def test_transition_follows_table(start: S, trigger: T, expected: S) -> None:
    assert transition(start, trigger) is expected


def test_unlisted_pair_keeps_state() -> None:
    assert transition(S.IDLE, T.FIRST_AUDIO) is S.IDLE


def test_every_state_trigger_pair_returns_a_state() -> None:
    assert all(isinstance(transition(s, t), S) for s in S for t in T)


# --- Orchestrator -----------------------------------------------------------------------

import asyncio  # noqa: E402
from collections.abc import Iterator  # noqa: E402
from pathlib import Path  # noqa: E402

from nova_avatar.memory.session_store import SessionStore  # noqa: E402
from nova_avatar.providers.base import (  # noqa: E402
    AudioOut,
    Expression,
    GoingAway,
    NovaTranscript,
    ProviderConnectionError,
    ProviderError,
    ResumptionUpdate,
    ToolCall,
    TurnComplete,
    UserTranscript,
)
from nova_avatar.transport.messages import (  # noqa: E402
    CLIENT_MESSAGE_ADAPTER,
    AvatarMessage,
    CameraMessage,
    PlaybackDoneMessage,
    ResetMessage,
    SetParticipantMessage,
    StartMessage,
    TextMessage,
    VadMessage,
)
from tests.conftest import settle  # noqa: E402
from tests.orchestrator_harness import Harness, make_harness  # noqa: E402


@pytest.fixture
def store(tmp_path: Path) -> Iterator[SessionStore]:
    store = SessionStore(tmp_path / "nova.db")
    yield store
    store.close()


async def start(harness: Harness) -> Harness:
    await harness.orchestrator.handle_message(StartMessage(type="start"))
    await settle()
    return harness


async def test_start_connects_with_tools_and_enters_listening(store: SessionStore) -> None:
    harness = await start(make_harness(store))
    assert harness.state is S.LISTENING
    assert "recall" in harness.provider.connects[0].tool_names
    assert harness.json_messages("provider")[-1]["status"] == "connected"
    await harness.orchestrator.close()


async def test_user_transcript_is_attributed_to_current_speaker(store: SessionStore) -> None:
    harness = await start(make_harness(store))
    await harness.orchestrator.handle_message(
        SetParticipantMessage(type="set_participant", name="Pritam")
    )
    harness.provider.push(UserTranscript("Hello ", False), UserTranscript("NOVA", True))
    await settle()
    turn = store.recent_turns(harness.orchestrator.session_id, 1)[0]
    assert (turn.role, turn.speaker, turn.text) == ("user", "Pritam", "Hello NOVA")
    assert harness.json_messages("participants")[-1]["current"] == "Pritam"
    await harness.orchestrator.close()


async def test_partial_transcripts_are_streamed_to_client(store: SessionStore) -> None:
    harness = await start(make_harness(store))
    harness.provider.push(UserTranscript("Hello ", False), UserTranscript("there", False))
    await settle()
    transcripts = harness.json_messages("transcript")
    assert transcripts[-1]["text"] == "Hello there"
    assert transcripts[-1]["final"] is False
    await harness.orchestrator.close()


async def test_tool_call_result_is_sent_back_to_provider(store: SessionStore) -> None:
    harness = await start(make_harness(store))
    harness.provider.push(ToolCall("c1", "set_current_speaker", {"name": "Sita"}))
    await settle()
    call, result = harness.provider.tool_results[0]
    assert call.call_id == "c1"
    assert result == {"current_speaker": "Sita"}
    await harness.orchestrator.close()


async def test_reconnects_with_resume_handle_after_going_away(store: SessionStore) -> None:
    harness = await start(make_harness(store))
    harness.provider.push(ResumptionUpdate("h1"), GoingAway(5.0))
    await settle()
    assert len(harness.providers) == 2
    assert harness.provider.connects[0].resume_handle == "h1"
    assert harness.providers[0].is_closed
    assert harness.state is S.LISTENING
    assert "RECONNECTING" in harness.states()
    await harness.orchestrator.close()


async def test_falls_back_to_fresh_session_with_memory_when_resume_fails(
    store: SessionStore,
) -> None:
    harness = make_harness(
        store, connect_errors=[None, ProviderConnectionError("expired", is_recoverable=True)]
    )
    await start(harness)
    await harness.orchestrator.handle_message(
        SetParticipantMessage(type="set_participant", name="Pritam")
    )
    harness.provider.push(UserTranscript("I lead the AI section.", True), TurnComplete())
    harness.provider.push(ResumptionUpdate("h1"))
    harness.provider.push(ProviderError("socket closed", is_recoverable=True))
    await settle(60)
    assert [p.connects[0].resume_handle for p in harness.providers] == [None, "h1", None]
    assert "[Pritam] I lead the AI section." in harness.provider.connects[0].system_instruction
    assert harness.state is S.LISTENING
    await harness.orchestrator.close()


async def test_switches_to_pipeline_after_retries_exhausted(store: SessionStore) -> None:
    failure = ProviderConnectionError("down", is_recoverable=True)
    harness = make_harness(
        store, connect_errors=[None, failure, failure, failure], with_pipeline=True
    )
    await start(harness)
    harness.provider.push(ProviderError("network", is_recoverable=True))
    await settle(80)
    assert harness.provider.name == "pipeline"
    assert harness.json_messages("provider")[-1]["status"] == "fallback"
    assert harness.state is S.LISTENING
    await harness.orchestrator.close()


async def test_permanent_error_without_fallback_ends_in_error_with_notice(
    store: SessionStore,
) -> None:
    harness = await start(make_harness(store))
    harness.provider.push(ProviderError("API key invalid", is_recoverable=False))
    await settle(40)
    assert harness.state is S.ERROR
    assert len(harness.providers) == 1
    assert harness.json_messages("notice")[-1]["level"] == "error"
    await harness.orchestrator.close()


async def test_start_without_any_provider_reports_error(store: SessionStore) -> None:
    harness = make_harness(
        store, connect_errors=[ProviderConnectionError("bad key", is_recoverable=False)]
    )
    await start(harness)
    assert harness.state is S.ERROR
    assert harness.json_messages("notice")
    await harness.orchestrator.close()


async def test_mic_audio_is_dropped_while_reconnecting(store: SessionStore) -> None:
    harness = await start(make_harness(store))
    harness.orchestrator.state = S.RECONNECTING
    await harness.orchestrator.handle_audio(b"\x00\x01")
    assert harness.provider.audio == []
    harness.orchestrator.state = S.LISTENING
    await harness.orchestrator.handle_audio(b"\x00\x01")
    assert harness.provider.audio == [b"\x00\x01"]
    await harness.orchestrator.close()


async def test_text_message_is_forwarded_stored_and_enters_processing(store: SessionStore) -> None:
    harness = await start(make_harness(store))
    await harness.orchestrator.handle_message(TextMessage(type="text", text="What is ownership?"))
    assert harness.provider.texts == ["What is ownership?"]
    assert harness.state is S.PROCESSING
    assert store.recent_turns(harness.orchestrator.session_id, 1)[0].text == "What is ownership?"
    await harness.orchestrator.close()


async def test_vad_end_forwards_end_of_turn_and_enters_processing(store: SessionStore) -> None:
    harness = await start(make_harness(store))
    await harness.orchestrator.handle_message(VadMessage(type="vad", speaking=False))
    assert harness.provider.turn_ends == 1
    assert harness.state is S.PROCESSING
    await harness.orchestrator.close()


async def test_turn_metrics_are_reported_on_turn_complete(store: SessionStore) -> None:
    harness = await start(make_harness(store))
    await harness.orchestrator.handle_message(VadMessage(type="vad", speaking=False))
    harness.provider.push(UserTranscript("hi", True), AudioOut(b"a"), TurnComplete())
    await settle()
    metrics = harness.json_messages("metrics")[-1]
    assert isinstance(metrics["first_audio_ms"], int)
    assert isinstance(metrics["turn_ms"], int)
    await harness.orchestrator.close()


async def test_reset_deletes_previous_session(store: SessionStore) -> None:
    harness = await start(make_harness(store))
    old_session = harness.orchestrator.session_id
    harness.provider.push(UserTranscript("remember me", True))
    await settle()
    await harness.orchestrator.handle_message(ResetMessage(type="reset"))
    await settle()
    assert harness.orchestrator.session_id != old_session
    assert store.recent_turns(old_session, 5) == ()
    assert harness.provider.connects[0].resume_handle is None
    await harness.orchestrator.close()


async def test_expression_event_is_sent_to_client(store: SessionStore) -> None:
    harness = await start(make_harness(store))
    harness.provider.push(Expression("happy", "wave"))
    await settle()
    assert harness.json_messages("expression") == [
        {"type": "expression", "emotion": "happy", "gesture": "wave"}
    ]
    await harness.orchestrator.close()


async def test_nova_caption_cues_an_expression_once(store: SessionStore) -> None:
    harness = await start(make_harness(store))
    harness.provider.push(
        NovaTranscript("Ha ", False),
        NovaTranscript("ha, good one. ", False),
        NovaTranscript("So, ", False),
    )
    await settle()
    assert harness.json_messages("expression") == [
        {"type": "expression", "emotion": "laughing", "gesture": "none"}
    ]
    await harness.orchestrator.close()


async def test_each_nova_reply_is_read_for_cues_from_its_start(store: SessionStore) -> None:
    harness = await start(make_harness(store))
    harness.provider.push(
        NovaTranscript("Yes, ", False),
        NovaTranscript("and that's it. ", False),
        TurnComplete(),
        NovaTranscript("No, not Maslow. ", False),
    )
    await settle()
    gestures = [message["gesture"] for message in harness.json_messages("expression")]
    assert gestures == ["nod", "shake_head"]
    await harness.orchestrator.close()


# --- proactive cues ------------------------------------------------------------------------


async def ask_question(harness: Harness) -> None:
    """NOVA asks a question out loud and the browser finishes playing it."""
    harness.provider.push(
        NovaTranscript("What is a hygiene factor? ", False), AudioOut(b"\x00\x00"), TurnComplete()
    )
    await settle()
    await harness.orchestrator.handle_message(
        PlaybackDoneMessage(type="playback_done", received_chunks=1)
    )
    await asyncio.sleep(0.05)
    await settle()


async def test_unanswered_question_gets_one_follow_up(store: SessionStore) -> None:
    harness = await start(make_harness(store, follow_up_seconds=0.01))
    await ask_question(harness)
    cues = [text for text in harness.provider.texts if text.startswith("(Stage cue")]
    assert len(cues) == 1
    assert "hint" in cues[0]
    turns = store.recent_turns(harness.orchestrator.session_id, 5)
    assert all("Stage cue" not in turn.text for turn in turns)
    await harness.orchestrator.close()


async def test_follow_up_reply_ending_in_a_question_is_not_followed_up_again(
    store: SessionStore,
) -> None:
    harness = await start(make_harness(store, follow_up_seconds=0.01))
    await ask_question(harness)
    await ask_question(harness)  # NOVA's hint, which also ends with a question
    cues = [text for text in harness.provider.texts if text.startswith("(Stage cue")]
    assert len(cues) == 1
    await harness.orchestrator.close()


async def test_someone_speaking_cancels_the_follow_up(store: SessionStore) -> None:
    harness = await start(make_harness(store, follow_up_seconds=0.03))
    harness.provider.push(
        NovaTranscript("What is a hygiene factor? ", False), AudioOut(b"\x00\x00"), TurnComplete()
    )
    await settle()
    await harness.orchestrator.handle_message(
        PlaybackDoneMessage(type="playback_done", received_chunks=1)
    )
    await harness.orchestrator.handle_message(VadMessage(type="vad", speaking=True))
    await asyncio.sleep(0.06)
    await settle()
    assert not [text for text in harness.provider.texts if text.startswith("(Stage cue")]
    await harness.orchestrator.close()


async def test_presenter_switching_speaker_cues_a_greeting(store: SessionStore) -> None:
    harness = await start(make_harness(store))
    await harness.orchestrator.handle_message(
        SetParticipantMessage(type="set_participant", name="Asha")
    )
    await settle()
    cue = harness.provider.texts[-1]
    assert cue.startswith("(Stage cue") and "Asha" in cue and "Greet" in cue
    await harness.orchestrator.close()


# --- avatar voices -----------------------------------------------------------------------


async def test_provider_is_built_for_the_avatar_on_screen(store: SessionStore) -> None:
    harness = make_harness(store)
    await harness.orchestrator.handle_message(AvatarMessage(type="avatar", kind="capybara"))
    await start(harness)
    assert harness.provider.avatar == "capybara"
    await harness.orchestrator.close()


async def test_switching_avatar_reconnects_with_its_voice_and_keeps_the_session(
    store: SessionStore,
) -> None:
    harness = await start(make_harness(store))
    harness.provider.push(ResumptionUpdate("handle-1"))
    await settle()
    await harness.orchestrator.handle_message(AvatarMessage(type="avatar", kind="capybara"))
    await settle()
    first, second = harness.providers
    assert first.is_closed and (first.avatar, second.avatar) == ("human", "capybara")
    assert second.connects[0].resume_handle == "handle-1"
    await harness.orchestrator.handle_message(AvatarMessage(type="avatar", kind="capybara"))
    await settle()
    assert len(harness.providers) == 2  # same avatar: no reconnect
    await harness.orchestrator.close()


async def test_rejected_resume_handle_starts_a_fresh_session_instead_of_giving_up(
    store: SessionStore,
) -> None:
    # Each connection takes the next account's key, and another account rejects the handle
    # with a permanent error; that must not push NOVA into offline mode.
    rejected = ProviderConnectionError("invalid resume handle", is_recoverable=False)
    harness = await start(make_harness(store, connect_errors=[None, rejected, None]))
    harness.provider.push(ResumptionUpdate("handle-1"))
    await settle()
    await harness.orchestrator.handle_message(AvatarMessage(type="avatar", kind="capybara"))
    await settle()
    fresh = harness.providers[-1]
    assert len(harness.providers) == 3
    assert fresh.connects[0].resume_handle is None and fresh.avatar == "capybara"
    assert harness.orchestrator.mode == "realtime"
    assert harness.json_messages("provider")[-1]["status"] == "connected"
    await harness.orchestrator.close()


async def test_turn_complete_before_a_tool_answer_does_not_end_novas_turn(
    store: SessionStore,
) -> None:
    # Gemini closes its turn when it hands off to a tool, before saying anything; treating
    # that as the end showed "Ready for your turn" while NOVA was still preparing to answer.
    harness = await start(make_harness(store))
    await harness.orchestrator.handle_message(TextMessage(type="text", text="Teach me Herzberg"))
    harness.provider.push(ToolCall("k1", "search_knowledge", {"query": "herzberg"}), TurnComplete())
    await settle()
    assert harness.state is S.PROCESSING
    assert harness.json_messages("metrics") == []
    harness.provider.push(AudioOut(b"\x00\x00"), TurnComplete())
    await settle()
    assert harness.state is S.SPEAKING  # until the browser finishes playing
    assert harness.json_messages("metrics")[-1]["first_audio_ms"] is not None
    await harness.orchestrator.close()


# --- Groq backup -------------------------------------------------------------------------


async def test_gemini_failure_falls_back_to_groq_before_offline(store: SessionStore) -> None:
    failure = ProviderConnectionError("quota exceeded", is_recoverable=True)
    harness = make_harness(
        store, connect_errors=[None, failure, failure, failure], with_pipeline=True, with_groq=True
    )
    await start(harness)
    harness.provider.push(ProviderError("quota exceeded", is_recoverable=True))
    await settle(80)
    assert harness.provider.name == "groq"
    assert harness.orchestrator.mode == "groq"
    assert harness.json_messages("provider")[-1]["status"] == "fallback"
    assert "Groq" in str(harness.json_messages("notice")[-1]["message"])
    await harness.orchestrator.close()


async def test_offline_mode_never_falls_back_to_an_online_mode(store: SessionStore) -> None:
    # Offline promises that nothing leaves the computer, so a failure stops instead of
    # quietly sending the user's speech to Groq or Gemini.
    failure = ProviderConnectionError("model crashed", is_recoverable=True)
    harness = make_harness(
        store,
        connect_errors=[None, failure, failure, failure, failure],
        with_pipeline=True,
        with_groq=True,
        default_mode="pipeline",
    )
    await start(harness)
    harness.provider.push(ProviderError("model crashed", is_recoverable=True))
    await settle(100)
    assert {provider.name for provider in harness.providers} == {"pipeline"}
    assert harness.json_messages("provider")[-1]["status"] == "failed"
    assert "does not switch to an online mode" in str(
        harness.json_messages("notice")[-1]["message"]
    )
    await harness.orchestrator.close()


class _NamedVision:
    def __init__(self, name: str) -> None:
        self.name = name
        self.questions: list[str] = []

    async def describe(self, jpeg: bytes, question: str) -> str:
        self.questions.append(question)
        return f"seen by {self.name}"


@pytest.mark.parametrize(("mode", "expected"), [("pipeline", "local"), ("realtime", "cloud")])
async def test_offline_mode_looks_with_local_vision_only(
    store: SessionStore, mode: str, expected: str
) -> None:
    cloud, local = _NamedVision("cloud"), _NamedVision("local")
    harness = make_harness(
        store, with_pipeline=True, vision=cloud, local_vision=local, default_mode=mode
    )
    await start(harness)
    await harness.orchestrator.handle_message(CameraMessage(type="camera", enabled=True))
    harness.provider.push(ToolCall("c1", "look_at_camera", {"question": "what is this?"}))
    await settle()
    request_id = harness.json_messages("request_frame")[-1]["request_id"]
    frame = {"type": "frame", "request_id": request_id, "jpeg_b64": "anBlZw=="}
    await harness.orchestrator.handle_message(CLIENT_MESSAGE_ADAPTER.validate_python(frame))
    await settle()
    used = {vision.name for vision in (cloud, local) if vision.questions}
    assert used == {expected}
    await harness.orchestrator.close()


async def test_offline_is_the_last_resort_when_groq_also_fails(store: SessionStore) -> None:
    failure = ProviderConnectionError("down", is_recoverable=True)
    harness = make_harness(
        store,
        connect_errors=[None, failure, failure, failure, failure],
        with_pipeline=True,
        with_groq=True,
    )
    await start(harness)
    harness.provider.push(ProviderError("network", is_recoverable=True))
    await settle(100)
    assert harness.provider.name == "pipeline"
    assert "offline" in str(harness.json_messages("notice")[-1]["message"])
    await harness.orchestrator.close()
