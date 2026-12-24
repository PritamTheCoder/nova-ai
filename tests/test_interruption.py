from collections.abc import Iterator
from pathlib import Path

import pytest

from nova_avatar.conversation.state_machine import ConversationState as S
from nova_avatar.memory.session_store import SessionStore
from nova_avatar.providers.base import AudioOut, Interrupted, NovaTranscript, TurnComplete
from nova_avatar.transport.messages import PlaybackDoneMessage, StartMessage, VadMessage
from tests.conftest import settle
from tests.orchestrator_harness import Harness, make_harness


@pytest.fixture
def store(tmp_path: Path) -> Iterator[SessionStore]:
    store = SessionStore(tmp_path / "nova.db")
    yield store
    store.close()


async def started(store: SessionStore) -> Harness:
    harness = make_harness(store)
    await harness.orchestrator.handle_message(StartMessage(type="start"))
    await settle()
    return harness


async def test_interrupted_is_sent_before_any_further_audio(store: SessionStore) -> None:
    harness = await started(store)
    harness.provider.push(AudioOut(b"a"), Interrupted(), AudioOut(b"b"))
    await settle()
    relevant = [
        m if isinstance(m, bytes) else m["type"]
        for m in harness.sent
        if isinstance(m, bytes) or m["type"] == "interrupted"
    ]
    assert relevant == [b"a", "interrupted", b"b"]
    await harness.orchestrator.close()


async def test_interrupted_partial_nova_turn_is_stored_as_interrupted(store: SessionStore) -> None:
    harness = await started(store)
    harness.provider.push(NovaTranscript("Well, the main", False), AudioOut(b"a"), Interrupted())
    await settle()
    turn = store.recent_turns(harness.orchestrator.session_id, 5)[-1]
    assert (turn.role, turn.text, turn.is_interrupted) == ("nova", "Well, the main", True)
    await harness.orchestrator.close()


async def test_state_goes_speaking_interrupted_processing_after_barge_in(
    store: SessionStore,
) -> None:
    harness = await started(store)
    harness.provider.push(AudioOut(b"a"))
    await settle()
    await harness.orchestrator.handle_message(VadMessage(type="vad", speaking=True))
    harness.provider.push(Interrupted())
    await settle()
    await harness.orchestrator.handle_message(VadMessage(type="vad", speaking=False))
    assert harness.states()[-3:] == ["SPEAKING", "INTERRUPTED", "PROCESSING"]
    assert harness.provider.speech_starts == 1
    await harness.orchestrator.close()


async def test_speaking_persists_until_playback_done(store: SessionStore) -> None:
    harness = await started(store)
    harness.provider.push(AudioOut(b"a"), AudioOut(b"b"), TurnComplete())
    await settle()
    assert harness.state is S.SPEAKING
    await harness.orchestrator.handle_message(
        PlaybackDoneMessage(type="playback_done", received_chunks=2)
    )
    assert harness.state is S.LISTENING
    await harness.orchestrator.close()


async def test_stale_playback_done_does_not_end_speaking(store: SessionStore) -> None:
    harness = await started(store)
    harness.provider.push(AudioOut(b"a"), AudioOut(b"b"), TurnComplete())
    await settle()
    await harness.orchestrator.handle_message(
        PlaybackDoneMessage(type="playback_done", received_chunks=1)
    )
    assert harness.state is S.SPEAKING
    await harness.orchestrator.close()


async def test_playback_done_before_turn_complete_finishes_on_turn_complete(
    store: SessionStore,
) -> None:
    harness = await started(store)
    harness.provider.push(AudioOut(b"a"))
    await settle()
    await harness.orchestrator.handle_message(
        PlaybackDoneMessage(type="playback_done", received_chunks=1)
    )
    assert harness.state is S.SPEAKING
    harness.provider.push(TurnComplete())
    await settle()
    assert harness.state is S.LISTENING
    await harness.orchestrator.close()


async def test_flush_after_interruption_returns_to_listening(store: SessionStore) -> None:
    harness = await started(store)
    harness.provider.push(AudioOut(b"a"), Interrupted())
    await settle()
    await harness.orchestrator.handle_message(
        PlaybackDoneMessage(type="playback_done", received_chunks=1)
    )
    assert harness.state is S.LISTENING
    await harness.orchestrator.close()
