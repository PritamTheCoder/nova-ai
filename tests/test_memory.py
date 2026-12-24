from collections.abc import Iterator
from pathlib import Path

import pytest

from nova_avatar.memory.session_store import SessionStore, Summary


@pytest.fixture
def store(tmp_path: Path) -> Iterator[SessionStore]:
    store = SessionStore(tmp_path / "nova.db")
    yield store
    store.close()


@pytest.fixture
def session_id(store: SessionStore) -> str:
    return store.create_session()


def test_unnamed_participants_get_sequential_labels(store: SessionStore, session_id: str) -> None:
    assert store.add_participant(session_id, None).label == "Participant A"
    assert store.add_participant(session_id, None).label == "Participant B"


def test_named_participant_label_is_the_name(store: SessionStore, session_id: str) -> None:
    participant = store.add_participant(session_id, " Pritam ")
    assert (participant.label, participant.display_name) == ("Pritam", "Pritam")


def test_add_participant_is_idempotent_by_name(store: SessionStore, session_id: str) -> None:
    first = store.add_participant(session_id, "Pritam")
    second = store.add_participant(session_id, "  pritam ")
    assert first == second
    assert len(store.participants(session_id)) == 1


def test_blank_name_is_treated_as_unnamed(store: SessionStore, session_id: str) -> None:
    assert store.add_participant(session_id, "   ").label == "Participant A"


def test_rename_participant_keeps_turn_attribution(store: SessionStore, session_id: str) -> None:
    label = store.add_participant(session_id, None).label
    store.add_turn(session_id, "user", label, "AI will replace testers")
    store.add_note(session_id, "fact", "studies CS", label)
    store.rename_participant(session_id, label, "Sita")
    assert store.turns_by_speaker(session_id, "Sita", 5)[0].text == "AI will replace testers"
    assert store.notes(session_id)[0].speaker == "Sita"
    assert [p.label for p in store.participants(session_id)] == ["Sita"]


def test_rename_to_existing_name_merges_into_that_participant(
    store: SessionStore, session_id: str
) -> None:
    store.add_participant(session_id, "Sita")
    label = store.add_participant(session_id, None).label
    store.add_turn(session_id, "user", label, "hello")
    renamed = store.rename_participant(session_id, label, "sita")
    assert renamed.label == "Sita"
    assert len(store.participants(session_id)) == 1
    assert len(store.turns_by_speaker(session_id, "Sita", 5)) == 1


def test_add_turn_ignores_blank_text(store: SessionStore, session_id: str) -> None:
    assert store.add_turn(session_id, "user", None, "   ") is None


def test_recent_turns_are_oldest_first_and_limited(store: SessionStore, session_id: str) -> None:
    for number in range(5):
        store.add_turn(session_id, "user", None, f"turn {number}")
    assert [t.text for t in store.recent_turns(session_id, 3)] == ["turn 2", "turn 3", "turn 4"]


def test_interrupted_flag_round_trips(store: SessionStore, session_id: str) -> None:
    store.add_turn(session_id, "nova", None, "Well, the thing is", is_interrupted=True)
    assert store.recent_turns(session_id, 1)[0].is_interrupted is True


def test_turns_after_returns_later_turns_only(store: SessionStore, session_id: str) -> None:
    first = store.add_turn(session_id, "user", None, "one")
    store.add_turn(session_id, "user", None, "two")
    assert first is not None
    assert [t.text for t in store.turns_after(session_id, first.id)] == ["two"]


def test_summary_round_trips_and_defaults_to_none(store: SessionStore, session_id: str) -> None:
    assert store.summary(session_id) is None
    store.set_summary(session_id, Summary("They discussed ownership.", 7))
    assert store.summary(session_id) == Summary("They discussed ownership.", 7)


def test_delete_session_removes_all_rows(store: SessionStore, session_id: str) -> None:
    store.add_participant(session_id, "Pritam")
    store.add_turn(session_id, "user", "Pritam", "hi")
    store.add_note(session_id, "topic", "AI agents", None)
    store.set_summary(session_id, Summary("s", 1))
    store.delete_session(session_id)
    assert store.participants(session_id) == ()
    assert store.recent_turns(session_id, 10) == ()
    assert store.notes(session_id) == ()
    assert store.summary(session_id) is None


def test_sessions_are_isolated(store: SessionStore) -> None:
    first, second = store.create_session(), store.create_session()
    store.add_turn(first, "user", None, "only in first")
    store.add_participant(first, None)
    assert store.recent_turns(second, 10) == ()
    assert store.add_participant(second, None).label == "Participant A"
