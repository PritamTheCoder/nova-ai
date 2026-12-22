"""Conversation state machine: a pure, total transition table."""

from enum import StrEnum
from types import MappingProxyType
from typing import Final


class ConversationState(StrEnum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    PROCESSING = "PROCESSING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"
    ERROR = "ERROR"
    RECONNECTING = "RECONNECTING"


class Trigger(StrEnum):
    SESSION_STARTED = "SESSION_STARTED"
    USER_SPEECH_STARTED = "USER_SPEECH_STARTED"
    USER_SPEECH_ENDED = "USER_SPEECH_ENDED"
    TEXT_SUBMITTED = "TEXT_SUBMITTED"
    FIRST_AUDIO = "FIRST_AUDIO"
    TURN_COMPLETE = "TURN_COMPLETE"
    PLAYBACK_FINISHED = "PLAYBACK_FINISHED"
    INTERRUPTED = "INTERRUPTED"
    PROVIDER_FAILED = "PROVIDER_FAILED"
    RECONNECT_STARTED = "RECONNECT_STARTED"
    RECONNECTED = "RECONNECTED"
    SESSION_STOPPED = "SESSION_STOPPED"


S, T = ConversationState, Trigger
# IDLE is included: the very first connect can fail.
_ACTIVE: Final = (S.IDLE, S.LISTENING, S.PROCESSING, S.SPEAKING, S.INTERRUPTED)

# SPEAKING ends on PLAYBACK_FINISHED, not TURN_COMPLETE: the UI says "speaking" until audio stops.
_TRANSITIONS: Final = MappingProxyType(
    {
        (S.IDLE, T.SESSION_STARTED): S.LISTENING,
        (S.LISTENING, T.USER_SPEECH_ENDED): S.PROCESSING,
        (S.LISTENING, T.TEXT_SUBMITTED): S.PROCESSING,
        **{(state, T.FIRST_AUDIO): S.SPEAKING for state in (S.LISTENING, S.PROCESSING)},
        (S.INTERRUPTED, T.FIRST_AUDIO): S.SPEAKING,
        (S.PROCESSING, T.TURN_COMPLETE): S.LISTENING,
        (S.SPEAKING, T.INTERRUPTED): S.INTERRUPTED,
        (S.SPEAKING, T.PLAYBACK_FINISHED): S.LISTENING,
        (S.INTERRUPTED, T.USER_SPEECH_ENDED): S.PROCESSING,
        (S.INTERRUPTED, T.TEXT_SUBMITTED): S.PROCESSING,
        (S.INTERRUPTED, T.PLAYBACK_FINISHED): S.LISTENING,
        **{(state, T.PROVIDER_FAILED): S.ERROR for state in _ACTIVE},
        (S.ERROR, T.RECONNECT_STARTED): S.RECONNECTING,
        (S.RECONNECTING, T.RECONNECTED): S.LISTENING,
        (S.RECONNECTING, T.PROVIDER_FAILED): S.ERROR,
        **{(state, T.SESSION_STOPPED): S.IDLE for state in S},
    }
)


def transition(state: ConversationState, trigger: Trigger) -> ConversationState:
    """Return the next state; pairs outside the table leave the state unchanged."""
    return _TRANSITIONS.get((state, trigger), state)
