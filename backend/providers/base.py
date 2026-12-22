"""Provider-neutral events and interfaces. Every conversation provider speaks these."""

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Protocol

# What NOVA's face and body can show. The browser maps these to each avatar.
EMOTIONS: Final = ("neutral", "happy", "laughing", "thinking", "surprised", "concerned", "excited")
GESTURES: Final = (
    "none",
    "nod",
    "shake_head",
    "wave",
    "thumbs_up",
    "shrug",
    "namaste",
    "point",
    "open_hands",
)


@dataclass(frozen=True, slots=True)
class AudioOut:
    pcm: bytes  # PCM16 mono 24 kHz


@dataclass(frozen=True, slots=True)
class UserTranscript:
    text: str
    is_final: bool


@dataclass(frozen=True, slots=True)
class NovaTranscript:
    text: str
    is_final: bool


@dataclass(frozen=True, slots=True)
class Interrupted:
    pass


@dataclass(frozen=True, slots=True)
class TurnComplete:
    pass


@dataclass(frozen=True, slots=True)
class ToolCall:
    call_id: str
    name: str
    arguments: Mapping[str, object] = field(default_factory=dict[str, object])


@dataclass(frozen=True, slots=True)
class Expression:
    emotion: str  # one of EMOTIONS
    gesture: str = "none"  # one of GESTURES


@dataclass(frozen=True, slots=True)
class ResumptionUpdate:
    handle: str


@dataclass(frozen=True, slots=True)
class GoingAway:
    seconds_left: float | None


@dataclass(frozen=True, slots=True)
class ProviderError:
    message: str
    is_recoverable: bool


type ProviderEvent = (
    AudioOut
    | UserTranscript
    | NovaTranscript
    | Interrupted
    | TurnComplete
    | ToolCall
    | Expression
    | ResumptionUpdate
    | GoingAway
    | ProviderError
)


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: Mapping[str, object]  # JSON-schema object


class ConversationProvider(Protocol):
    name: str

    async def connect(
        self, system_instruction: str, tools: Sequence[ToolSpec], resume_handle: str | None
    ) -> None: ...

    async def send_audio(self, pcm: bytes) -> None: ...

    async def send_text(self, text: str) -> None: ...

    async def user_started_speaking(self) -> None: ...

    async def end_user_turn(self) -> None: ...

    async def send_tool_result(self, call: ToolCall, result: Mapping[str, object]) -> None: ...

    def events(self) -> AsyncIterator[ProviderEvent]: ...

    async def close(self) -> None: ...


class VisionProvider(Protocol):
    name: str

    async def describe(self, jpeg: bytes, question: str) -> str: ...


class ProviderConnectionError(Exception):
    """connect() failed; ``is_recoverable`` is False for bad credentials or unknown models."""

    def __init__(self, message: str, *, is_recoverable: bool) -> None:
        super().__init__(message)
        self.is_recoverable = is_recoverable
