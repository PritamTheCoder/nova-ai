import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field

from nova_avatar.providers.base import (
    ProviderConnectionError,
    ProviderEvent,
    ToolCall,
    ToolSpec,
)


@dataclass
class ConnectCall:
    system_instruction: str
    tool_names: tuple[str, ...]
    resume_handle: str | None


@dataclass
class FakeProvider:
    """A scripted ConversationProvider: tests push events, then inspect what was sent."""

    name: str = "realtime"
    connect_error: ProviderConnectionError | None = None
    avatar: str = ""
    connects: list[ConnectCall] = field(default_factory=list[ConnectCall])
    audio: list[bytes] = field(default_factory=list[bytes])
    texts: list[str] = field(default_factory=list[str])
    tool_results: list[tuple[ToolCall, dict[str, object]]] = field(
        default_factory=list[tuple[ToolCall, dict[str, object]]]
    )
    speech_starts: int = 0
    turn_ends: int = 0
    is_closed: bool = False
    _queue: asyncio.Queue[ProviderEvent | None] = field(
        default_factory=asyncio.Queue[ProviderEvent | None]
    )

    async def connect(
        self, system_instruction: str, tools: Sequence[ToolSpec], resume_handle: str | None
    ) -> None:
        self.connects.append(
            ConnectCall(system_instruction, tuple(t.name for t in tools), resume_handle)
        )
        if self.connect_error is not None:
            raise self.connect_error

    async def send_audio(self, pcm: bytes) -> None:
        self.audio.append(pcm)

    async def send_text(self, text: str) -> None:
        self.texts.append(text)

    async def user_started_speaking(self) -> None:
        self.speech_starts += 1

    async def end_user_turn(self) -> None:
        self.turn_ends += 1

    async def send_tool_result(self, call: ToolCall, result: Mapping[str, object]) -> None:
        self.tool_results.append((call, dict(result)))

    async def events(self) -> AsyncIterator[ProviderEvent]:
        while (event := await self._queue.get()) is not None:
            yield event

    def push(self, *events: ProviderEvent) -> None:
        for event in events:
            self._queue.put_nowait(event)

    def end_stream(self) -> None:
        self._queue.put_nowait(None)

    async def close(self) -> None:
        self.is_closed = True
        self._queue.put_nowait(None)


SETTLE_ROUND_SECONDS = 0.001


async def settle(rounds: int = 20) -> None:
    """Let background tasks run until queued events are processed.

    Each round lets a little real time pass (not just a loop turn): the session store works in
    a thread, which a slower machine (e.g. a CI runner) does not finish within bare yields.
    """
    for _ in range(rounds):
        await asyncio.sleep(SETTLE_ROUND_SECONDS)
