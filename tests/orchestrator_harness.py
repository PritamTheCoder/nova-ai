from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from nova_avatar.conversation.orchestrator import Orchestrator
from nova_avatar.conversation.state_machine import ConversationState
from nova_avatar.memory.knowledge import KnowledgeBase
from nova_avatar.memory.session_store import SessionStore
from nova_avatar.providers.base import ConversationProvider, ProviderConnectionError, VisionProvider
from tests.conftest import FakeProvider

FIXTURE_KB = Path(__file__).parent / "fixtures" / "knowledge"


@dataclass
class Harness:
    orchestrator: Orchestrator
    store: SessionStore
    providers: list[FakeProvider]
    sent: list[Mapping[str, object] | bytes] = field(default_factory=list)

    @property
    def provider(self) -> FakeProvider:
        return self.providers[-1]

    def json_messages(self, message_type: str) -> list[Mapping[str, object]]:
        return [m for m in self.sent if not isinstance(m, bytes) and m.get("type") == message_type]

    def states(self) -> list[str]:
        return [str(m["state"]) for m in self.json_messages("state")]

    @property
    def state(self) -> ConversationState:
        return self.orchestrator.state


def make_harness(
    store: SessionStore,
    connect_errors: Iterable[ProviderConnectionError | None] = (),
    with_pipeline: bool = False,
    with_groq: bool = False,
    vision: VisionProvider | None = None,
    follow_up_seconds: float = 60.0,
    default_mode: str = "realtime",
    local_vision: VisionProvider | None = None,
) -> Harness:
    errors = list(connect_errors)
    providers: list[FakeProvider] = []
    sent: list[Mapping[str, object] | bytes] = []

    def factory(name: str) -> Callable[[str], ConversationProvider]:
        def create(avatar: str) -> ConversationProvider:
            provider = FakeProvider(
                name=name, connect_error=errors.pop(0) if errors else None, avatar=avatar
            )
            providers.append(provider)
            return provider

        return create

    async def send_json(message: Mapping[str, object]) -> None:
        sent.append(dict(message))

    async def send_audio(pcm: bytes) -> None:
        sent.append(pcm)

    factories = {"realtime": factory("realtime")}
    if with_groq:
        factories["groq"] = factory("groq")
    if with_pipeline:
        factories["pipeline"] = factory("pipeline")
    orchestrator = Orchestrator(
        providers=factories,
        store=store,
        knowledge=KnowledgeBase.load(FIXTURE_KB),
        persona="You are NOVA.",
        vision=vision,
        send_json=send_json,
        send_audio=send_audio,
        retry_delays_seconds=(0, 0, 0),
        follow_up_seconds=follow_up_seconds,
        default_mode=default_mode,
        local_vision=local_vision,
    )
    return Harness(orchestrator, store, providers, sent)
