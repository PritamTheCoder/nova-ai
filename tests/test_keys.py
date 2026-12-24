from pathlib import Path

import pytest
from google.genai import errors
from websockets.exceptions import ConnectionClosed
from websockets.frames import Close

from nova_avatar.memory.knowledge import KnowledgeBase
from nova_avatar.providers.base import ProviderConnectionError
from nova_avatar.providers.keys import QUOTA_COOLDOWN_SECONDS, KeyLease, KeyRing
from nova_avatar.providers.realtime import is_quota_error, is_recoverable_connect_error


def lend(ring: KeyRing) -> KeyLease:
    lease = ring.next()
    assert lease is not None
    return lease


def test_key_ring_hands_out_keys_round_robin() -> None:
    ring = KeyRing(("a", "b", "c"))
    assert [lend(ring).key for _ in range(4)] == ["a", "b", "c", "a"]


def test_key_ring_reports_one_based_slot_and_size() -> None:
    ring = KeyRing(("a", "b"))
    lend(ring)
    lease = lend(ring)
    assert (lease.slot, len(ring)) == (2, 2)


def test_key_ring_rejects_empty_key_list() -> None:
    with pytest.raises(ValueError, match="at least one"):
        KeyRing(())


@pytest.mark.parametrize("code", [401, 403])
def test_rejected_key_is_recoverable_only_when_another_key_exists(code: int) -> None:
    error = errors.APIError(code, {})
    assert is_recoverable_connect_error(error, has_alternate_keys=True) is True
    assert is_recoverable_connect_error(error, has_alternate_keys=False) is False


def test_unknown_model_stays_permanent_even_with_alternate_keys() -> None:
    error = errors.APIError(404, {})
    assert is_recoverable_connect_error(error, has_alternate_keys=True) is False


def test_key_ring_skips_a_key_out_of_quota_until_it_cools_down() -> None:
    now = [0.0]
    ring = KeyRing(("a", "b"), clock=lambda: now[0])
    ring.mark_out_of_quota(1)
    assert [lend(ring).key for _ in range(3)] == ["b", "b", "b"]
    now[0] = QUOTA_COOLDOWN_SECONDS + 1
    assert {lend(ring).key for _ in range(2)} == {"a", "b"}


def test_key_ring_lends_nothing_when_every_key_is_out_of_quota() -> None:
    ring = KeyRing(("a", "b"))
    ring.mark_out_of_quota(1)
    ring.mark_out_of_quota(2)
    assert ring.next() is None


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            ConnectionClosed(Close(1011, "You exceeded your current quota, check your plan"), None),
            True,
        ),
        (errors.APIError(429, {}), True),
        (ConnectionClosed(Close(1011, "Internal error encountered"), None), False),
        (errors.APIError(503, {}), False),
    ],
)
def test_quota_errors_are_recognised(error: BaseException, expected: bool) -> None:
    assert is_quota_error(error) is expected


def test_quota_exhaustion_is_recoverable() -> None:
    assert is_recoverable_connect_error(errors.APIError(429, {}), has_alternate_keys=False) is True


def test_realtime_factory_rotates_keys_per_session(monkeypatch: pytest.MonkeyPatch) -> None:
    from nova_avatar import application
    from nova_avatar.config import detect_capabilities
    from tests.test_config import make_settings

    created: list[tuple[str, bool]] = []
    voices: list[str | None] = []

    class RecordingProvider:
        name = "realtime"

        def __init__(
            self,
            api_key: str,
            model: str,
            voice: str | None,
            *,
            has_alternate_keys: bool,
            api_version: str | None,
            on_quota: object = None,
        ) -> None:
            created.append((api_key, has_alternate_keys))
            voices.append(voice)

    monkeypatch.setattr(application, "GeminiLiveProvider", RecordingProvider)
    settings = make_settings(GEMINI_API_KEY="a", GEMINI_API_KEY2="b")
    knowledge = KnowledgeBase.load(Path(__file__).parent / "fixtures" / "knowledge")
    factories = application.build_provider_factories(
        settings, detect_capabilities(settings), knowledge
    )
    for _ in range(3):
        factories["realtime"]("human")
    assert created == [("a", True), ("b", True), ("a", True)]
    factories["realtime"]("capybara")
    assert voices == ["Aoede", "Aoede", "Aoede", "Puck"]  # each avatar speaks in its own voice


def _handshake_rejection(status: int) -> BaseException:
    from websockets.datastructures import Headers
    from websockets.exceptions import InvalidStatus
    from websockets.http11 import Response

    return InvalidStatus(Response(status, "rejected", Headers(), b""))


def test_handshake_404_is_permanent() -> None:
    error = _handshake_rejection(404)
    assert is_recoverable_connect_error(error, has_alternate_keys=True) is False


def test_handshake_403_moves_to_the_next_key() -> None:
    error = _handshake_rejection(403)
    assert is_recoverable_connect_error(error, has_alternate_keys=True) is True


async def test_connect_turns_handshake_rejection_into_provider_error() -> None:
    from collections.abc import AsyncIterator
    from contextlib import asynccontextmanager

    from nova_avatar.providers.base import ProviderConnectionError
    from nova_avatar.providers.realtime import GeminiLiveProvider

    class RejectingLive:
        @asynccontextmanager
        async def connect(self, model: str, config: object) -> AsyncIterator[None]:
            raise _handshake_rejection(404)
            yield

    provider = GeminiLiveProvider("k", "gemini-live-1", None)
    provider._client = type("Client", (), {"aio": type("Aio", (), {"live": RejectingLive()})()})()  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
    with pytest.raises(ProviderConnectionError) as raised:
        await provider.connect("system", (), None)
    assert raised.value.is_recoverable is False


def test_live_client_uses_configured_api_version() -> None:
    from nova_avatar.providers.realtime import GeminiLiveProvider

    provider = GeminiLiveProvider("k", "gemini-live-1", None, api_version="v1alpha")
    options = provider._client._api_client._http_options  # pyright: ignore[reportPrivateUsage]
    assert options.api_version == "v1alpha"


def test_realtime_factory_gives_up_when_every_key_is_out_of_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini then fails as unrecoverable, so the session moves on to Groq at once."""
    from collections.abc import Callable

    from nova_avatar import application
    from nova_avatar.config import detect_capabilities
    from tests.test_config import make_settings

    quota_callbacks: list[Callable[[], None]] = []

    class QuotaProvider:
        name = "realtime"

        def __init__(
            self,
            api_key: str,
            model: str,
            voice: str | None,
            *,
            has_alternate_keys: bool,
            api_version: str | None,
            on_quota: Callable[[], None],
        ) -> None:
            quota_callbacks.append(on_quota)

    monkeypatch.setattr(application, "GeminiLiveProvider", QuotaProvider)
    settings = make_settings(GEMINI_API_KEY="a", GEMINI_API_KEY2="b")
    knowledge = KnowledgeBase.load(Path(__file__).parent / "fixtures" / "knowledge")
    factories = application.build_provider_factories(
        settings, detect_capabilities(settings), knowledge
    )
    for _ in range(2):
        factories["realtime"]("human")
        quota_callbacks[-1]()  # this session's key hit its quota
    with pytest.raises(ProviderConnectionError, match="quota") as raised:
        factories["realtime"]("human")
    assert raised.value.is_recoverable is False
