"""Gemini Live speech-to-speech provider (google-genai 3.12 async live API)."""

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from typing import Final

from google import genai
from google.genai import errors, types
from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException

from nova_avatar.providers.base import (
    AudioOut,
    GoingAway,
    Interrupted,
    NovaTranscript,
    ProviderConnectionError,
    ProviderError,
    ProviderEvent,
    ResumptionUpdate,
    ToolCall,
    ToolSpec,
    TurnComplete,
    UserTranscript,
)

logger = logging.getLogger(__name__)

INPUT_AUDIO_MIME_TYPE: Final = "audio/pcm;rate=16000"
CONNECT_TIMEOUT_SECONDS: Final = 10.0
# Native-audio tokens accrue ~25/s; values from the Live API best-practices page.
COMPRESSION_TRIGGER_TOKENS: Final = 25_000
COMPRESSION_TARGET_TOKENS: Final = 8_000
# WebSocket close codes / HTTP statuses that retrying cannot fix (bad key, bad model, policy).
_PERMANENT_CODES: Final = frozenset({400, 401, 403, 404, 1007, 1008})
HTTP_TOO_MANY_REQUESTS: Final = 429
WS_INTERNAL_ERROR: Final = 1011  # Live closes with this, reason "...exceeded your current quota..."


def _seconds(duration: str | None) -> float | None:
    if duration is None:
        return None
    try:
        return float(duration.rstrip("s"))
    except ValueError:
        return None


def parse_server_message(message: types.LiveServerMessage) -> tuple[ProviderEvent, ...]:
    """Translate one Live server message into provider events, preserving field order."""
    events: list[ProviderEvent] = []
    content = message.server_content
    if content is not None:
        if content.input_transcription is not None and content.input_transcription.text:
            transcription = content.input_transcription
            events.append(UserTranscript(transcription.text or "", bool(transcription.finished)))
        if content.output_transcription is not None and content.output_transcription.text:
            transcription = content.output_transcription
            events.append(NovaTranscript(transcription.text or "", bool(transcription.finished)))
        if content.model_turn is not None:
            events.extend(
                AudioOut(part.inline_data.data)
                for part in content.model_turn.parts or ()
                if part.inline_data is not None and part.inline_data.data
            )
        if content.interrupted:
            events.append(Interrupted())
        if content.turn_complete:
            events.append(TurnComplete())
    if message.tool_call is not None:
        events.extend(
            ToolCall(call.id or "", call.name or "", dict(call.args or {}))
            for call in message.tool_call.function_calls or ()
        )
    update = message.session_resumption_update
    if update is not None and update.resumable and update.new_handle:
        events.append(ResumptionUpdate(update.new_handle))
    if message.go_away is not None:
        events.append(GoingAway(_seconds(message.go_away.time_left)))
    return tuple(events)


def build_connect_config(
    system_instruction: str,
    tools: Sequence[ToolSpec],
    voice: str | None,
    resume_handle: str | None,
) -> types.LiveConnectConfig:
    speech_config = (
        types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            )
        )
        if voice is not None
        else None
    )
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=system_instruction,
        speech_config=speech_config,
        tools=[
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name=tool.name,
                        description=tool.description,
                        parameters_json_schema=dict(tool.parameters),
                    )
                    for tool in tools
                ]
            )
        ]
        if tools
        else None,
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        context_window_compression=types.ContextWindowCompressionConfig(
            trigger_tokens=COMPRESSION_TRIGGER_TOKENS,
            sliding_window=types.SlidingWindow(target_tokens=COMPRESSION_TARGET_TOKENS),
        ),
        session_resumption=types.SessionResumptionConfig(handle=resume_handle),
    )


# Statuses that mean "this key cannot be used"; another account's key may still work.
_KEY_REJECTED_CODES: Final = frozenset({401, 403})


def _status_code(error: BaseException) -> int | None:
    if isinstance(error, errors.APIError):
        return error.code
    if isinstance(error, ConnectionClosed) and error.rcvd is not None:
        return error.rcvd.code
    if isinstance(error, InvalidStatus):  # HTTP status of a rejected WebSocket handshake
        return error.response.status_code
    return None


def is_recoverable_connect_error(error: BaseException, *, has_alternate_keys: bool) -> bool:
    code = _status_code(error)
    if has_alternate_keys and code in _KEY_REJECTED_CODES:
        return True  # the retry loop builds a new provider, which takes the next key
    return code not in _PERMANENT_CODES


def is_quota_error(error: BaseException) -> bool:
    """Rate or quota exhaustion: this key is spent for now, though another may not be."""
    code = _status_code(error)
    return code == HTTP_TOO_MANY_REQUESTS or (code == WS_INTERNAL_ERROR and "quota" in str(error))


def _is_permanent(error: BaseException) -> bool:
    return _status_code(error) in _PERMANENT_CODES


class GeminiLiveProvider:
    name = "realtime"

    def __init__(
        self,
        api_key: str,
        model: str,
        voice: str | None,
        *,
        has_alternate_keys: bool = False,
        api_version: str | None = None,
        on_quota: Callable[[], None] | None = None,
    ) -> None:
        self._on_quota = on_quota  # tells the key ring this key is spent
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version=api_version) if api_version else None,
        )
        self._has_alternate_keys = has_alternate_keys
        self._model = model
        self._voice = voice
        self._stack: contextlib.AsyncExitStack | None = None
        self._session: genai.live.AsyncSession | None = None
        self._is_closed = False

    async def connect(
        self, system_instruction: str, tools: Sequence[ToolSpec], resume_handle: str | None
    ) -> None:
        config = build_connect_config(system_instruction, tools, self._voice, resume_handle)
        stack = contextlib.AsyncExitStack()
        try:
            self._session = await asyncio.wait_for(
                stack.enter_async_context(
                    self._client.aio.live.connect(model=self._model, config=config)
                ),
                CONNECT_TIMEOUT_SECONDS,
            )
        except TimeoutError as error:
            await stack.aclose()
            raise ProviderConnectionError("Live connect timed out", is_recoverable=True) from error
        except (errors.APIError, WebSocketException, OSError) as error:
            await stack.aclose()
            self._note_quota(error)
            raise ProviderConnectionError(
                f"Live connect failed: {error}",
                is_recoverable=is_recoverable_connect_error(
                    error, has_alternate_keys=self._has_alternate_keys
                ),
            ) from error
        self._stack = stack
        self._is_closed = False

    async def _send(self, action: str, **arguments: object) -> None:
        if self._session is None or self._is_closed:
            return
        try:
            await getattr(self._session, action)(**arguments)
        except ConnectionClosed:
            # The receive loop reports the failure; sending into a dead socket is not an error.
            logger.debug("live send after close dropped", extra={"action": action})

    async def send_audio(self, pcm: bytes) -> None:
        await self._send(
            "send_realtime_input", audio=types.Blob(data=pcm, mime_type=INPUT_AUDIO_MIME_TYPE)
        )

    async def send_text(self, text: str) -> None:
        await self._send("send_realtime_input", text=text)

    async def user_started_speaking(self) -> None:
        """Server-side VAD handles barge-in for Live."""

    async def end_user_turn(self) -> None:
        """Server-side VAD detects end of speech for Live."""

    async def send_tool_result(self, call: ToolCall, result: Mapping[str, object]) -> None:
        await self._send(
            "send_tool_response",
            function_responses=[
                types.FunctionResponse(id=call.call_id, name=call.name, response=dict(result))
            ],
        )

    async def events(self) -> AsyncIterator[ProviderEvent]:
        session = self._session
        if session is None:
            yield ProviderError("not connected", is_recoverable=True)
            return
        while not self._is_closed:
            has_received = False
            try:
                async for message in session.receive():
                    has_received = True
                    for event in parse_server_message(message):
                        yield event
            except (WebSocketException, errors.APIError, OSError) as error:
                if not self._is_closed:
                    self._note_quota(error)
                    yield ProviderError(str(error), is_recoverable=not _is_permanent(error))
                return
            if not has_received and not self._is_closed:
                yield ProviderError("Live connection closed", is_recoverable=True)
                return

    def _note_quota(self, error: BaseException) -> None:
        if self._on_quota is not None and is_quota_error(error):
            self._on_quota()

    async def close(self) -> None:
        self._is_closed = True
        stack, self._stack, self._session = self._stack, None, None
        if stack is not None:
            try:
                await stack.aclose()
            except (WebSocketException, errors.APIError, OSError) as error:
                logger.warning("live close failed", extra={"error": str(error)})
