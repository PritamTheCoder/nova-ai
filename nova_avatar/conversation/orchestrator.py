"""One Orchestrator per browser connection: provider lifecycle, state, memory, tools, metrics."""

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from nova_avatar.conversation.context import (
    STAGE_CUE_PREFIX,
    TOOL_SPECS,
    MemorySnapshot,
    ToolRouter,
    build_system_instruction,
)
from nova_avatar.conversation.cues import cue_for
from nova_avatar.conversation.state_machine import ConversationState, Trigger, transition
from nova_avatar.memory.knowledge import KnowledgeBase
from nova_avatar.memory.session_store import Participant, SessionStore, Summary, Turn
from nova_avatar.providers.base import (
    AudioOut,
    ConversationProvider,
    Expression,
    GoingAway,
    Interrupted,
    NovaTranscript,
    ProviderConnectionError,
    ProviderError,
    ProviderEvent,
    ResumptionUpdate,
    ToolCall,
    TurnComplete,
    UserTranscript,
    VisionProvider,
)
from nova_avatar.transport.messages import (
    AvatarMessage,
    CameraMessage,
    ClientMessage,
    FrameMessage,
    ModeMessage,
    PlaybackDoneMessage,
    ResetMessage,
    SetParticipantMessage,
    StartMessage,
    StopMessage,
    TextMessage,
    VadMessage,
)

logger = logging.getLogger(__name__)

type SendJson = Callable[[Mapping[str, object]], Awaitable[None]]
type SendAudio = Callable[[bytes], Awaitable[None]]
type Summarizer = Callable[[str], Awaitable[str]]

DEFAULT_RETRY_DELAYS_SECONDS: Final = (0.0, 0.5, 1.0, 2.0, 4.0)
PROCESSING_TIMEOUT_SECONDS: Final = 12.0
VERBATIM_TURNS: Final = 12
SUMMARIZE_AFTER_TURNS: Final = 24
# Quiet seconds after NOVA asks a question before it follows up once, unprompted.
FOLLOW_UP_SECONDS: Final = 12.0
DEFAULT_AVATAR: Final = "human"
# Offline mode is a promise that nothing leaves the computer: it never falls back to an online
# mode by itself, and it looks through the camera with local vision only.
LOCAL_ONLY_MODE: Final = "pipeline"
# When Gemini cannot be reached: Groq in the cloud first (fast, needs internet), then offline.
FALLBACKS: Final = (
    ("groq", "Gemini is unavailable: switched to the Groq backup."),
    ("pipeline", "Switched to offline mode."),
)  # what the browser shows until it says otherwise
_DROP_AUDIO_STATES: Final = frozenset(
    {ConversationState.IDLE, ConversationState.ERROR, ConversationState.RECONNECTING}
)


@dataclass
class _TurnTimer:
    started_at: float | None = None
    user_final_at: float | None = None
    first_event_at: float | None = None
    first_audio_at: float | None = None
    vision_ms: int | None = None

    def elapsed_ms(self, moment: float | None) -> int | None:
        if self.started_at is None or moment is None:
            return None
        return max(0, round((moment - self.started_at) * 1000))


class Orchestrator:
    def __init__(
        self,
        providers: Mapping[str, Callable[[str], ConversationProvider]],  # built per avatar
        store: SessionStore,
        knowledge: KnowledgeBase,
        persona: str,
        vision: VisionProvider | None,
        send_json: SendJson,
        send_audio: SendAudio,
        clock: Callable[[], float] = time.monotonic,
        default_mode: str = "realtime",
        summarizer: Summarizer | None = None,
        retry_delays_seconds: Sequence[float] = DEFAULT_RETRY_DELAYS_SECONDS,
        follow_up_seconds: float = FOLLOW_UP_SECONDS,
        local_vision: VisionProvider | None = None,  # the only vision offline mode may use
    ) -> None:
        self._providers = providers
        self._store = store
        self._knowledge = knowledge
        self._persona = persona
        self._vision = vision
        self._local_vision = local_vision
        self._send_json = send_json
        self._send_audio = send_audio
        self._clock = clock
        self._summarizer = summarizer
        self._retry_delays_seconds = tuple(retry_delays_seconds)
        self._follow_up_seconds = follow_up_seconds
        self.mode = default_mode if default_mode in providers else next(iter(providers), "")
        self.state = ConversationState.IDLE
        self.session_id = store.create_session()
        self._router = self._new_router()
        self._provider: ConversationProvider | None = None
        self._generation = 0
        self._resume_handle: str | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._frame_requests: dict[str, asyncio.Future[bytes | None]] = {}
        self._is_camera_enabled = False
        self._avatar = DEFAULT_AVATAR
        self._user_text = ""
        self._nova_text = ""
        self._cued_upto = 0  # caption up to here was already read for expression cues
        self._chunks_sent = 0
        self._chunks_received = 0
        self._is_turn_done = True
        self._last_event_at = clock()
        self._timer = _TurnTimer()
        self._is_summarizing = False
        self._open_question = 0  # bumps per NOVA question; 0 = nothing waiting for an answer
        self._is_following_up = False
        self._is_tool_handoff = False  # a tool was called and NOVA has not answered yet

    # ----- lifecycle ------------------------------------------------------------------------

    def _new_router(self) -> ToolRouter:
        return ToolRouter(
            store=self._store,
            knowledge=self._knowledge,
            session_id=self.session_id,
            request_frame=self._request_frame,
            vision=self._vision_for(self.mode),
            on_speaker_change=self._on_speaker_change,
        )

    def _vision_for(self, mode: str) -> VisionProvider | None:
        return self._local_vision if mode == LOCAL_ONLY_MODE else self._vision

    def _spawn(self, coroutine: Coroutine[object, object, None]) -> None:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _fire(self, trigger: Trigger) -> None:
        new_state = transition(self.state, trigger)
        if new_state is not self.state:
            self.state = new_state
            await self._send_json({"type": "state", "state": new_state.value})
            if new_state is ConversationState.LISTENING and self._open_question:
                self._spawn(self._follow_up(self._open_question))

    async def _notice(self, level: str, message: str) -> None:
        await self._send_json({"type": "notice", "level": level, "message": message})

    async def _provider_status(self, status: str) -> None:
        await self._send_json({"type": "provider", "name": self.mode, "status": status})

    async def _memory_snapshot(self) -> MemorySnapshot:
        summary = await asyncio.to_thread(self._store.summary, self.session_id)
        turns = (
            await asyncio.to_thread(
                self._store.turns_after, self.session_id, summary.covers_through_turn_id
            )
            if summary is not None
            else await asyncio.to_thread(
                self._store.recent_turns, self.session_id, SUMMARIZE_AFTER_TURNS
            )
        )
        return MemorySnapshot(
            participants=await asyncio.to_thread(self._store.participants, self.session_id),
            current_speaker=self._router.current_speaker,
            notes=await asyncio.to_thread(self._store.notes, self.session_id),
            summary=summary,
            recent_turns=turns[-SUMMARIZE_AFTER_TURNS:],
        )

    async def _connect(self, mode: str, resume_handle: str | None) -> None:
        """Connect a provider for ``mode``; raises ProviderConnectionError on failure.

        Each connection takes the next account's key, and a resume handle from another
        account is rejected (sometimes as permanent), so a failed resume is retried once as
        a fresh session rebuilt from NOVA's own memory before the failure counts.
        """
        if resume_handle is None:
            await self._connect_once(mode, None)
            return
        try:
            await self._connect_once(mode, resume_handle)
        except ProviderConnectionError as error:
            logger.warning("resume rejected; starting fresh", extra={"error": str(error)})
            self._resume_handle = None
            await self._connect_once(mode, None)

    async def _connect_once(self, mode: str, resume_handle: str | None) -> None:
        factory = self._providers.get(mode)
        if factory is None:
            reason = (
                f"{mode} mode is not available on this machine."
                if mode
                else "No conversation provider is configured. Add GEMINI_API_KEY to .env."
            )
            raise ProviderConnectionError(reason, is_recoverable=False)
        provider = factory(self._avatar)
        instruction = build_system_instruction(
            self._persona,
            self._knowledge.digest(),
            await self._memory_snapshot(),
            # The camera is switched on after Start, so offer the tool whenever vision exists;
            # the tool itself says when the camera is off.
            {"camera": self._vision_for(mode) is not None},
            self._knowledge.collections,
        )
        try:
            await provider.connect(instruction, TOOL_SPECS, resume_handle)
        except ProviderConnectionError:
            await provider.close()
            raise
        self.mode = mode
        self._router.use_vision(self._vision_for(mode))
        self._provider = provider
        self._generation += 1
        self._spawn(self._consume(provider, self._generation))

    async def _disconnect(self) -> None:
        provider, self._provider = self._provider, None
        self._generation += 1
        if provider is not None:
            await provider.close()

    async def _start(self) -> None:
        if self.state is not ConversationState.IDLE:
            return
        try:
            await self._connect(self.mode, None)
        except ProviderConnectionError as error:
            await self._fire(Trigger.PROVIDER_FAILED)
            await self._provider_status("failed")
            if error.is_recoverable:
                self._spawn(self._recover(is_recoverable=True))
            else:
                await self._fallback_or_fail(str(error))
            return
        await self._fire(Trigger.SESSION_STARTED)
        await self._provider_status("connected")
        await self._send_participants()

    async def _recover(self, is_recoverable: bool) -> None:
        await self._disconnect()
        await self._fire(Trigger.PROVIDER_FAILED)
        if is_recoverable:
            await self._fire(Trigger.RECONNECT_STARTED)
            await self._provider_status("reconnecting")
            handle = self._resume_handle
            for delay in self._retry_delays_seconds:
                await asyncio.sleep(delay)
                try:
                    await self._connect(self.mode, handle)
                except ProviderConnectionError as error:
                    logger.warning("reconnect failed", extra={"error": str(error)})
                    if not error.is_recoverable:
                        break
                    # A rejected resume handle is retried as a fresh session rebuilt from memory.
                    handle = self._resume_handle = None
                    continue
                await self._fire(Trigger.RECONNECTED)
                await self._provider_status("connected")
                return
        await self._fallback_or_fail(
            "NOVA lost its connection. Check the network, then press Reset or type to retry."
        )

    async def _fallback_or_fail(self, reason: str) -> None:
        if self.mode == LOCAL_ONLY_MODE:  # never send an offline user's speech online unasked
            await self._provider_status("failed")
            await self._notice(
                "error",
                f"{reason} Offline mode does not switch to an online mode by itself; "
                "choose Gemini or Groq in Setup if you want to.",
            )
            return
        for mode, notice in FALLBACKS:
            if mode == self.mode or mode not in self._providers:
                continue
            await self._fire(Trigger.RECONNECT_STARTED)
            try:
                await self._connect(mode, None)
            except ProviderConnectionError as error:
                logger.warning("fallback failed", extra={"mode": mode, "error": str(error)})
                await self._fire(Trigger.PROVIDER_FAILED)
                continue
            await self._fire(Trigger.RECONNECTED)
            await self._provider_status("fallback")
            await self._notice("warning", notice)
            return
        await self._provider_status("failed")
        await self._notice("error", reason)

    async def close(self) -> None:
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self._disconnect()
        for future in self._frame_requests.values():
            future.cancel()

    # ----- provider events ------------------------------------------------------------------

    async def _consume(self, provider: ConversationProvider, generation: int) -> None:
        async for event in provider.events():
            if generation != self._generation:
                return
            self._last_event_at = self._clock()
            if isinstance(event, GoingAway | ProviderError):
                recoverable = isinstance(event, GoingAway) or event.is_recoverable
                logger.info("provider ended", extra={"event": repr(event)})
                self._spawn(self._recover(is_recoverable=recoverable))
                return
            await self._on_event(provider, event)
        if generation == self._generation:
            self._spawn(self._recover(is_recoverable=True))

    async def _on_event(self, provider: ConversationProvider, event: ProviderEvent) -> None:
        if self._timer.started_at is not None and self._timer.first_event_at is None:
            self._timer.first_event_at = self._clock()
        match event:
            case UserTranscript(text=text, is_final=is_final):
                self._open_question = 0
                self._user_text += text
                await self._send_transcript("user", self._user_text, final=False)
                if is_final:
                    await self._finalize_user()
            case NovaTranscript(text=text):
                await self._finalize_user()
                self._nova_text += text
                await self._send_transcript("nova", self._nova_text, final=False)
                cue = cue_for(self._nova_text[self._cued_upto :])
                if cue is not None:
                    self._cued_upto = len(self._nova_text)
                    await self._send_expression(cue)
            case AudioOut(pcm=pcm):
                await self._finalize_user()
                if self._timer.first_audio_at is None:
                    self._timer.first_audio_at = self._clock()
                self._is_turn_done = False
                await self._fire(Trigger.FIRST_AUDIO)
                self._chunks_sent += 1
                await self._send_audio(pcm)
            case Interrupted():
                await self._send_json({"type": "interrupted"})
                await self._finalize_nova(is_interrupted=True)
                self._is_turn_done = True
                await self._fire(Trigger.INTERRUPTED)
            case TurnComplete() if (
                self._is_tool_handoff and self.state is ConversationState.PROCESSING
            ):
                # Gemini closes its turn when it hands off to a tool, before saying anything;
                # the answer comes after the tool result (the watchdog covers a silent model).
                self._is_tool_handoff = False
            case TurnComplete():
                self._is_tool_handoff = False
                await self._finalize_user()
                await self._finalize_nova(is_interrupted=False)
                await self._report_metrics()
                self._is_turn_done = True
                if self.state is ConversationState.PROCESSING:
                    await self._fire(Trigger.TURN_COMPLETE)
                elif self._chunks_received >= self._chunks_sent:
                    await self._fire(Trigger.PLAYBACK_FINISHED)
            case ToolCall():
                self._is_tool_handoff = True
                await self._finalize_user()
                self._spawn(self._run_tool(provider, event))
            case Expression():
                await self._send_expression(event)
            case ResumptionUpdate(handle=handle):
                self._resume_handle = handle
            case GoingAway() | ProviderError():
                pass  # handled in _consume

    async def _run_tool(self, provider: ConversationProvider, call: ToolCall) -> None:
        started = self._clock()
        result = await self._router.handle(call)
        if call.name == "look_at_camera":
            self._timer.vision_ms = round((self._clock() - started) * 1000)
        logger.info(
            "tool call",
            extra={
                "tool": call.name,
                "ok": "error" not in result and result.get("available") is not False,
                **({"reason": result["reason"]} if "reason" in result else {}),
            },
        )
        if provider is self._provider:
            await provider.send_tool_result(call, result)

    async def _send_transcript(self, role: str, text: str, *, final: bool) -> None:
        speaker = self._router.current_speaker if role == "user" else "NOVA"
        await self._send_json(
            {"type": "transcript", "role": role, "speaker": speaker, "text": text, "final": final}
        )

    async def _finalize_user(self) -> None:
        text, self._user_text = self._user_text.strip(), ""
        if not text:
            return
        if self._timer.started_at is not None and self._timer.user_final_at is None:
            self._timer.user_final_at = self._clock()
        await self._send_transcript("user", text, final=True)
        await self._store_turn("user", self._router.current_speaker, text, is_interrupted=False)

    async def _finalize_nova(self, *, is_interrupted: bool) -> None:
        text, self._nova_text = self._nova_text.strip(), ""
        self._cued_upto = 0
        asks = not is_interrupted and text.endswith("?") and not self._is_following_up
        self._open_question = self._open_question + 1 if asks else 0
        self._is_following_up = False
        if not text:
            return
        await self._send_transcript("nova", text, final=True)
        await self._store_turn("nova", None, text, is_interrupted=is_interrupted)

    async def _store_turn(
        self, role: str, speaker: str | None, text: str, *, is_interrupted: bool
    ) -> None:
        await asyncio.to_thread(
            self._store.add_turn,
            self.session_id,
            "user" if role == "user" else "nova",
            speaker,
            text,
            is_interrupted,
        )
        if self._summarizer is not None and not self._is_summarizing:
            self._spawn(self._summarize_if_needed(self._summarizer))

    async def _summarize_if_needed(self, summarizer: Summarizer) -> None:
        summary = await asyncio.to_thread(self._store.summary, self.session_id)
        covered = summary.covers_through_turn_id if summary is not None else 0
        pending = await asyncio.to_thread(self._store.turns_after, self.session_id, covered)
        if len(pending) <= SUMMARIZE_AFTER_TURNS:
            return
        self._is_summarizing = True
        try:
            older = pending[:-VERBATIM_TURNS]
            previous = f"Earlier summary: {summary.text}\n" if summary is not None else ""
            transcript = previous + "\n".join(_line(turn) for turn in older)
            text = await summarizer(transcript)
            await asyncio.to_thread(
                self._store.set_summary, self.session_id, Summary(text, older[-1].id)
            )
        finally:
            self._is_summarizing = False

    async def _report_metrics(self) -> None:
        timer, now = self._timer, self._clock()
        if timer.started_at is None:
            return
        metrics: dict[str, object] = {
            "type": "metrics",
            "asr_ms": timer.elapsed_ms(timer.user_final_at),
            "response_ms": timer.elapsed_ms(timer.first_event_at),
            "first_audio_ms": timer.elapsed_ms(timer.first_audio_at),
            "turn_ms": timer.elapsed_ms(now),
            "vision_ms": timer.vision_ms,
        }
        logger.info("turn complete", extra={"metrics": metrics, "mode": self.mode})
        await self._send_json(metrics)
        self._timer = _TurnTimer()

    # ----- client input ---------------------------------------------------------------------

    async def handle_audio(self, pcm: bytes) -> None:
        if self.state in _DROP_AUDIO_STATES or self._provider is None:
            return  # stale speech is worse than lost speech
        await self._provider.send_audio(pcm)

    async def handle_message(self, message: ClientMessage) -> None:
        match message:
            case StartMessage():
                await self._start()
            case StopMessage():
                await self._disconnect()
                await self._fire(Trigger.SESSION_STOPPED)
            case TextMessage(text=text):
                await self._submit_text(text)
            case VadMessage(speaking=speaking):
                await self._on_vad(speaking)
            case PlaybackDoneMessage(received_chunks=received):
                self._chunks_received = received
                if self._is_turn_done and received >= self._chunks_sent:
                    await self._fire(Trigger.PLAYBACK_FINISHED)
            case SetParticipantMessage(name=name):
                previous = self._router.current_speaker
                participant = await self._router.select_speaker(name)
                if participant.display_name is not None and participant.label != previous:
                    await self._cue(
                        f"{participant.display_name} has come to the microphone. Greet them "
                        "by name in one short sentence and invite their question."
                    )
            case ResetMessage():
                await self._reset()
            case FrameMessage(request_id=request_id, jpeg=jpeg):
                future = self._frame_requests.get(request_id)
                if future is not None and not future.done():
                    future.set_result(jpeg)
            case ModeMessage(mode=mode):
                await self._switch_mode(mode)
            case CameraMessage(enabled=enabled):
                self._is_camera_enabled = enabled
            case AvatarMessage(kind=kind):
                await self._switch_avatar(kind)

    async def _submit_text(self, text: str) -> None:
        if self._provider is None:
            await self._notice("error", "NOVA is not connected yet.")
            return
        self._open_question = 0
        self._is_tool_handoff = False
        self._timer = _TurnTimer(started_at=self._clock())
        await self._send_transcript("user", text, final=True)
        await self._store_turn("user", self._router.current_speaker, text, is_interrupted=False)
        await self._fire(Trigger.TEXT_SUBMITTED)
        await self._provider.send_text(text)
        self._spawn(self._processing_watchdog())

    async def _on_vad(self, is_speaking: bool) -> None:
        if self._provider is None:
            return
        if is_speaking:
            self._open_question = 0
            self._is_tool_handoff = False
            await self._provider.user_started_speaking()
            await self._fire(Trigger.USER_SPEECH_STARTED)
            return
        self._timer = _TurnTimer(started_at=self._clock())
        await self._provider.end_user_turn()
        await self._fire(Trigger.USER_SPEECH_ENDED)
        self._spawn(self._processing_watchdog())

    async def _follow_up(self, question: int) -> None:
        await asyncio.sleep(self._follow_up_seconds)
        if question != self._open_question or self.state is not ConversationState.LISTENING:
            return  # someone answered, NOVA asked something new, or NOVA is busy
        self._open_question = 0
        self._is_following_up = True
        await self._cue(
            "Nobody has answered your question yet. Give one short hint, or offer to answer "
            "it yourself, in one or two sentences."
        )

    async def _cue(self, instruction: str) -> None:
        """Prompt NOVA to act on its own; cues are not participant turns, so not stored."""
        if self._provider is None or self.state is not ConversationState.LISTENING:
            return  # never talk over anyone
        self._timer = _TurnTimer(started_at=self._clock())
        await self._fire(Trigger.TEXT_SUBMITTED)
        await self._provider.send_text(f"{STAGE_CUE_PREFIX} {instruction}")
        self._spawn(self._processing_watchdog())

    async def _processing_watchdog(self) -> None:
        """Leave PROCESSING if the provider never answers (e.g. the VAD fired on noise)."""
        started = self._clock()
        await asyncio.sleep(PROCESSING_TIMEOUT_SECONDS)
        if self.state is ConversationState.PROCESSING and self._last_event_at < started:
            await self._fire(Trigger.TURN_COMPLETE)

    async def _reset(self) -> None:
        old_session = self.session_id
        await self._disconnect()
        await asyncio.to_thread(self._store.delete_session, old_session)
        self.session_id = await asyncio.to_thread(self._store.create_session)
        self._router = self._new_router()
        self._resume_handle = None
        self._user_text = self._nova_text = ""
        self._timer = _TurnTimer()
        await self._send_participants()
        if self.state is ConversationState.IDLE:
            return
        try:
            await self._connect(self.mode, None)
        except ProviderConnectionError as error:
            await self._fire(Trigger.PROVIDER_FAILED)
            self._spawn(self._recover(is_recoverable=error.is_recoverable))
            return
        await self._fire(Trigger.PLAYBACK_FINISHED)  # any SPEAKING/INTERRUPTED → LISTENING
        await self._fire(Trigger.TURN_COMPLETE)  # PROCESSING → LISTENING
        await self._notice("info", "Conversation reset.")

    async def _switch_avatar(self, avatar: str) -> None:
        """Each avatar has its own voice, fixed per session: reconnect, resuming if we can."""
        if avatar == self._avatar:
            return
        self._avatar = avatar
        if self._provider is None:
            return  # the next connect uses the new voice
        handle = self._resume_handle
        await self._disconnect()
        try:
            await self._connect(self.mode, handle)
        except ProviderConnectionError as error:
            await self._fire(Trigger.PROVIDER_FAILED)
            self._spawn(self._recover(is_recoverable=error.is_recoverable))
            return
        await self._fire(Trigger.PLAYBACK_FINISHED)  # a cut-off reply leaves SPEAKING
        await self._fire(Trigger.TURN_COMPLETE)
        await self._provider_status("connected")

    async def _switch_mode(self, mode: str) -> None:
        if mode not in self._providers:
            await self._notice("warning", f"{mode} mode is not available on this machine.")
            return
        if mode == self.mode and self._provider is not None:
            return
        await self._disconnect()
        self.mode = mode
        if self.state is ConversationState.IDLE:
            return
        try:
            await self._connect(mode, None)
        except ProviderConnectionError as error:
            await self._fire(Trigger.PROVIDER_FAILED)
            self._spawn(self._recover(is_recoverable=error.is_recoverable))
            return
        await self._provider_status("connected")

    # ----- camera and participants ----------------------------------------------------------

    async def _request_frame(self) -> bytes | None:
        """None when the camera is off; empty bytes when it is on but the browser had no picture."""
        if not self._is_camera_enabled:
            return None
        request_id = uuid.uuid4().hex
        future: asyncio.Future[bytes | None] = asyncio.get_running_loop().create_future()
        self._frame_requests[request_id] = future
        try:
            await self._send_json({"type": "request_frame", "request_id": request_id})
            return (await future) or b""
        finally:
            self._frame_requests.pop(request_id, None)

    async def _send_expression(self, expression: Expression) -> None:
        await self._send_json(
            {"type": "expression", "emotion": expression.emotion, "gesture": expression.gesture}
        )

    async def _on_speaker_change(self, participant: Participant) -> None:
        await self._send_participants()

    async def _send_participants(self) -> None:
        participants = await asyncio.to_thread(self._store.participants, self.session_id)
        await self._send_json(
            {
                "type": "participants",
                "items": [p.label for p in participants],
                "current": self._router.current_speaker,
            }
        )


def _line(turn: Turn) -> str:
    who = "NOVA" if turn.role == "nova" else (turn.speaker or "Unknown speaker")
    return f"{who}: {turn.text}"
