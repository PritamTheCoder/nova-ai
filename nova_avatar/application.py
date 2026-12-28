"""FastAPI application: wires settings, memory, knowledge and providers to the transport."""

import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Final

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from nova_avatar.config import Capabilities, Settings, detect_capabilities
from nova_avatar.conversation.orchestrator import Orchestrator, SendAudio, SendJson
from nova_avatar.memory.knowledge import KnowledgeBase
from nova_avatar.memory.session_store import SessionStore
from nova_avatar.providers.base import ConversationProvider, ProviderConnectionError, VisionProvider
from nova_avatar.providers.keys import KeyRing
from nova_avatar.providers.realtime import GeminiLiveProvider
from nova_avatar.providers.vision import (
    WARM_UP_IMAGE,
    FallbackVision,
    GeminiVision,
    LocalQwenVision,
)
from nova_avatar.transport.websocket import create_router

if TYPE_CHECKING:
    from nova_avatar.providers.tts import TextToSpeech  # needs the `voice` or `local` extra

logger = logging.getLogger(__name__)
# Installed: the wheel carries the frontend inside the package. From the repository: ./frontend.
_PACKAGED_FRONTEND: Final = Path(__file__).resolve().parent / "frontend"
FRONTEND_DIR: Final = (
    _PACKAGED_FRONTEND
    if _PACKAGED_FRONTEND.is_dir()
    else Path(__file__).resolve().parents[1] / "frontend"
)
_STANDARD_LOG_FIELDS: Final = frozenset(
    logging.LogRecord("", 0, "", 0, "", None, None).__dict__.keys() | {"message", "asctime"}
)

type ProviderFactories = Mapping[str, Callable[[str], ConversationProvider]]  # by avatar


class JsonFormatter(logging.Formatter):
    """One JSON object per log line, including any ``extra=`` fields."""

    def format(self, record: logging.LogRecord) -> str:
        extras = {
            key: value for key, value in record.__dict__.items() if key not in _STANDARD_LOG_FIELDS
        }
        entry: dict[str, object] = {
            "time": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            **extras,
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO)


def build_provider_factories(
    settings: Settings, capabilities: Capabilities, knowledge: KnowledgeBase
) -> ProviderFactories:
    factories: dict[str, Callable[[str], ConversationProvider]] = {}
    keys = settings.gemini_api_keys()
    if capabilities.has_gemini and keys:
        ring = KeyRing(tuple(key.get_secret_value() for key in keys))

        def make_realtime(avatar: str) -> ConversationProvider:
            lease = ring.next()  # a new key for every session, so accounts share the load
            if lease is None:
                # Unrecoverable, so the orchestrator moves on to Groq, then local, at once.
                raise ProviderConnectionError(
                    "Every Gemini key is out of quota", is_recoverable=False
                )
            slot = lease.slot
            logger.info("gemini key selected", extra={"slot": lease.slot, "keys": len(ring)})
            return GeminiLiveProvider(
                lease.key,
                settings.live_model,
                settings.live_voices.get(avatar),
                has_alternate_keys=len(ring) > 1,
                api_version=settings.live_api_version,
                on_quota=lambda: ring.mark_out_of_quota(slot),
            )

        factories["realtime"] = make_realtime
    tts = build_voice(settings, capabilities)  # one voice, shared by both backups
    pipeline = build_pipeline_factory(settings, capabilities, knowledge, tts)
    if pipeline is not None:
        factories["pipeline"] = pipeline
    groq = build_groq_factory(settings, capabilities, knowledge, tts)
    if groq is not None:
        factories["groq"] = groq
    return factories


def build_voice(settings: Settings, capabilities: Capabilities) -> "TextToSpeech | None":
    """Kokoro speaks English; Piper speaks Nepali sentences when its voices are on disk."""
    kokoro, voices = settings.kokoro_model_path, settings.kokoro_voices_path
    if not capabilities.has_kokoro or kokoro is None or voices is None:
        return None
    from nova_avatar.providers.piper import BilingualTts, PiperTts, PiperVoice
    from nova_avatar.providers.tts import KokoroTts  # needs the `voice` or `local` extra

    english = KokoroTts(kokoro.expanduser(), voices.expanduser())
    # Keyed by each avatar's English voice, which is what the pipeline asks to speak with.
    nepali = {
        _voice_for(settings, avatar): PiperVoice.parse(spec)
        for avatar, spec in settings.nepali_voices.items()
    }
    present = {voice: piper for voice, piper in nepali.items() if piper.exists()}
    if not present:
        logger.info("no Nepali voice on disk: Kokoro reads every sentence (run `make models`)")
        return english
    return BilingualTts(english, PiperTts(present))


def _voice_for(settings: Settings, avatar: str) -> str:
    return settings.kokoro_voices.get(avatar, settings.kokoro_voices.get("human", "af_heart"))


def build_groq_factory(
    settings: Settings,
    capabilities: Capabilities,
    knowledge: KnowledgeBase,
    tts: "TextToSpeech | None",
) -> Callable[[str], ConversationProvider] | None:
    """Backup when Gemini is out of quota: Groq hears and writes, the local voice speaks."""
    key = settings.groq_api_key
    if not capabilities.has_groq or key is None or tts is None:
        return None
    from nova_avatar.providers.groq import GroqAsr, GroqLlm, make_client
    from nova_avatar.providers.pipeline import PipelineProvider

    client = make_client(key.get_secret_value())
    asr = GroqAsr(settings.groq_asr_model, client, settings.speech_language)
    llm = GroqLlm(settings.groq_llm_model, client)
    return lambda avatar: PipelineProvider(
        asr, llm, tts, knowledge, voice=_voice_for(settings, avatar), backend="groq"
    )


def build_pipeline_factory(
    settings: Settings,
    capabilities: Capabilities,
    knowledge: KnowledgeBase,
    tts: "TextToSpeech | None",
) -> Callable[[str], ConversationProvider] | None:
    """Offline mode, when whisper, Kokoro and the local LLM are all on disk."""
    whisper, kokoro, voices, qwen = (
        settings.whisper_model_path,
        settings.kokoro_model_path,
        settings.kokoro_voices_path,
        settings.local_vlm_path,
    )
    if not (capabilities.has_whisper and capabilities.has_kokoro and capabilities.has_local_llm):
        return None
    if whisper is None or kokoro is None or voices is None or qwen is None or tts is None:
        return None
    # Imported here: these need the `local` extra, which only machines with the models have.
    from nova_avatar.providers.asr import WhisperAsr
    from nova_avatar.providers.llm import LocalQwenLlm
    from nova_avatar.providers.pipeline import PipelineProvider

    # Loaded once per server and shared by every session's provider.
    # shortcut: the LLM holds its own copy of the Qwen weights next to local vision's (~3 GB
    # more); share one loaded model if memory gets tight.
    asr = WhisperAsr(whisper.expanduser(), settings.speech_language)
    llm = LocalQwenLlm(qwen.expanduser())
    return lambda avatar: PipelineProvider(
        asr, llm, tts, knowledge, voice=_voice_for(settings, avatar)
    )


def build_vision_chain(
    settings: Settings, capabilities: Capabilities
) -> tuple[VisionProvider, ...]:
    """Every vision provider this machine has, the chosen one first: local, Gemini, Groq."""
    if settings.vision_provider == "off":
        return ()
    key = next(iter(settings.gemini_api_keys()), None)
    local_path, groq_key = settings.local_vlm_path, settings.groq_api_key
    local: tuple[VisionProvider, ...] = (
        (LocalQwenVision(local_path.expanduser()),)
        if capabilities.has_local_llm and local_path is not None
        else ()
    )
    gemini: tuple[VisionProvider, ...] = (
        (GeminiVision(key.get_secret_value(), settings.vision_model),)
        if key is not None and settings.vision_model
        else ()
    )
    groq: tuple[VisionProvider, ...] = ()
    if capabilities.has_groq and groq_key is not None:
        from nova_avatar.providers.groq import GroqVision, make_client

        client = make_client(groq_key.get_secret_value())
        groq = (GroqVision(settings.groq_vision_model, client),)
    first, second = (gemini, local) if settings.vision_provider == "gemini" else (local, gemini)
    return (*first, *second, *groq)


def build_vision(chain: tuple[VisionProvider, ...]) -> VisionProvider | None:
    match chain:
        case ():
            return None
        case (only,):
            return only
        case _:
            return FallbackVision(chain)


async def _warm_up(vision: LocalQwenVision) -> None:
    started = time.monotonic()
    try:
        jpeg = await asyncio.to_thread(WARM_UP_IMAGE.read_bytes)
        description = await vision.warm_up(jpeg)
    except Exception:  # a background task: log it here or nobody sees it before the demo
        logger.exception("local vision warm-up failed")
        return
    elapsed_ms = round((time.monotonic() - started) * 1000)
    if not description.strip():
        logger.error("local vision loaded but described nothing", extra={"load_ms": elapsed_ms})
        return
    logger.info("local vision ready", extra={"load_ms": elapsed_ms})


def create_app(settings: Settings, provider_overrides: ProviderFactories | None = None) -> FastAPI:
    capabilities = detect_capabilities(settings)
    store = SessionStore(settings.database_path)
    knowledge = KnowledgeBase.load(settings.knowledge_dir)
    persona = settings.persona_path.read_text(encoding="utf-8")
    providers = (
        provider_overrides
        if provider_overrides is not None
        else build_provider_factories(settings, capabilities, knowledge)
    )
    vision_chain = build_vision_chain(settings, capabilities)
    vision = build_vision(vision_chain)
    local_vision = next((v for v in vision_chain if isinstance(v, LocalQwenVision)), None)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        warm_up = asyncio.create_task(_warm_up(local_vision)) if local_vision is not None else None
        yield
        if warm_up is not None:
            warm_up.cancel()
        store.close()

    def make_orchestrator(send_json: SendJson, send_audio: SendAudio) -> Orchestrator:
        return Orchestrator(
            providers=providers,
            store=store,
            knowledge=knowledge,
            persona=persona,
            vision=vision,
            send_json=send_json,
            send_audio=send_audio,
            default_mode=settings.default_mode,
            local_vision=local_vision,
        )

    app = FastAPI(title="NOVA", lifespan=lifespan)

    @app.get("/api/health")
    def health() -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
        return {
            "capabilities": {
                "realtime": "realtime" in providers,
                "pipeline": "pipeline" in providers,
                "groq": "groq" in providers,
                "vision": vision is not None,
                "gemini_key": capabilities.has_gemini,
                "local_llm": capabilities.has_local_llm,
                "kokoro": capabilities.has_kokoro,
                "whisper": capabilities.has_whisper,
            },
            "default_mode": settings.default_mode,
            "knowledge_concepts": len(knowledge.concepts),
            "knowledge_passages": len(knowledge.passages),  # from the user's own documents
        }

    app.include_router(create_router(make_orchestrator, settings.socket_hosts()))
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    return app
