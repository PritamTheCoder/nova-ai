"""Speech recognition for the offline pipeline: whisper.cpp, on this machine."""

import asyncio
import math
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt

SAMPLE_RATE: Final = 16_000
MIN_SPEECH_SECONDS: Final = 0.3  # shorter bursts are clicks, not words
WHISPER_MIN_SECONDS: Final = 1.0  # whisper.cpp skips shorter input
# whisper.cpp encodes 50 frames per second into a 1500-frame (30 s) window.
FULL_AUDIO_CONTEXT: Final = 1500
AUDIO_FRAMES_PER_SECOND: Final = 50
AUDIO_CONTEXT_STEP: Final = 256
# whisper marks non-speech as "[BLANK_AUDIO]", "(music)" and similar.
_NON_SPEECH: Final = re.compile(r"\[[^\]]*\]|\([^)]*\)")

type Audio = npt.NDArray[np.float32]
type Transcribe = Callable[[Audio], str]


class SpeechToText(Protocol):
    async def warm_up(self) -> None: ...

    async def transcribe(self, pcm16k: bytes) -> str: ...


def pcm16_to_float(pcm16k: bytes) -> Audio:
    samples = np.frombuffer(pcm16k, dtype=np.int16).astype(np.float32) / 32768.0
    missing = round(WHISPER_MIN_SECONDS * SAMPLE_RATE) - samples.size
    return np.pad(samples, (0, missing)) if missing > 0 else samples


def audio_context(sample_count: int) -> int:
    """Encoder frames for a clip: twice its length, in steps of 256; 0 means the full window.

    A short context makes a 2 s question ~6x faster to transcribe. Too tight a context garbles
    the text (measured: 166 frames for a 2 s clip), hence the 2x headroom.
    """
    frames = sample_count / SAMPLE_RATE * AUDIO_FRAMES_PER_SECOND * 2
    context = math.ceil(frames / AUDIO_CONTEXT_STEP) * AUDIO_CONTEXT_STEP
    return 0 if context >= FULL_AUDIO_CONTEXT else context


def clean_transcript(text: str) -> str:
    return " ".join(_NON_SPEECH.sub(" ", text).split())


def _default_loader(model_path: Path, language: str) -> Transcribe:
    from pywhispercpp.model import Model  # native library, only when used

    model = Model(
        str(model_path),
        redirect_whispercpp_logs_to=None,
        language=language,
        no_context=True,
        print_progress=False,
        print_realtime=False,
    )

    def transcribe(audio: Audio) -> str:
        segments = model.transcribe(  # pyright: ignore[reportUnknownMemberType]
            audio, audio_ctx=audio_context(audio.size)
        )
        return " ".join(segment.text for segment in segments)

    return transcribe


class WhisperAsr:
    def __init__(
        self,
        model_path: Path,
        language: str = "en",
        loader: Callable[[Path, str], Transcribe] | None = None,
    ) -> None:
        self._model_path = model_path
        self._language = language
        self._loader = loader if loader is not None else _default_loader
        self._transcribe: Transcribe | None = None
        self._lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper")

    async def _ensure_loaded(self) -> Transcribe:
        async with self._lock:
            loaded = self._transcribe
            if loaded is None:
                loop = asyncio.get_running_loop()
                loaded = await loop.run_in_executor(
                    self._executor, self._loader, self._model_path, self._language
                )
                self._transcribe = loaded
            return loaded

    async def warm_up(self) -> None:
        await self._ensure_loaded()

    async def transcribe(self, pcm16k: bytes) -> str:
        if len(pcm16k) < MIN_SPEECH_SECONDS * SAMPLE_RATE * 2:
            return ""
        transcribe = await self._ensure_loaded()
        loop = asyncio.get_running_loop()
        text = await loop.run_in_executor(self._executor, transcribe, pcm16_to_float(pcm16k))
        return clean_transcript(text)
