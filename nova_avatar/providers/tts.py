"""Speech synthesis for the offline pipeline: Kokoro ONNX, on this machine."""

import asyncio
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final, Protocol, cast

import numpy as np
import numpy.typing as npt

OUTPUT_SAMPLE_RATE: Final = 24_000  # what the browser player expects
NORMAL_SPEED: Final = 1.0
# The fp16 Kokoro model overflows to NaN on rare inputs ("...working with AI."), which its
# silence trim turns into empty audio; a slightly different speed avoids it (measured).
RETRY_SPEED: Final = 1.02

# Kokoro's English phonemes for words it reads wrongly, and what to say instead.
# Kokoro phonemizes "Namaste" by English rules as "NAM-ast"; it is "nuh-MUS-tay".
PRONUNCIATION_FIXES: Final = (("nˈæmæst", "nəmˈʌstˌeɪ"),)

logger = logging.getLogger(__name__)

type Samples = npt.NDArray[np.float32]
type Synthesize = Callable[[str, float, str], tuple[Samples, int]]  # text, speed, voice


class TextToSpeech(Protocol):
    async def warm_up(self) -> None: ...

    async def synthesize(self, text: str, voice: str) -> bytes:
        """PCM16 mono at 24 kHz."""
        ...


def float_to_pcm16(samples: npt.NDArray[np.float32]) -> bytes:
    return (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


class KokoroTts:
    def __init__(
        self,
        model_path: Path,
        voices_path: Path,
        loader: Callable[[Path, Path], Synthesize] | None = None,
    ) -> None:
        self._paths = (model_path, voices_path)
        self._loader = loader if loader is not None else _default_loader
        self._synthesize: Synthesize | None = None
        self._lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kokoro")

    async def _ensure_loaded(self) -> Synthesize:
        async with self._lock:
            loaded = self._synthesize
            if loaded is None:
                loop = asyncio.get_running_loop()
                loaded = await loop.run_in_executor(self._executor, self._loader, *self._paths)
                self._synthesize = loaded
            return loaded

    async def warm_up(self) -> None:
        await self._ensure_loaded()

    async def synthesize(self, text: str, voice: str) -> bytes:
        synthesize = await self._ensure_loaded()
        loop = asyncio.get_running_loop()
        for speed in (NORMAL_SPEED, RETRY_SPEED):
            samples, sample_rate = await loop.run_in_executor(
                self._executor, synthesize, text, speed, voice
            )
            if sample_rate != OUTPUT_SAMPLE_RATE:
                raise RuntimeError(f"Kokoro returned {sample_rate} Hz, not {OUTPUT_SAMPLE_RATE}")
            if samples.size and np.isfinite(samples).all():
                return float_to_pcm16(samples)
        logger.warning("kokoro produced no usable audio", extra={"chars": len(text)})
        return b""


def fix_pronunciations(phonemes: str) -> str:
    """Replace the phonemes of words Kokoro reads wrongly (see PRONUNCIATION_FIXES)."""
    for wrong, right in PRONUNCIATION_FIXES:
        phonemes = phonemes.replace(wrong, right)
    return phonemes


def _default_loader(model_path: Path, voices_path: Path) -> Synthesize:
    from kokoro_onnx import Kokoro  # onnxruntime import, only when used

    kokoro = Kokoro(str(model_path), str(voices_path))
    # kokoro-onnx leaves phonemize's text parameter untyped; it takes and returns str.
    phonemize = cast(
        Callable[[str, str], str],
        kokoro.tokenizer.phonemize,  # pyright: ignore[reportUnknownMemberType]
    )

    def synthesize(text: str, speed: float, voice: str) -> tuple[Samples, int]:
        phonemes = phonemize(text, "en-us")
        if (fixed := fix_pronunciations(phonemes)) != phonemes:
            # Only sentences with a fixed word take the phoneme route; the rest are unchanged.
            return kokoro.create(fixed, voice=voice, speed=speed, lang="en-us", is_phonemes=True)
        return kokoro.create(text, voice=voice, speed=speed, lang="en-us")

    return synthesize
