"""Nepali speech: Piper voices (VITS, ONNX) on this machine, and routing by script.

Piper's ne_NP voices were rated 3.50 MOS by native listeners in NepTTS-Bench (2026), level with
the best cloud voices and above Gemini's. They read espeak-ng phonemes, which Kokoro already
ships (kokoro-onnx brings onnxruntime, phonemizer and espeak-ng), so nothing new is installed.
"""

import asyncio
import json
import logging
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np

from nova_avatar.providers.tts import OUTPUT_SAMPLE_RATE, Samples, TextToSpeech, float_to_pcm16

DEVANAGARI: Final = re.compile(r"[\u0900-\u097F]")
# espeak-ng does not end a sentence at the danda, so sentences would run into each other.
_DANDA: Final = re.compile(r"[।॥]")
# espeak-ng reads ASCII digits in English even in Nepali ("10" -> "ten"; espeak-ng #2438), but
# Devanagari digits in Nepali. It also reads a grouped number ("1,000") digit by digit and drops a
# decimal point.
_ASCII_DIGITS: Final = str.maketrans("0123456789", "०१२३४५६७८९")
_GROUPING: Final = re.compile(r"(?<=\d),(?=\d)")  # 1,000 and the lakh style 1,00,000
_DECIMAL_POINT: Final = re.compile(r"(?<=\d)\.(?=\d)")
# phonemizer warns about every English word in a Nepali sentence ("NOVA", "AI"): expected here.
_QUIET_PHONEMIZER: Final = logging.getLogger("nova_avatar.providers.piper.phonemizer")
_QUIET_PHONEMIZER.setLevel(logging.ERROR)

type Speak = Callable[[str], tuple[Samples, int]]  # text -> samples and their sample rate


@dataclass(frozen=True, slots=True)
class PiperVoice:
    model_path: Path
    speaker: int | None = None  # for voices with several speakers

    @classmethod
    def parse(cls, spec: str) -> "PiperVoice":
        """``"path/voice.onnx"`` or ``"path/voice.onnx#3"`` (speaker 3)."""
        path, _, speaker = spec.partition("#")
        return cls(Path(path).expanduser(), int(speaker) if speaker else None)

    @property
    def config_path(self) -> Path:
        return self.model_path.with_name(self.model_path.name + ".json")

    def exists(self) -> bool:
        return self.model_path.exists() and self.config_path.exists()


def is_nepali(text: str) -> bool:
    return DEVANAGARI.search(text) is not None


def nepali_numbers(text: str) -> str:
    """Write numbers so espeak-ng reads them in Nepali: "1,000.5" -> "१००० दशमलव ५"."""
    text = _DECIMAL_POINT.sub(" दशमलव ", _GROUPING.sub("", text))
    return text.translate(_ASCII_DIGITS)


def phoneme_ids(
    phonemes: str, id_map: Mapping[str, Sequence[int]], clusters: frozenset[tuple[str, str]]
) -> list[int]:
    """Piper's encoding: BOS, then every phoneme followed by padding, then EOS."""
    letters = list(unicodedata.normalize("NFD", phonemes))
    merged: list[str] = []
    index = 0
    while index < len(letters):
        pair = tuple(letters[index : index + 2])
        if len(pair) == 2 and pair in clusters:  # diphthongs have ids of their own
            merged.append("".join(pair))
            index += 2
        else:
            merged.append(letters[index])
            index += 1
    ids = [*id_map["^"], *id_map["_"]]
    for phoneme in merged:
        if phoneme in id_map:  # Piper also skips what its voice never learned
            ids.extend((*id_map[phoneme], *id_map["_"]))
    ids.extend(id_map["$"])
    return ids


def resample(samples: Samples, rate: int, target: int) -> Samples:
    """Linear resampling; Piper's 22.05 kHz goes up to the player's 24 kHz, so nothing aliases."""
    if rate == target or samples.size == 0:
        return samples
    positions = np.arange(round(samples.size * target / rate)) * (rate / target)
    return np.interp(positions, np.arange(samples.size), samples).astype(np.float32)


def _default_loader(voice: PiperVoice) -> Speak:
    # Imported here: native libraries, loaded only when a Nepali voice is used. None of them
    # ship type hints, so they are typed Any at this boundary.
    import espeakng_loader  # pyright: ignore[reportMissingTypeStubs]
    import onnxruntime  # pyright: ignore[reportMissingTypeStubs]
    from phonemizer.backend import EspeakBackend  # pyright: ignore[reportMissingTypeStubs]
    from phonemizer.backend.espeak.wrapper import (  # pyright: ignore[reportMissingTypeStubs]
        EspeakWrapper,
    )

    config = cast(dict[str, Any], json.loads(voice.config_path.read_text(encoding="utf-8")))
    id_map = cast(dict[str, list[int]], config["phoneme_id_map"])
    clusters = frozenset(
        cast(tuple[str, str], tuple(pair)) for pair in config.get("vowel_clusters", ())
    )
    inference = cast(dict[str, float], config["inference"])
    scales = np.array(
        [inference["noise_scale"], inference["length_scale"], inference["noise_w"]],
        dtype=np.float32,
    )
    sample_rate = int(config["audio"]["sample_rate"])

    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    backend = EspeakBackend(
        str(config["espeak"]["voice"]),
        preserve_punctuation=True,
        with_stress=True,
        language_switch="remove-flags",  # English words inside Nepali keep English sounds
        logger=_QUIET_PHONEMIZER,
    )
    session = cast(Any, onnxruntime.InferenceSession(str(voice.model_path)))
    takes_speaker = any(model_input.name == "sid" for model_input in session.get_inputs())

    def speak(text: str) -> tuple[Samples, int]:
        phonemized = backend.phonemize([_DANDA.sub(".", nepali_numbers(text))], strip=True)
        ids = phoneme_ids(phonemized[0], id_map, clusters)
        inputs: dict[str, object] = {
            "input": np.array([ids], dtype=np.int64),
            "input_lengths": np.array([len(ids)], dtype=np.int64),
            "scales": scales,
        }
        if takes_speaker:
            inputs["sid"] = np.array([voice.speaker or 0], dtype=np.int64)
        outputs = cast(list[Any], session.run(None, inputs))
        return np.asarray(outputs[0], dtype=np.float32).reshape(-1), sample_rate

    return speak


class PiperTts:
    """Nepali voices, keyed by the English voice they stand in for; loaded on first use."""

    def __init__(
        self,
        voices: Mapping[str, PiperVoice],
        loader: Callable[[PiperVoice], Speak] | None = None,
    ) -> None:
        if not voices:
            raise ValueError("PiperTts needs at least one voice")
        self._voices = dict(voices)
        self._loader = loader if loader is not None else _default_loader
        self._loaded: dict[PiperVoice, Speak] = {}
        self._lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="piper")

    async def _speaker(self, voice: str) -> Speak:
        chosen = self._voices.get(voice) or next(iter(self._voices.values()))
        async with self._lock:
            speak = self._loaded.get(chosen)
            if speak is None:
                loop = asyncio.get_running_loop()
                speak = await loop.run_in_executor(self._executor, self._loader, chosen)
                self._loaded[chosen] = speak
            return speak

    async def warm_up(self) -> None:
        for voice in self._voices:
            await self._speaker(voice)

    async def synthesize(self, text: str, voice: str) -> bytes:
        speak = await self._speaker(voice)
        loop = asyncio.get_running_loop()
        samples, rate = await loop.run_in_executor(self._executor, speak, text)
        samples = resample(samples, rate, OUTPUT_SAMPLE_RATE)
        if not samples.size or not np.isfinite(samples).all():
            return b""
        return float_to_pcm16(samples)


class BilingualTts:
    """Speaks Devanagari sentences with the Nepali voice and everything else in English."""

    def __init__(self, english: TextToSpeech, nepali: TextToSpeech) -> None:
        self._english = english
        self._nepali = nepali

    async def warm_up(self) -> None:
        await asyncio.gather(self._english.warm_up(), self._nepali.warm_up())

    async def synthesize(self, text: str, voice: str) -> bytes:
        speaker = self._nepali if is_nepali(text) else self._english
        return await speaker.synthesize(text, voice)
