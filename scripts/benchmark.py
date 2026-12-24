"""Measure NOVA's components on this machine. Usage:

uv run python -m scripts.benchmark vision --runs 5
uv run python -m scripts.benchmark pipeline --runs 3
"""

import argparse
import asyncio
import resource
import statistics
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from nova_avatar.config import Settings, load_settings
from nova_avatar.conversation.context import MemorySnapshot, build_system_instruction
from nova_avatar.memory.knowledge import KnowledgeBase
from nova_avatar.providers.asr import SpeechToText, WhisperAsr
from nova_avatar.providers.base import (
    AudioOut,
    Expression,
    NovaTranscript,
    ProviderError,
    TurnComplete,
    UserTranscript,
    VisionProvider,
)
from nova_avatar.providers.groq import GroqAsr, GroqLlm, make_client
from nova_avatar.providers.llm import LocalQwenLlm, TextLlm
from nova_avatar.providers.pipeline import PipelineProvider
from nova_avatar.providers.tts import KokoroTts
from nova_avatar.providers.vision import GeminiVision, LocalQwenVision

FRAME_PATH = Path("tests/fixtures/frame.jpg")
VISION_QUESTION = "What shapes and colors do you see?"
EXPECTED_WORDS = ("red", "blue")


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))]


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # bytes on macOS


async def timed(action: Callable[[], Awaitable[str]]) -> tuple[float, str]:
    started = time.monotonic()
    result = await action()
    return (time.monotonic() - started) * 1000, result


async def bench_vision_provider(name: str, vision: VisionProvider, runs: int) -> None:
    jpeg = await asyncio.to_thread(FRAME_PATH.read_bytes)
    cold_ms, _ = await timed(lambda: vision.describe(jpeg, VISION_QUESTION))
    samples = [await timed(lambda: vision.describe(jpeg, VISION_QUESTION)) for _ in range(runs)]
    latencies = [ms for ms, _ in samples]
    correct = sum(all(word in text.casefold() for word in EXPECTED_WORDS) for _, text in samples)
    print(
        f"{name}: cold {cold_ms:.0f} ms (incl. load) | p50 {statistics.median(latencies):.0f} ms"
        f" | p90 {percentile(latencies, 0.9):.0f} ms | correct {correct}/{runs}"
        f" | peak RSS {peak_rss_mb():.0f} MB"
    )
    print(f"  sample answer: {samples[-1][1]!r}")


async def bench_vision(runs: int) -> None:
    settings = load_settings()
    if settings.local_vlm_path is not None:
        await bench_vision_provider(
            "local Qwen3.5", LocalQwenVision(settings.local_vlm_path.expanduser()), runs
        )
    key = next(iter(settings.gemini_api_keys()), None)
    if key is not None and settings.vision_model:
        vision = GeminiVision(key.get_secret_value(), settings.vision_model)
        await bench_vision_provider(f"gemini {settings.vision_model}", vision, runs)
    else:
        print("gemini vision: skipped (no GEMINI_API_KEY or NOVA_VISION_MODEL)")


PIPELINE_QUESTIONS = (
    "What is psychological ownership?",
    "Will AI replace software testers?",
    "Tell me something funny about working with AI.",
)


@dataclass
class TimedLlm:
    """Records when the first token of each reply arrives."""

    inner: TextLlm
    first_token_at: list[float] = field(default_factory=list[float])

    async def prepare(self, system: str) -> None:
        await self.inner.prepare(system)

    async def stream(self, system: str, messages: Sequence[tuple[str, str]]) -> AsyncIterator[str]:
        is_first = True
        async for piece in self.inner.stream(system, messages):
            if is_first:
                self.first_token_at.append(time.monotonic())
                is_first = False
            yield piece


def to_16k_pcm(pcm24k: bytes) -> bytes:
    samples = np.frombuffer(pcm24k, dtype=np.int16).astype(np.float32)
    positions = np.arange(0, samples.size, 1.5)  # 24 kHz → 16 kHz, linear interpolation
    return np.interp(positions, np.arange(samples.size), samples).astype(np.int16).tobytes()


async def bench_pipeline(runs: int, settings: Settings, backend: str = "local") -> None:
    """Time spoken turns through the local pipeline, or through Groq when ``backend`` is groq."""
    whisper, kokoro, voices, qwen = (
        settings.whisper_model_path,
        settings.kokoro_model_path,
        settings.kokoro_voices_path,
        settings.local_vlm_path,
    )
    if kokoro is None or voices is None:
        print(f"{backend}: skipped (kokoro paths not configured)")
        return
    tts = KokoroTts(kokoro.expanduser(), voices.expanduser())
    asr: SpeechToText
    if backend == "groq":
        if settings.groq_api_key is None:
            print("groq: skipped (GROQ_API_KEY not set)")
            return
        client = make_client(settings.groq_api_key.get_secret_value())
        asr = GroqAsr(settings.groq_asr_model, client)
        llm = TimedLlm(GroqLlm(settings.groq_llm_model, client))
    else:
        if whisper is None or qwen is None:
            print("pipeline: skipped (whisper or local LLM path not configured)")
            return
        asr = WhisperAsr(whisper.expanduser())
        llm = TimedLlm(LocalQwenLlm(qwen.expanduser()))
    knowledge = KnowledgeBase.load(settings.knowledge_dir)
    persona = settings.persona_path.read_text(encoding="utf-8")
    empty = MemorySnapshot((), None, (), None, ())
    instruction = build_system_instruction(persona, knowledge.digest(), empty, {"camera": False})
    voice = settings.kokoro_voices["human"]
    provider = PipelineProvider(asr, llm, tts, knowledge, voice=voice, backend=backend)
    started = time.monotonic()
    await provider.connect(instruction, (), None)
    print(f"{backend}: load + system prefill {(time.monotonic() - started) * 1000:.0f} ms")
    rows: list[tuple[float, float, float, float]] = []
    events = provider.events()
    for run in range(runs):
        question = PIPELINE_QUESTIONS[run % len(PIPELINE_QUESTIONS)]
        speech = to_16k_pcm(await tts.synthesize(question, voice))
        await provider.user_started_speaking()
        await provider.send_audio(speech)
        turn_start = time.monotonic()
        await provider.end_user_turn()
        heard, reply, asr_at, first_audio_at = "", "", turn_start, turn_start
        async for event in events:
            now = time.monotonic()
            if isinstance(event, UserTranscript):
                heard, asr_at = event.text, now
            elif isinstance(event, AudioOut) and first_audio_at == turn_start:
                first_audio_at = now
            elif isinstance(event, TurnComplete):
                break
            elif isinstance(event, ProviderError):
                print(f"  provider error: {event.message}")
            elif isinstance(event, NovaTranscript):
                reply += event.text
            elif isinstance(event, Expression):
                reply += f"<{event.emotion}/{event.gesture}> "
        total = time.monotonic()
        first_token = llm.first_token_at[-1] - asr_at
        row = (
            (asr_at - turn_start) * 1000,
            first_token * 1000,
            (first_audio_at - turn_start) * 1000,
            (total - turn_start) * 1000,
        )
        rows.append(row)
        print(
            f"run {run + 1}: asr {row[0]:.0f} ms | llm first token {row[1]:.0f} ms (after asr)"
            f" | first audio {row[2]:.0f} ms | total {row[3]:.0f} ms"
        )
        print(f"  heard: {heard!r}\n  reply: {reply.strip()!r}")
    medians = [statistics.median(column) for column in zip(*rows, strict=True)]
    print(
        f"median: asr {medians[0]:.0f} ms | llm first token {medians[1]:.0f} ms"
        f" | first audio {medians[2]:.0f} ms | total {medians[3]:.0f} ms"
        f" | peak RSS {peak_rss_mb():.0f} MB"
    )
    await provider.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=("vision", "pipeline", "groq"))
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--env-file", type=Path, default=None, help="defaults to ./.env")
    arguments = parser.parse_args()
    if arguments.component == "vision":
        asyncio.run(bench_vision(arguments.runs))
    else:
        settings = (
            Settings(_env_file=arguments.env_file)  # pyright: ignore[reportCallIssue]
            if arguments.env_file is not None
            else load_settings()
        )
        backend = "groq" if arguments.component == "groq" else "local"
        asyncio.run(bench_pipeline(arguments.runs, settings, backend))


if __name__ == "__main__":
    main()
