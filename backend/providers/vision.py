"""On-demand vision: one still frame plus a question → one short description."""

import asyncio
import logging
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final

from google import genai
from google.genai import types

from backend.providers.base import VisionProvider

logger = logging.getLogger(__name__)

VISION_INSTRUCTION: Final = (
    "You are looking at one still frame from a classroom webcam, shared with consent. "
    "Describe only objects, gestures, text and the scene. Do not identify people or guess who "
    "anyone is, and do not judge age, ethnicity, personality or emotion. Answer the question "
    "in at most two short sentences."
)
MAX_ANSWER_TOKENS: Final = 80
GEMINI_TIMEOUT_SECONDS: Final = 6.0

type DescribeFrame = Callable[[bytes, str], str]


WARM_UP_IMAGE: Final = Path(__file__).parent.parent / "assets" / "warm-up.jpg"
WARM_UP_QUESTION: Final = "What colours do you see?"


def build_vision_prompt(question: str) -> str:
    return f"{VISION_INSTRUCTION}\nQuestion: {question}"


def _default_loader(model_path: Path) -> DescribeFrame:
    from backend.providers.local_mlx import load_local_qwen  # heavy MLX import, only when used

    return load_local_qwen(model_path, build_vision_prompt)


class LocalQwenVision:
    name = "local"

    def __init__(
        self, model_path: Path, loader: Callable[[Path], DescribeFrame] | None = None
    ) -> None:
        self._model_path = model_path
        self._loader = loader if loader is not None else _default_loader
        self._describe: DescribeFrame | None = None
        self._lock = asyncio.Lock()
        # MLX binds GPU streams to a thread: load and generate on the same single worker.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-vision")

    async def _ensure_loaded(self) -> DescribeFrame:
        describe = self._describe
        if describe is None:
            loop = asyncio.get_running_loop()
            describe = await loop.run_in_executor(self._executor, self._loader, self._model_path)
            self._describe = describe
        return describe

    async def warm_up(self, jpeg: bytes) -> str:
        """Load the model and describe ``jpeg`` once, so the first look on stage is warm."""
        return await self.describe(jpeg, WARM_UP_QUESTION)

    async def describe(self, jpeg: bytes, question: str) -> str:
        async with self._lock:
            describe = await self._ensure_loaded()
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(self._executor, describe, jpeg, question)


class GeminiVision:
    name = "gemini"

    def __init__(self, api_key: str, model: str) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model

    async def describe(self, jpeg: bytes, question: str) -> str:
        response = await asyncio.wait_for(
            self._client.aio.models.generate_content(
                model=self._model,
                contents=[
                    types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"),
                    build_vision_prompt(question),
                ],
                config=types.GenerateContentConfig(max_output_tokens=MAX_ANSWER_TOKENS),
            ),
            GEMINI_TIMEOUT_SECONDS,
        )
        return (response.text or "").strip()


class FallbackVision:
    """Ask each vision provider in turn until one answers (e.g. local Qwen, Gemini, Groq)."""

    def __init__(self, providers: Sequence[VisionProvider]) -> None:
        if not providers:
            raise ValueError("FallbackVision needs at least one provider")
        self._providers = tuple(providers)
        self.name = "+".join(provider.name for provider in self._providers)

    async def describe(self, jpeg: bytes, question: str) -> str:
        *earlier, last = self._providers
        for provider in earlier:
            try:
                description = await provider.describe(jpeg, question)
            except Exception:  # any model failure: log it and let the next provider look
                logger.exception(
                    "vision provider failed; trying the next", extra={"provider": provider.name}
                )
                continue
            if description.strip():
                return description
            logger.warning(
                "vision provider saw nothing; trying the next", extra={"provider": provider.name}
            )
        return await last.describe(jpeg, question)
