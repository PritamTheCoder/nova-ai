"""Text language models for the offline pipeline.

Only the local Qwen is implemented. The plan's Gemini text fallback is dropped: no Gemini text
model id has been verified for the configured keys, and offline mode must not need a network.
"""

import asyncio
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final, Protocol

HAND_OVER_POLL_SECONDS: Final = 0.05  # how soon a held generation notices it was abandoned


class TextLlm(Protocol):
    async def prepare(self, system: str) -> None:
        """Load the model and get ``system`` ready, so the first reply starts fast."""
        ...

    def stream(self, system: str, messages: Sequence[tuple[str, str]]) -> AsyncIterator[str]:
        """Stream the reply to ``messages`` (role, text pairs; roles user and assistant)."""
        ...


class LocalTextModel(Protocol):
    def prepare(self, system: str) -> None: ...

    def stream(self, system: str, messages: Sequence[tuple[str, str]]) -> Iterator[str]: ...


def _default_loader(model_path: Path) -> LocalTextModel:
    from nova_avatar.providers.local_mlx import LocalQwenText  # heavy MLX import, only when used

    return LocalQwenText(model_path)


class LocalQwenLlm:
    """Qwen3.5 via mlx-vlm, text only, streamed token by token from a worker thread."""

    def __init__(
        self, model_path: Path, loader: Callable[[Path], LocalTextModel] | None = None
    ) -> None:
        self._model_path = model_path
        self._loader = loader if loader is not None else _default_loader
        self._model: LocalTextModel | None = None
        self._lock = asyncio.Lock()
        # MLX binds GPU streams to a thread: load and generate on the same single worker.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-llm")

    async def _ensure_loaded(self) -> LocalTextModel:
        async with self._lock:
            loaded = self._model
            if loaded is None:
                loop = asyncio.get_running_loop()
                loaded = await loop.run_in_executor(self._executor, self._loader, self._model_path)
                self._model = loaded
            return loaded

    async def prepare(self, system: str) -> None:
        model = await self._ensure_loaded()
        await asyncio.get_running_loop().run_in_executor(self._executor, model.prepare, system)

    async def stream(self, system: str, messages: Sequence[tuple[str, str]]) -> AsyncGenerator[str]:
        model = await self._ensure_loaded()
        loop = asyncio.get_running_loop()
        # One piece of slack: the model decodes only while the pipeline is ready for more, so it
        # is idle while Kokoro voices a sentence (decoding alongside makes the voice ~3x slower).
        pieces: asyncio.Queue[str | BaseException | None] = asyncio.Queue(maxsize=1)
        stop = threading.Event()

        def hand_over(item: str | BaseException | None) -> bool:
            """Block until the consumer takes ``item``; False once the reply is abandoned."""
            handed = asyncio.run_coroutine_threadsafe(pieces.put(item), loop)
            while not stop.is_set():
                try:
                    handed.result(timeout=HAND_OVER_POLL_SECONDS)
                    return True
                except TimeoutError:
                    continue
            handed.cancel()
            return False

        def produce() -> None:
            try:
                for piece in model.stream(system, messages):
                    if not hand_over(piece):
                        return
            except Exception as error:  # handed to the consumer, which re-raises it
                hand_over(error)
                return
            hand_over(None)

        worker = loop.run_in_executor(self._executor, produce)
        try:
            while (piece := await pieces.get()) is not None:
                if isinstance(piece, BaseException):
                    raise piece
                yield piece
        finally:
            stop.set()  # an abandoned reply stops generating at the next token
        await worker
