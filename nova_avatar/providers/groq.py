"""Groq cloud speech recognition and text model, for when Gemini Live is out of quota.

Paired with local Kokoro in the pipeline provider: Groq hears and writes, this computer speaks.
Model ids verified against Groq's /models list for the configured key on 2026-12-21.
"""

import base64
import io
import json
import wave
from collections.abc import AsyncGenerator, Mapping, Sequence
from typing import Final

import httpx

from nova_avatar.providers.vision import MAX_ANSWER_TOKENS, build_vision_prompt

GROQ_BASE_URL: Final = "https://api.groq.com/openai/v1"
# A transcription or a first token arrives in under a second; anything slower is a failure.
CONNECT_TIMEOUT_SECONDS: Final = 5.0
READ_TIMEOUT_SECONDS: Final = 15.0
INPUT_SAMPLE_RATE: Final = 16_000
MAX_REPLY_TOKENS: Final = 300
EMPTY_REPLY_ATTEMPTS: Final = 2
REPLY_TEMPERATURE: Final = 0.7


class GroqError(RuntimeError):
    """A failed Groq call; the pipeline reports RuntimeErrors as recoverable turn errors."""


def make_client(api_key: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=GROQ_BASE_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=httpx.Timeout(READ_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS),
    )


def _wav(pcm16k: bytes) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(INPUT_SAMPLE_RATE)
        wav.writeframes(pcm16k)
    return buffer.getvalue()


def _failure(action: str, error: httpx.HTTPError) -> GroqError:
    if isinstance(error, httpx.HTTPStatusError):
        return GroqError(f"Groq {action} failed: HTTP {error.response.status_code}")
    return GroqError(f"Groq {action} failed: {type(error).__name__}")


class GroqAsr:
    def __init__(self, model: str, client: httpx.AsyncClient, language: str = "en") -> None:
        self._model = model
        self._client = client
        self._language = language

    async def warm_up(self) -> None:
        """Nothing to load; the first request opens the connection."""

    async def transcribe(self, pcm16k: bytes) -> str:
        if not pcm16k:
            return ""
        try:
            response = await self._client.post(
                "/audio/transcriptions",
                files={"file": ("speech.wav", _wav(pcm16k), "audio/wav")},
                data={"model": self._model, "language": self._language, "response_format": "json"},
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise _failure("transcription", error) from error
        return str(response.json().get("text", "")).strip()


def _delta_text(chunk: object) -> str | None:
    """The text in one streamed chat-completion chunk, if it carries any."""
    match chunk:
        case {"choices": [{"delta": {"content": str(content)}}]} if content:
            return content
        case _:
            return None


class GroqLlm:
    def __init__(self, model: str, client: httpx.AsyncClient) -> None:
        self._model = model
        self._client = client

    async def prepare(self, system: str) -> None:
        """Nothing to prefill: the cloud model reads the prompt on every request."""

    async def stream(self, system: str, messages: Sequence[tuple[str, str]]) -> AsyncGenerator[str]:
        body: dict[str, object] = {
            "model": self._model,
            "stream": True,
            "max_tokens": MAX_REPLY_TOKENS,
            "temperature": REPLY_TEMPERATURE,
            "messages": [
                {"role": "system", "content": system},
                *({"role": role, "content": text} for role, text in messages),
            ],
        }
        if self._model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"  # it reasons before answering; keep that short
        # Measured: gpt-oss now and then streams no answer at all; nothing was said yet, so ask
        # once more rather than leave NOVA silent.
        for _ in range(EMPTY_REPLY_ATTEMPTS):
            is_empty = True
            async for content in self._request(body):
                is_empty = False
                yield content
            if not is_empty:
                return
        raise GroqError("Groq reply failed: the model returned an empty reply")

    async def _request(self, body: Mapping[str, object]) -> AsyncGenerator[str]:
        try:
            async with self._client.stream("POST", "/chat/completions", json=body) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    if content := _delta_text(json.loads(line.removeprefix("data: "))):
                        yield content
        except httpx.HTTPError as error:
            raise _failure("reply", error) from error


class GroqVision:
    """Looks at one camera frame with a Groq model that accepts images (no local model needed).

    Verified 2026-12-22: qwen/qwen3.8-27b described the test frame correctly.
    """

    name = "groq"

    def __init__(self, model: str, client: httpx.AsyncClient) -> None:
        self._model = model
        self._client = client

    async def describe(self, jpeg: bytes, question: str) -> str:
        image = base64.b64encode(jpeg).decode("ascii")
        body = {
            "model": self._model,
            "max_tokens": MAX_ANSWER_TOKENS,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": build_vision_prompt(question)},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image}"},
                        },
                    ],
                }
            ],
        }
        try:
            response = await self._client.post("/chat/completions", json=body)
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise _failure("vision", error) from error
        match response.json():
            case {"choices": [{"message": {"content": str(content)}}]}:
                return content.strip()
            case _:
                return ""
