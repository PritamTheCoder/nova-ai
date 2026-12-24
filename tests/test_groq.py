import json

import httpx
import pytest

from nova_avatar.providers.groq import GroqAsr, GroqError, GroqLlm


def _transport(handler: httpx.MockTransport) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url="https://groq.test/openai/v1", transport=handler)


async def test_asr_sends_wav_in_english_and_returns_the_text() -> None:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"text": " Will AI replace testers? "})

    asr = GroqAsr("whisper-large-v3-turbo", client=_transport(httpx.MockTransport(handle)))
    text = await asr.transcribe(b"\x00\x00" * 16_000)
    assert text == "Will AI replace testers?"
    body = seen[0].content
    assert seen[0].url.path.endswith("/audio/transcriptions")
    assert b'name="model"\r\n\r\nwhisper-large-v3-turbo' in body
    assert b'name="language"\r\n\r\nen' in body
    assert b"RIFF" in body and b"WAVE" in body  # PCM wrapped as a WAV file


async def test_asr_listens_for_the_configured_language() -> None:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"text": "नमस्ते"})

    client = _transport(httpx.MockTransport(handle))
    asr = GroqAsr("whisper-large-v3-turbo", client=client, language="ne")
    assert await asr.transcribe(b"\x00\x00" * 16_000) == "नमस्ते"
    assert b'name="language"\r\n\r\nne' in seen[0].content


async def test_asr_skips_the_request_for_silence() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request for an empty clip")

    asr = GroqAsr("whisper-large-v3-turbo", client=_transport(httpx.MockTransport(handle)))
    assert await asr.transcribe(b"") == ""


def _sse(*deltas: str) -> bytes:
    lines = [
        f"data: {json.dumps({'choices': [{'delta': {'content': delta}}]})}\n\n" for delta in deltas
    ]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


async def test_llm_streams_content_with_the_system_prompt_first() -> None:
    bodies: list[dict[str, object]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, content=_sse("Herzberg ", "", "split factors."))

    llm = GroqLlm("openai/gpt-oss-120b", client=_transport(httpx.MockTransport(handle)))
    pieces = [piece async for piece in llm.stream("You are NOVA.", (("user", "Herzberg?"),))]
    assert pieces == ["Herzberg ", "split factors."]
    body = bodies[0]
    assert body["model"] == "openai/gpt-oss-120b" and body["stream"] is True
    assert body["messages"] == [
        {"role": "system", "content": "You are NOVA."},
        {"role": "user", "content": "Herzberg?"},
    ]
    assert body["reasoning_effort"] == "low"  # gpt-oss thinks first unless told not to bother


async def test_llm_turns_http_failures_into_groq_errors() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "rate limited"}})

    llm = GroqLlm("openai/gpt-oss-120b", client=_transport(httpx.MockTransport(handle)))
    with pytest.raises(GroqError, match="429"):
        _ = [piece async for piece in llm.stream("s", (("user", "hi"),))]


async def test_asr_turns_network_failures_into_groq_errors() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route to host")

    asr = GroqAsr("whisper-large-v3-turbo", client=_transport(httpx.MockTransport(handle)))
    with pytest.raises(GroqError):
        await asr.transcribe(b"\x01\x00" * 1600)


def test_groq_error_is_a_runtime_error_so_the_pipeline_reports_it() -> None:
    assert issubclass(GroqError, RuntimeError)


async def test_llm_asks_again_once_when_the_reply_is_empty() -> None:
    replies = iter((_sse(""), _sse("Second try.")))

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=next(replies))

    llm = GroqLlm("qwen/qwen3.8-27b", client=_transport(httpx.MockTransport(handle)))
    pieces = [piece async for piece in llm.stream("s", (("user", "hi"),))]
    assert pieces == ["Second try."]


async def test_llm_reports_a_reply_that_stays_empty() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse(""))

    llm = GroqLlm("qwen/qwen3.8-27b", client=_transport(httpx.MockTransport(handle)))
    with pytest.raises(GroqError, match="empty"):
        _ = [piece async for piece in llm.stream("s", (("user", "hi"),))]


async def test_groq_vision_sends_the_frame_as_an_image_and_returns_the_answer() -> None:
    from nova_avatar.providers.groq import GroqVision

    bodies: list[dict[str, object]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": " A red mug. "}}]})

    vision = GroqVision("qwen/qwen3.8-27b", client=_transport(httpx.MockTransport(handle)))
    assert await vision.describe(b"\xff\xd8jpeg", "What am I holding?") == "A red mug."
    body = bodies[0]
    assert body["model"] == "qwen/qwen3.8-27b"
    content = body["messages"][0]["content"]  # type: ignore[index]
    image = next(part for part in content if part["type"] == "image_url")
    assert image["image_url"]["url"].startswith("data:image/jpeg;base64,")
    text = next(part for part in content if part["type"] == "text")["text"]
    assert "What am I holding?" in text and "identify" in text.lower()  # same privacy rules


async def test_groq_vision_failures_are_groq_errors() -> None:
    from nova_avatar.providers.groq import GroqVision

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={})

    vision = GroqVision("qwen/qwen3.8-27b", client=_transport(httpx.MockTransport(handle)))
    with pytest.raises(GroqError, match="429"):
        await vision.describe(b"jpeg", "?")
