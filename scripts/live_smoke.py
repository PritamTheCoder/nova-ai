"""Real Gemini Live round trip: send text, save NOVA's audio to data/smoke.wav, time first audio."""

import asyncio
import time
import wave
from pathlib import Path

from nova_avatar.config import load_settings
from nova_avatar.providers.base import AudioOut, ProviderError, TurnComplete
from nova_avatar.providers.realtime import GeminiLiveProvider

OUTPUT_PATH = Path("data/smoke.wav")
OUTPUT_SAMPLE_RATE_HZ = 24_000


async def main() -> None:
    settings = load_settings()
    keys = settings.gemini_api_keys()
    if not keys:
        raise SystemExit("GEMINI_API_KEY is not configured")
    provider = GeminiLiveProvider(
        keys[0].get_secret_value(),
        settings.live_model,
        settings.live_voices.get("human"),
        api_version=settings.live_api_version,
    )
    started = time.monotonic()
    await provider.connect("You are a friendly assistant. Be brief.", (), None)
    print(f"connected in {(time.monotonic() - started) * 1000:.0f} ms")
    sent = time.monotonic()
    await provider.send_text("Say hello in five words.")
    chunks: list[bytes] = []
    first_audio_ms: float | None = None
    async for event in provider.events():
        if isinstance(event, AudioOut):
            if first_audio_ms is None:
                first_audio_ms = (time.monotonic() - sent) * 1000
            chunks.append(event.pcm)
        elif isinstance(event, ProviderError):
            raise SystemExit(f"provider error: {event.message}")
        elif isinstance(event, TurnComplete):
            break
    await provider.close()
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    with wave.open(str(OUTPUT_PATH), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(OUTPUT_SAMPLE_RATE_HZ)
        output.writeframes(b"".join(chunks))
    print(f"first audio after {first_audio_ms:.0f} ms; wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
