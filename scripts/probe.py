"""Print what this machine and the configured keys can actually do. Never prints a key.

The model list does not show Live models, so each key is checked by opening (and closing) a real
Live session with the configured model.
"""

import asyncio
import time
from importlib.metadata import version

from google import genai
from google.genai import types

from nova_avatar.config import detect_capabilities, load_settings
from nova_avatar.providers.base import ProviderConnectionError
from nova_avatar.providers.realtime import GeminiLiveProvider


def _text_models(client: genai.Client) -> list[str]:
    return sorted(
        model.name or ""
        for model in client.models.list()
        if "generateContent" in (model.supported_actions or ())
    )


async def _check_live(key: str, model: str, api_version: str | None) -> str:
    provider = GeminiLiveProvider(key, model, None, api_version=api_version)
    started = time.monotonic()
    try:
        await provider.connect("Connectivity check.", (), None)
    except ProviderConnectionError as error:
        return f"FAILED ({error})"
    finally:
        await provider.close()
    return f"ok, connected in {(time.monotonic() - started) * 1000:.0f} ms"


def main() -> None:
    settings = load_settings()
    print(f"google-genai {version('google-genai')}")
    print(f"capabilities: {detect_capabilities(settings)}")
    keys = settings.gemini_api_keys()
    if not keys:
        print("No GEMINI_API_KEY configured: realtime mode unavailable.")
        return
    print(f"live model {settings.live_model!r} on API {settings.live_api_version or 'default'}")
    for slot, key in enumerate(keys, start=1):
        result = asyncio.run(
            _check_live(key.get_secret_value(), settings.live_model, settings.live_api_version)
        )
        print(f"  key {slot}/{len(keys)}: {result}")
    client = genai.Client(
        api_key=keys[0].get_secret_value(),
        http_options=types.HttpOptions(timeout=15_000),
    )
    print("Text/vision models (key 1):", *_text_models(client), sep="\n  ")


if __name__ == "__main__":
    main()
