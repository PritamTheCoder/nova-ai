"""Environment-backed settings and a no-network capability probe."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="NOVA_", env_file=".env", extra="ignore", populate_by_name=True
    )

    gemini_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GEMINI_API_KEY", "gemini_api_key")
    )
    # Extra keys from other accounts, used in rotation. Both spellings are accepted.
    gemini_api_key_2: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "GEMINI_API_KEY2", "GEMINI_API_KEY_2", "GEMINI_APIKEY2", "gemini_api_key_2"
        ),
    )
    groq_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GROQ_API_KEY", "groq_api_key")
    )
    # Verified on Groq's /models list 2026-12-21. Measured with the real prompt: qwen3.8 first
    # token 0.41 s median, 0/8 empty replies; gpt-oss-120b 0.19 s but 1/8 empty.
    groq_llm_model: str = "qwen/qwen3.8-27b"
    groq_asr_model: str = "whisper-large-v3-turbo"
    # Accepts images (verified 2026-12-22); the camera's last resort, and the only vision on
    # machines without the local model (Linux, Docker). Shares the key's daily request limit.
    groq_vision_model: str = "qwen/qwen3.8-27b"
    gemini_api_key_3: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "GEMINI_API_KEY3", "GEMINI_API_KEY_3", "GEMINI_APIKEY3", "gemini_api_key_3"
        ),
    )
    # Verified 2026-12-21 with these keys: Live answers only on v1alpha; gemini-live-1 is the
    # recommended Live model and calls tools reliably (gemini-4-live skipped set_current_speaker).
    live_model: str = "gemini-live-1"
    live_api_version: str | None = "v1alpha"
    # Each avatar speaks in its own voice (Gemini prebuilt voices, verified with gemini-live-1).
    live_voices: dict[str, str] = {"human": "Aoede", "capybara": "Puck"}
    text_model: str | None = None
    vision_model: str | None = None
    vision_provider: Literal["gemini", "local", "off"] = "local"  # benchmarked default
    default_mode: Literal["realtime", "groq", "pipeline"] = "realtime"
    # Defaults are where `make install` (scripts/download_models.py) puts the models, relative
    # to the repository root, which is where NOVA runs from. Point elsewhere in .env if needed.
    local_vlm_path: Path | None = Path("models/qwen3.5-4b-mlx-4bit")
    kokoro_model_path: Path | None = Path("models/kokoro/kokoro-v1.0.int8.onnx")
    kokoro_voices_path: Path | None = Path("models/kokoro/voices-v1.0.bin")
    kokoro_voices: dict[str, str] = {"human": "af_heart", "capybara": "am_puck"}
    # Piper's Nepali voices speak every sentence written in Devanagari; Kokoro speaks the rest.
    # Measured pitch: the google voice's 18 speakers are all female (224-266 Hz), chitwan is
    # male (146 Hz), matching each avatar's English voice. "#n" picks a speaker in the file.
    nepali_voices: dict[str, str] = {
        "human": "models/piper/ne_NP-google-medium.onnx#0",
        "capybara": "models/piper/ne_NP-chitwan-medium.onnx",
    }
    # What Whisper listens for (offline and Groq). "ne" hears Nepali in Devanagari and still
    # writes English as English (measured on 6 English and 2 Nepali clips); "auto" mistakes
    # Nepali for Bengali or Gujarati and writes that script. Use "en" for English-only events.
    speech_language: str = "ne"
    whisper_model_path: Path | None = Path("models/whisper/ggml-large-v3-turbo-q5_0.bin")
    database_path: Path = Path("data/nova.db")
    knowledge_dir: Path = Path("knowledge")
    persona_path: Path = Path("prompts/persona.md")
    host: str = "127.0.0.1"
    port: int = 8765
    # Extra host names the page may be opened from (comma-separated), beyond this computer's.
    allowed_hosts: str = ""

    def socket_hosts(self) -> tuple[str, ...]:
        """Host names the WebSocket admits besides loopback; a wildcard bind adds none."""
        names = [name.strip() for name in self.allowed_hosts.split(",") if name.strip()]
        if self.host not in {"0.0.0.0", "::", ""}:
            names.append(self.host)
        return tuple(names)

    def gemini_api_keys(self) -> tuple[SecretStr, ...]:
        """Every configured key, in slot order, without blanks or duplicates."""
        present = (
            key
            for key in (self.gemini_api_key, self.gemini_api_key_2, self.gemini_api_key_3)
            if key is not None and key.get_secret_value().strip()
        )
        # Duplicates share a value, so which one the dict keeps is irrelevant; order is first-seen.
        return tuple({key.get_secret_value().strip(): key for key in present}.values())


@dataclass(frozen=True, slots=True)
class Capabilities:
    has_gemini: bool
    has_local_llm: bool
    has_kokoro: bool
    has_whisper: bool
    has_groq: bool = False


def _exists(path: Path | None) -> bool:
    return path is not None and path.expanduser().exists()


def detect_capabilities(settings: Settings) -> Capabilities:
    return Capabilities(
        has_gemini=bool(settings.gemini_api_keys()),
        has_local_llm=_exists(settings.local_vlm_path),
        has_kokoro=_exists(settings.kokoro_model_path) and _exists(settings.kokoro_voices_path),
        has_whisper=_exists(settings.whisper_model_path),
        has_groq=settings.groq_api_key is not None
        and bool(settings.groq_api_key.get_secret_value()),
    )


def load_settings() -> Settings:
    return Settings()
