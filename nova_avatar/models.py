"""Download the local models into ./models (`nova setup`, `make models`; safe to re-run).

- Kokoro voice (~120 MB): every platform. The Groq backup and offline mode speak with it.
- Piper Nepali voices (~140 MB): every platform. They speak NOVA's Nepali replies.
- Whisper large-v3-turbo q5 (~550 MB) and Qwen3.5-4B MLX 4-bit (~3 GB): Apple Silicon only,
  for the fully offline mode and local camera vision (MLX needs a Mac with an M-series chip).

Files already present are skipped. Paths match the defaults in nova_avatar/config.py. This file
uses the standard library only (plus huggingface_hub for Qwen), so the Docker image can run it
alone before the package is installed.
"""

import argparse
import platform
import sys
import urllib.request
from pathlib import Path
from typing import Final

MODELS_DIR: Final = Path("models")
KOKORO_RELEASE: Final = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
)
WHISPER_REVISION: Final = "5359861c739e955e79d9a303bcbc70fb988958b1"  # 574,041,195 bytes, tested
WHISPER_URL: Final = (
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/"
    f"{WHISPER_REVISION}/ggml-large-v3-turbo-q5_0.bin"
)
QWEN_REPO: Final = "mlx-community/Qwen3.5-4B-MLX-4bit"
QWEN_REVISION: Final = "32f3e8ecf65426fc3306969496342d504bfa13f3"  # the benchmarked snapshot
PIPER_REVISION: Final = "97f2183611472245675bc257b5849a85ad0e853e"  # the tested snapshot
PIPER_VOICES: Final = (
    f"https://huggingface.co/rhasspy/piper-voices/resolve/{PIPER_REVISION}/ne/ne_NP"
)
# google: 18 female speakers (OpenSLR 43, CC BY-SA 4.0); chitwan: one male speaker (CC0).
NEPALI_VOICES: Final = ("google", "chitwan")
DOWNLOAD_CHUNK_BYTES: Final = 1 << 20

FILES: Final = (
    (f"{KOKORO_RELEASE}/kokoro-v1.0.int8.onnx", MODELS_DIR / "kokoro" / "kokoro-v1.0.int8.onnx"),
    (f"{KOKORO_RELEASE}/voices-v1.0.bin", MODELS_DIR / "kokoro" / "voices-v1.0.bin"),
    *(
        (
            f"{PIPER_VOICES}/{voice}/medium/ne_NP-{voice}-medium.{suffix}",
            MODELS_DIR / "piper" / f"ne_NP-{voice}-medium.{suffix}",
        )
        for voice in NEPALI_VOICES
        for suffix in ("onnx", "onnx.json")
    ),
)
OFFLINE_FILES: Final = ((WHISPER_URL, MODELS_DIR / "whisper" / "ggml-large-v3-turbo-q5_0.bin"),)
QWEN_DIR: Final = MODELS_DIR / "qwen3.5-4b-mlx-4bit"


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def download(url: str, target: Path) -> None:
    if target.exists():
        print(f"  have {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")  # a broken download never looks finished
    print(f"  get  {target} ...", flush=True)
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
        while chunk := response.read(DOWNLOAD_CHUNK_BYTES):
            out.write(chunk)
    partial.rename(target)


def download_qwen() -> None:
    if (QWEN_DIR / "config.json").exists():
        print(f"  have {QWEN_DIR}")
        return
    from huggingface_hub import (  # installed with mlx-vlm (the `local` extra)
        snapshot_download,  # pyright: ignore[reportUnknownVariableType]
    )

    print(f"  get  {QWEN_DIR} (~3 GB) ...", flush=True)
    snapshot_download(QWEN_REPO, revision=QWEN_REVISION, local_dir=QWEN_DIR)


def fetch(offline: bool) -> None:
    """The voices always; Whisper and Qwen too when ``offline`` (Apple Silicon only)."""
    print("Voices (Kokoro for English, Piper for Nepali):")
    for url, target in FILES:
        download(url, target)
    if not offline:
        return
    if not is_apple_silicon():
        print("Offline mode needs Apple Silicon (MLX): skipping Whisper and Qwen.")
        return
    print("Offline mode (Whisper + Qwen):")
    for url, target in OFFLINE_FILES:
        download(url, target)
    download_qwen()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--voice-only", action="store_true", help="only the voices (what the Docker image needs)"
    )
    arguments = parser.parse_args()
    fetch(offline=not arguments.voice_only)


if __name__ == "__main__":
    main()
