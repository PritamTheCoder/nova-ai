"""Check NOVA's local setup: config file, which keys are set, and which models are present.

Never prints key values: only "set" or "missing". Makes no network calls (kept separate from
check_server.py on purpose, so nothing read here can leave the computer).
Usage: python3 check_config.py [NOVA_HOME]   (default: ~/.nova)
"""

import os
import sys

KEYS = ("GEMINI_API_KEY", "GEMINI_API_KEY2", "GEMINI_API_KEY3", "GROQ_API_KEY")
KOKORO = "Groq and offline"
# label, .env setting that can move it (None: fixed), default path under NOVA_HOME, min MB, use
MODELS = (
    ("Kokoro voice", "NOVA_KOKORO_MODEL_PATH", "models/kokoro/kokoro-v1.0.int8.onnx", 50, KOKORO),
    ("Kokoro voices", "NOVA_KOKORO_VOICES_PATH", "models/kokoro/voices-v1.0.bin", 10, KOKORO),
    ("Nepali voice (google)", None, "models/piper/ne_NP-google-medium.onnx", 30, "Nepali"),
    ("Nepali voice (chitwan)", None, "models/piper/ne_NP-chitwan-medium.onnx", 30, "Nepali"),
    (
        "Whisper",
        "NOVA_WHISPER_MODEL_PATH",
        "models/whisper/ggml-large-v3-turbo-q5_0.bin",
        300,
        "offline",
    ),
    (
        "Qwen vision/LLM",
        "NOVA_LOCAL_VLM_PATH",
        "models/qwen3.5-4b-mlx-4bit",
        0,
        "offline and local camera",
    ),
)


def read_env(path):
    values = {}
    with open(path, encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, _, value = line.partition("=")
            values[name.strip()] = value.strip().strip("'\"")
    return values


def size_of(path):
    if os.path.isdir(path):
        return sum(
            os.path.getsize(os.path.join(root, name))
            for root, _, files in os.walk(path)
            for name in files
        )
    return os.path.getsize(path) if os.path.isfile(path) else -1


def main():
    home = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/.nova")
    print(f"NOVA config in {home}")
    if not os.path.isdir(home):
        print("  !! folder missing: run `nova setup` first")
        return
    env_path = os.path.join(home, ".env")
    env = {}
    if os.path.isfile(env_path):
        env = read_env(env_path)
        for key in KEYS:
            print(f"  {key:<22}: {'set' if env.get(key) else 'missing'}")
        if not env.get("GEMINI_API_KEY") and not env.get("GROQ_API_KEY"):
            print("  note: no API key set, so only offline mode (Apple Silicon) can work")
        print(f"  {'default mode':<22}: {env.get('NOVA_DEFAULT_MODE', 'realtime')}")
        print(f"  {'speech language':<22}: {env.get('NOVA_SPEECH_LANGUAGE', 'ne')}")
        if os.stat(env_path).st_mode & 0o077:
            print(f"  note: .env is readable by other users; `chmod 600 {env_path}` is safer")
    else:
        print("  !! .env missing: run `nova setup`")
    for label, setting, default, min_mb, needed in MODELS:
        location = os.path.expanduser(env.get(setting) or default) if setting else default
        size = size_of(os.path.join(home, location))
        if size < 0:
            state = "missing"
        elif size < min_mb * 1e6:
            state = f"INCOMPLETE ({size / 1e6:.0f} MB); rerun `nova setup`"
        else:
            state = f"ok ({size / 1e6:.0f} MB)"
        print(f"  {label:<22}: {state}  [{needed}]")
    for name in ("persona.md", "knowledge"):
        present = os.path.exists(os.path.join(home, name))
        print(f"  {name:<22}: {'present' if present else 'missing'}")


if __name__ == "__main__":
    main()
