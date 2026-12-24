"""Ask the running NOVA server what works. Calls only http://127.0.0.1:<port>/api/health.

Reads no files. Usage: python3 check_server.py [port]   (default: 8765)
"""

import json
import sys
import urllib.error
import urllib.request

LABELS = {
    "realtime": "Gemini mode",
    "groq": "Groq mode",
    "pipeline": "offline mode",
    "vision": "camera vision",
    "gemini_key": "Gemini key loaded",
    "kokoro": "English voice (Kokoro)",
    "whisper": "offline hearing (Whisper)",
    "local_llm": "offline brain (Qwen)",
}


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    url = f"http://127.0.0.1:{port}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            health = json.load(response)
    except (urllib.error.URLError, OSError, ValueError) as error:
        print(f"NOVA is not answering on port {port} ({error}).")
        print("Start it with `nova start`, or check `nova status`.")
        sys.exit(1)
    caps = health.get("capabilities", {})
    print(f"NOVA is running at http://127.0.0.1:{port}")
    print(f"  {'starts in':<26}: {health.get('default_mode', '?')} mode")
    for key, label in LABELS.items():
        if key in caps:
            print(f"  {label:<26}: {'yes' if caps[key] else 'no'}")
    print(f"  {'knowledge topics':<26}: {health.get('knowledge_concepts', '?')}")
    if "knowledge_passages" in health:  # NOVA 0.1.0 and later
        print(f"  {'document passages':<26}: {health['knowledge_passages']}")
    if not any(caps.get(mode) for mode in ("realtime", "groq", "pipeline")):
        print("  !! no mode is available: add an API key to ~/.nova/.env, or set up offline mode")


if __name__ == "__main__":
    main()
