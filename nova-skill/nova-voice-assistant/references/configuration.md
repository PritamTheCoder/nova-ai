# Configuration (`~/.nova/.env`)

The user edits this file themselves. You may set **non-secret** settings for them, after saying what you'll change. Never write, read out or print API keys.

After any change, run `nova restart`.

## Keys

| Setting | Meaning |
|---|---|
| `GEMINI_API_KEY` | Gemini mode (best). Optional extras: `GEMINI_API_KEY2`, `GEMINI_API_KEY3` |
| `GROQ_API_KEY` | Groq backup mode |

## Behaviour

| Setting | Default | Options |
|---|---|---|
| `NOVA_DEFAULT_MODE` | `realtime` | `realtime` (Gemini), `groq`, `pipeline` (offline) |
| `NOVA_SPEECH_LANGUAGE` | `ne` | `ne` hears Nepali and English. `en` is English only, and more accurate at an English-only event |
| `NOVA_VISION_PROVIDER` | `local` | `local` (Qwen, Apple Silicon), `gemini`, or `off` to turn the camera off |
| `NOVA_PORT` | `8765` | Any free port |
| `NOVA_HOST` | `127.0.0.1` | Keep this. `0.0.0.0` exposes NOVA to the local network, with no password |

## Advanced (leave unless the user asks)

| Setting | Default |
|---|---|
| `NOVA_LIVE_MODEL` | `gemini-live-1` |
| `NOVA_GROQ_LLM_MODEL` | `qwen/qwen3.8-27b` |
| `NOVA_VISION_MODEL` | `gemini-3.5-flash-lite` |
| `NOVA_NEPALI_VOICES` | JSON with one voice per avatar, e.g. `{"human": "models/piper/ne_NP-google-medium.onnx#0", "capybara": "models/piper/ne_NP-chitwan-medium.onnx"}`. `#n` picks a speaker |
| `NOVA_KOKORO_MODEL_PATH`, `NOVA_WHISPER_MODEL_PATH`, `NOVA_LOCAL_VLM_PATH` | Paths, only if the models live elsewhere |

## Language notes

- NOVA answers in the language it is spoken to: English, or Nepali (Devanagari or romanized).
- **Gemini mode** handles both languages by itself.
- **Groq and offline modes:** keep `NOVA_SPEECH_LANGUAGE=ne` for Nepali. Automatic detection often mistakes Nepali for Bengali or Gujarati.
- **Voices:** Nepali sentences are spoken with the Piper Nepali voices, English with Kokoro. Numbers are read in Nepali.
