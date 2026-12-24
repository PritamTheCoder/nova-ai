# What NOVA needs

## Computers

| | Gemini mode | Groq mode | Offline mode |
|---|---|---|---|
| macOS, Apple Silicon (M1 or newer) | yes | yes | yes |
| macOS, Intel | yes | yes | no |
| Linux (x86_64 or arm64) | yes | yes | no |
| Windows | not supported | not supported | not supported |

- **Browser:** Chrome or Brave. Safari and Firefox lack audio features NOVA relies on.
- **Devices:** a microphone; speakers or headphones (headphones stop NOVA hearing itself); a camera only if the user wants vision.
- **Python:** installed automatically by `uv`. The user doesn't need their own Python 3.12.

## Disk and memory

| Mode | Download | Memory |
|---|---|---|
| Gemini | ~260 MB of voices (used for the Groq backup and for Nepali) | 4 GB is enough |
| Groq | same ~260 MB | 4 GB is enough |
| Offline | ~260 MB voices, Whisper (~550 MB) and Qwen 4-bit (~3 GB) | 16 GB recommended |

## API keys (bring your own)

| Key | Where | Cost |
|---|---|---|
| `GEMINI_API_KEY` | https://aistudio.google.com/apikey | Free tier with daily limits; paid beyond that |
| `GROQ_API_KEY` | https://console.groq.com/keys | Free tier with rate limits |

Up to three Gemini keys can be set (`GEMINI_API_KEY2`, `GEMINI_API_KEY3`). NOVA uses them in turn and skips a key for 5 minutes after it runs out of quota.

## What each mode sends off the computer

- **Gemini:** the user's voice and, with vision on, camera frames go to Google.
- **Groq:** the user's voice and the conversation text go to Groq. The voice NOVA speaks with is made locally.
- **Offline:** nothing leaves the computer.

## Fallback

If a mode fails, NOVA moves on to the next one that is available: Gemini → Groq → offline.
