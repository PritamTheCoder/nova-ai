# Agensi submit form: what to paste where

Agensi refuses links to other websites in any buyer-facing field: name, summary, description, FAQ, limitations and support. That includes the GitHub repo. Nothing below contains a link; keep it that way. Character limits are noted where Agensi states them.

## ZIP

Run `make skill`, then upload `dist/nova-voice-assistant-<version>.zip`.

## Name (max 60, unique, must not look like a file name)

```
NOVA: Talking 3D Voice Assistant on Your Computer
```

That is 49 characters.

## Summary (max 300, one plain sentence)

```
Your agent installs NOVA, a voice assistant with a lip-synced 3D avatar that you talk to in your browser, then sets it up with your own persona, documents and language, and fixes it when something breaks.
```

## What it does (3–6 bullets, each starting with a verb)

- Checks your computer and tells you which NOVA modes it can run (cloud, backup, or fully offline)
- Installs NOVA and its voices, and starts it in your browser
- Guides you to add your own Gemini or Groq key without the key ever appearing in the chat
- Writes a persona for your event, class or home, and loads your own documents as NOVA's knowledge
- Switches NOVA to English or Nepali speech, offline mode, or another voice
- Diagnoses microphone, browser, port, quota and model problems, and explains the fix

## Who it's for (up to 4, each with a sample request)

| Buyer | Sample request |
|---|---|
| Teachers and speakers | "Set up NOVA to co-present my workshop on climate data; here are my slides." |
| Makers and tinkerers | "Install NOVA on my M2 MacBook and make it work offline." |
| Nepali speakers | "I want an assistant I can talk to in Nepali. Set NOVA up for that." |
| Small teams and receptions | "Give NOVA our office FAQ and run it on the lobby screen." |

## Description (Markdown, shown as "About this skill")

```markdown
NOVA is a voice assistant with a 3D talking avatar. It runs on your own Mac or Linux computer and you talk to it in Chrome or Brave. It answers out loud with lip-synced speech, remembers the conversation, and can look through your camera.

This skill turns your AI agent into NOVA's installer and technician. It checks your machine, installs NOVA, gets your keys in place safely, starts it, and then helps you make it yours: a persona for your event or classroom, your own documents as its knowledge, and English or Nepali speech.

**Three ways to run**
- **Gemini mode:** the most natural real-time conversation. Needs a free Gemini API key.
- **Groq mode:** a fast backup. Needs a free Groq API key; the voice is generated on your computer.
- **Offline mode:** everything on your computer, nothing sent anywhere. Needs an Apple Silicon Mac and about 4 GB of models.

NOVA switches mode by itself when one fails or runs out of free quota.

**Safe by design:** your keys stay in a local file you edit yourself, and the skill never asks for, prints or sends them. NOVA listens only on your own computer. The skill explains each command before running it and asks before large downloads or deletions.
```

## Technical details (for developers)

```
- Installs the open-source NOVA package from PyPI with uv (isolated tool environment, no sudo).
- Server: Python 3.12, FastAPI, WebSocket audio streaming; frontend: three.js avatar with audio-driven lip sync.
- Speech: Gemini Live; or Groq Whisper and an LLM with local Kokoro (English) and Piper (Nepali) voices; or offline whisper.cpp, Qwen 4B (MLX) and Kokoro/Piper.
- Models download from their official sources, pinned to fixed revisions: ~260 MB, or ~3.6 GB more for offline.
- Bundled scripts use the Python standard library only: preflight (no network), config check (never prints keys, no network) and server health (localhost only).
- Data: ~/.nova (settings, persona, knowledge, models, local conversation history).
```

## See it in action (a real request and full result, 700+ characters)

Capture this during the clean-machine test: one real, unedited run. Don't write it by hand. Suggested request:

> "Set up NOVA on this Mac so I can talk to it in Nepali and English."

Include the agent's preflight summary, the install and setup steps, the `check_server.py` output, and the final instructions. For reference, this is the real `check_server.py` output on the development Mac:

```
NOVA is running at http://127.0.0.1:8765
  starts in                 : realtime mode
  Gemini mode               : yes
  Groq mode                 : yes
  offline mode              : yes
  camera vision             : no
  ...
```

## Compatibility note

```
macOS (Apple Silicon or Intel) or Linux, with Chrome or Brave. Offline mode needs an Apple Silicon Mac with 16 GB memory. Windows is not supported.
```

## Categories (up to 3; the first decides the category page)

Check the current list on the form. Suggested, in order: **Productivity / Assistants**, **Developer tools / Setup**, **Education**.

## Tags and use cases

Tags: `voice assistant`, `3d avatar`, `talking avatar`, `speech`, `offline ai`, `nepali`, `gemini`, `groq`, `local ai`, `presentation`

Use cases: copy the four `use_cases` lines from SKILL.md's frontmatter. The form may fill them in for you.

## Permissions (detected from the ZIP; check and add "Requires")

- **Runs commands:** `uv tool install`, the `nova` command, and the three bundled Python scripts.
- **Network:** only `http://127.0.0.1:8765/api/health`, from `check_server.py`.
- **Reads files:** `~/.nova/.env` (only reports whether each key is set) and model file sizes.

**Requires** (one item each):
- uv (from PyPI or Homebrew)
- Python packages from PyPI: `nova-avatar`
- Chrome or Brave
- A Google Gemini API key or a Groq API key (free tiers available), not needed for offline mode

## Limitations

```
- Windows is not supported. Offline mode needs an Apple Silicon Mac.
- Gemini and Groq modes send your speech (and camera frames, if vision is on) to those providers under their terms; offline mode sends nothing.
- Free API tiers have daily limits; NOVA falls back to another mode when one runs out.
- NOVA has no login: keep it on your own computer (the default).
```

## FAQ

**Do I need to pay for an AI service?**
No. Gemini and Groq both have free tiers, and offline mode needs no key at all.

**Does my voice leave my computer?**
In offline mode, no. In Gemini or Groq mode, yes, to that provider.

**Can it speak Nepali?**
Yes. It replies in the language you speak, English or Nepali, with dedicated Nepali voices.

**Can I give it my own documents?**
Yes. Drop PDFs or Markdown files into its knowledge folder and the skill rebuilds its knowledge.

**How do I remove it?**
Ask your agent. It stops NOVA, uninstalls it, and asks before deleting your settings and history.

## Price

**Free** for the first listing, as the plan recommends. Free listings need no payout setup and carry no refund risk. If you charge later: one-time from $1, or $5 and up so buyers can pay by card. Every paid sale carries Agensi's 30-day money-back guarantee.

## Logo and media

- Logo: 512×512 square of the NOVA avatar's face.
- Screenshots, up to 6:
  - the talking avatar;
  - mode switch;
  - preflight output;
  - a Nepali exchange;
  - offline mode;
  - camera vision.
- Video (optional): a 60–90 s Loom of the skill installing NOVA and the first conversation.
