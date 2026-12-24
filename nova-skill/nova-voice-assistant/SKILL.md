---
name: nova-voice-assistant
description: Installs, configures, runs and troubleshoots NOVA, a voice assistant with a 3D talking avatar that runs on the user's own Mac or Linux computer. Use it when the user wants to set up NOVA, start or stop it, switch its mode, change its persona, knowledge, language or voice, or fix something that isn't working.
summary: Set up and run NOVA, a talking 3D voice assistant, on your own computer, then make it yours.
version: 0.1.0
tags: [voice-assistant, avatar, local-ai, speech, setup]
keywords: [voice assistant, 3D avatar, talking avatar, Gemini Live, Groq, offline AI, Nepali, text to speech]
use_cases:
  - Install NOVA and talk to it in the browser within minutes
  - Run a fully offline voice assistant on an Apple Silicon Mac
  - Give the assistant your own persona and knowledge for an event or a class
  - Diagnose why the microphone, voice or a mode is not working
---

# NOVA voice assistant

NOVA is a voice assistant with a 3D talking avatar. It runs on the user's computer: a small Python server, plus a page opened in Chrome or Brave. The user speaks, and NOVA answers out loud with lip-synced speech. It can also look through the camera.

Your job is to get NOVA working on this computer and adapt it to the user. Work in the order below and stop at any step the user doesn't need.

## Ground rules (always)

- **Say what each command does before you run it.** Ask before anything that deletes files, needs `sudo`, or downloads more than 500 MB.
- **API keys:**
  - Never ask the user to paste a key into the chat.
  - Never print, log or echo a key.
  - Keys belong only in NOVA's `.env` file, which the user edits themselves.
  - To check a key, use `scripts/check_config.py`. It reports only whether each key is set.
- **Never install anything system-wide** without asking. NOVA installs into its own isolated tool environment.
- If a step fails, read `references/troubleshooting.md` before trying something else.

## 1. Check the computer

Run `scripts/preflight.py`. It reports:

- the OS and chip;
- whether `uv` is installed;
- free disk space and memory;
- whether port 8765 is free;
- which NOVA modes this machine can run.

Explain the result in one or two sentences. The three modes are described in `references/requirements.md`:

| Mode | Needs | Runs where |
|---|---|---|
| Gemini (default, best) | Free Gemini API key | Google's servers hear and answer; avatar is local |
| Groq (backup) | Free Groq API key | Groq hears and thinks; the voice is made locally |
| Offline | Apple Silicon Mac, about 4 GB of models | Everything on this computer |

## 2. Install

1. If `uv` is missing, install it. Show the command and get approval first. Use `brew install uv` if Homebrew is present; otherwise use `python3 -m pip install --user uv`, since uv is a public PyPI package. Don't pipe an install script into a shell.
2. Install NOVA from PyPI, pinned to the version this skill was tested with:
   ```
   uv tool install nova-avatar==0.1.0
   ```
   On an Apple Silicon Mac where the user wants offline mode, install `nova-avatar[local]==0.1.0` instead.
3. Create NOVA's home folder and download the voices:
   ```
   nova setup
   ```
   This creates `~/.nova` with `.env`, `persona.md` and a `knowledge/` folder. It also downloads the voice models from their official Hugging Face pages: about 260 MB. For offline mode, `nova setup --offline` adds Whisper and Qwen, about 3.6 GB more. Ask before running it.

## 3. Add API keys

Ask which mode the user wants, then tell them which key to get:

- **Gemini:** https://aistudio.google.com/apikey (free tier available).
- **Groq:** https://console.groq.com/keys (free tier available).

Tell them to open `~/.nova/.env` in their editor and paste the key after `GEMINI_API_KEY=` or `GROQ_API_KEY=`. Then run `scripts/check_config.py` to confirm the key is set, without revealing it. Offline mode needs no key.

## 4. Start and verify

```
nova start              # background server; opens the browser when healthy
nova start --mode groq  # or --mode offline
```

Then run `scripts/check_server.py`. It calls only `http://127.0.0.1:8765/api/health` and reports which modes are live. Tell the user:

1. Open http://127.0.0.1:8765 in **Chrome or Brave**.
2. Allow the microphone, and the camera if they want vision.
3. Press the talk button and speak.

Stop the server with `nova stop`; `nova status` shows whether it's running.

## 5. Make it theirs (only if asked)

Details are in `references/customization.md`.

- **Persona:** edit `~/.nova/persona.md` (name, tone, audience, what to avoid), then run `nova restart`.
- **Knowledge:** put PDFs or Markdown files in `~/.nova/knowledge/documents/`, then run `nova knowledge build` and `nova restart`. NOVA answers from them and cites them.
- **Language:** NOVA replies in the language it is spoken to, English or Nepali. For an English-only event, set `NOVA_SPEECH_LANGUAGE=en` in `.env`.
- **Avatar:** choose the human or the capybara from the avatar menu on the page.

## 6. Fix problems

Run `scripts/check_config.py` and `scripts/check_server.py`, then match the symptom in `references/troubleshooting.md`. The most common causes:

- The page was opened in Safari or Firefox.
- The microphone permission was denied.
- Port 8765 is already in use.
- A Gemini key has run out of free quota. NOVA then falls back to Groq or offline mode by itself.

## 7. Update or remove

- **Update:** `uv tool install --force nova-avatar==<new version>`.
- **Remove:** run `nova stop`, then `uv tool uninstall nova-avatar`. Ask before deleting `~/.nova`, because it holds the user's keys, persona, knowledge and conversation history. See `references/install.md`.

## Limits to be honest about

- Offline mode needs an Apple Silicon Mac. Windows is not supported; WSL is untested.
- Gemini and Groq modes send the user's speech, and camera frames if vision is on, to those companies under their terms. Offline mode sends nothing.
- Free API tiers have daily limits. NOVA switches mode when one runs out.
