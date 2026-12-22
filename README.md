# NOVA: a talking AI colleague

NOVA is a 3D avatar that you talk to out loud. It listens through the browser microphone and
answers with its own voice, lip-synced, in real time. It was built for the talk *"Become Leaders —
In the Age of Artificial Intelligence"* and for an Organizational Behaviour course (MGT 322). It
answers from a small knowledge base of course notes, can look through the camera when asked, and
remembers who said what during the session.

## What NOVA can do

- **Talk in real time:** listens through the microphone and answers aloud within about a second;
  you can interrupt it mid-sentence, or type instead of speaking.
- **Lip-synced 3D avatars:** a human (Ready Player Me model via TalkingHead) and a capybara,
  each with its own voice.
- **Gestures and emotions:** nods, waves, shrugs, thumbs-up, laughter and facial expressions
  that follow what it says.
- **Vision:** with the camera on, ask "what am I holding?" and it looks at one frame and
  describes it. It never identifies people from their faces.
- **Course knowledge:** answers from the MGT 322 syllabus, Organizational Behaviour notes and
  the talk's briefing, and says where an answer comes from.
- **Memory:** remembers who said what during the session, and brings it up later, until
  the presenter resets it.
- **Speaker awareness:** knows who is talking when they introduce themselves or the presenter
  picks a name, and greets them.
- **Proactive:** follows up when a question it asked goes unanswered.
- **Keeps going when a service fails:** moves from Gemini to Groq to offline mode by itself.

**Three modes:** if one fails, NOVA moves on to the next by itself.

| Mode | What runs where | Needs |
|---|---|---|
| **Gemini** (default) | Google's Gemini Live hears, thinks and speaks | `GEMINI_API_KEY` |
| **Groq** (backup) | Groq's cloud hears (Whisper) and writes (an open Qwen model); the Kokoro voice runs on your machine | `GROQ_API_KEY` |
| **Offline** | Everything on your machine: Whisper, Qwen 3.5 4B (MLX) and Kokoro | A Mac with Apple Silicon and ~4 GB for the models |

Order: **Gemini → Groq → Offline**. A Gemini key that runs out of quota is rested for 5 minutes,
and when all your keys are out, the session moves to Groq. If Groq hits its rate limit, it goes offline.

## Quick start (macOS or Linux)

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), `make`, and Chrome or
Brave (for the microphone).

```bash
git clone <this repository> nova && cd nova
make install        # dependencies, .env from .env.example, and the local models
```

Then open `.env` (in the repository root) and add **your own** keys:

```bash
GEMINI_API_KEY=...   # https://aistudio.google.com/apikey
GROQ_API_KEY=...     # https://console.groq.com/keys (optional backup)
```

Start NOVA and open <http://127.0.0.1:8765>:

```bash
make run            # foreground; starts on Gemini, falls back to Groq, then offline
```

`make install` is safe to run again: it never overwrites `.env` and skips models it already has.
On Apple Silicon it downloads about 4 GB: Kokoro, Whisper and Qwen. On Linux (with any GPU, or
none) and other machines it downloads only the Kokoro voice (about 120 MB) and runs on the Gemini
and Groq APIs, because offline mode needs MLX.

### Choosing the starting mode

```bash
make gemini         # background server + opens the browser, starting on Gemini
make groq           # starting on Groq
make local          # starting fully offline (Apple Silicon)
make run MODE=groq  # foreground, any mode
make stop           # stop the background server
```

## Docker (Gemini and Groq modes)

```bash
make env            # creates .env from .env.example; add your keys
docker compose up --build    # or: make docker-up
```

Open <http://localhost:8765>. The image includes the Kokoro voice, so the Groq backup works.
Offline mode and local camera vision need MLX on Apple Silicon, so they are not in the image, and
the camera is off there. Conversation memory is kept in a Docker volume; `docker compose down -v`
clears it.

## Using it on stage

- Press **Start** (or Space). Speak; NOVA answers. Press **T** to type instead.
- Move the mouse to the top-left for **Camera**, **Reset**, **Fullscreen** and **Setup**.
  Space mutes, F toggles fullscreen and D opens Setup.
- **Setup** has the avatar choice, the mode button (Realtime → Groq → Offline), a voice test
  and live latency figures.
- With the camera on, ask "what am I holding?". NOVA takes **one** frame only when asked; it
  never streams video and never identifies people from their faces.

## Configuration

Everything is in `.env`; see [.env.example](.env.example) for every option. NOVA reads `.env` and
the relative paths in it from the repository root, so always start it from there (the
`make` targets do).

## Development

```bash
make check          # ruff, format check, pyright, pytest
make test           # tests only
make probe          # check each Gemini key with a real Live connection (never prints keys)
make bench          # local vision latency
uv run python -m scripts.benchmark groq      # spoken-turn latency through Groq
uv run python -m scripts.benchmark pipeline  # spoken-turn latency fully offline
```

Layout: `backend/` (FastAPI server, conversation orchestrator, providers), `frontend/`
(the stage, plain ES modules with no build step), `knowledge/` (course notes and briefing as
JSON; the briefing PDF they were extracted from is not published, so `make knowledge` needs
your own `knowledge/presentation.pdf`), `prompts/persona.md` (NOVA's character), `scripts/` (setup, probes, benchmarks),
`tests/`.

## Privacy

- API keys stay in your `.env` and are never logged.
- Audio goes to the mode's provider (Google or Groq), or nowhere in offline mode.
- Camera frames are sent only when someone asks NOVA to look.
- Conversation memory is a local SQLite file (`data/nova.db`), cleared by **Reset**.

## Licences and credits

NOVA's code is released under the [MIT licence](LICENSE). Third-party code and assets are listed in
[frontend/vendor/THIRD_PARTY_NOTICES.md](frontend/vendor/THIRD_PARTY_NOTICES.md). three.js,
TalkingHead and HeadAudio are MIT-licensed. The human avatar (`frontend/avatar/brunette.glb`) is
**CC BY-NC 4.0**: non-commercial use only, with attribution ("Avatar created at Ready Player Me,
distributed with TalkingHead by Mika Suominen"). Downloaded models keep their own licences:
Kokoro (Apache-2.0), Whisper (MIT), Qwen 3.5 (see its model card).
