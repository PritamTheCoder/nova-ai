# Security and privacy

## Rules for the agent

- **Keys:**
  - Never ask for an API key in chat.
  - Never print, log or echo one, or pass it on a command line.
  - Keys go only in `~/.nova/.env`, typed by the user.
- **Keep NOVA private.** It listens on `127.0.0.1` only. Don't change `NOVA_HOST` to `0.0.0.0` unless the user asks and understands that anyone on their network could then reach it: NOVA has no login.
- **No `sudo`.** NOVA never needs it.
- **Deleting:** remove only what the user approves, and never anything outside `~/.nova` and NOVA's own uv tool.
- **Logs:** before sharing logs with anyone, remove strings starting with `AIza` or `gsk_`.

## What the scripts in this skill do

| Script | Reads | Network | Writes |
|---|---|---|---|
| `scripts/preflight.py` | OS facts, free disk, memory | none | nothing |
| `scripts/check_config.py` | `~/.nova/.env` (reports only set or missing), model file sizes | none | nothing |
| `scripts/check_server.py` | nothing | `http://127.0.0.1:<port>/api/health` only | nothing |

## Data NOVA keeps

- **Conversation history and speaker names:** in `~/.nova/data/nova.db` (SQLite) on this computer.
- **Camera:** frames are not stored.
- **Off the computer:** in Gemini and Groq modes, speech, conversation text and (with vision on) camera frames go to that provider under its terms. Offline mode sends nothing.
