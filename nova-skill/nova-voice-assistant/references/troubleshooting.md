# Troubleshooting

Start by running `scripts/check_config.py` and `scripts/check_server.py`, and reading the last 30 lines of `nova logs`. Then match the symptom below.

| Symptom | Likely cause | Fix |
|---|---|---|
| Page loads but NOVA never hears anything | Opened in Safari or Firefox, or the mic was blocked | Use Chrome or Brave. Click the lock icon in the address bar, set Microphone to Allow, then reload |
| Log shows the server started but no `WebSocket /ws [accepted]` line | The browser never connected | Open http://127.0.0.1:8765 yourself, or run `nova start` again, which opens it |
| `Port 8765 is already in use` | Another NOVA, or another app | `nova status`; if it's NOVA, use `nova stop`. Otherwise run `nova start --port 8766` |
| Gemini mode answers, then switches to Groq | Gemini key out of free quota (HTTP 429) | Normal fallback. Add `GEMINI_API_KEY2`, wait for the daily reset, or use a paid key |
| `403` or `PERMISSION_DENIED` from Gemini | The key isn't enabled for that model, or is restricted | Create a new key at aistudio.google.com/apikey in a project with the Gemini API enabled |
| Groq mode is missing in `check_server.py` | No `GROQ_API_KEY`, or the Kokoro voice is missing | Set the key; run `nova setup` |
| Offline mode is missing | Not Apple Silicon, `[local]` extra not installed, or models missing | Check with `preflight.py`. Then `uv tool install --force "nova-avatar[local]==<version>"` and `nova setup --offline` |
| Nepali speech is transcribed as gibberish or Bengali | Speech language set to auto or `en` | Set `NOVA_SPEECH_LANGUAGE=ne` in `.env`, then `nova restart` |
| NOVA reads numbers in English in Nepali replies | An older NOVA release | Update NOVA (see install.md) |
| NOVA hears itself and interrupts itself | Speakers too loud, no echo cancellation | Use headphones, or lower the volume |
| Camera button does nothing | Camera permission blocked, or `NOVA_VISION_PROVIDER=off` | Allow the camera in the browser, and check `.env` |
| `nova setup` stops partway | Network dropped | Run it again; it resumes and skips finished files |
| `check_config.py` says a model is INCOMPLETE | Interrupted download | Delete that one file in `~/.nova/models/`, then `nova setup` |
| `getaddrinfo failed` or DNS errors in the log | No internet | Gemini and Groq need internet. Offline mode doesn't |
| `nova: command not found` after install | uv's tool folder isn't on PATH | Run `uv tool update-shell`, then open a new terminal |

If nothing matches, show the user the relevant log lines. Remove anything that looks like a key first: keys start with `AIza` or `gsk_`.
