# Install, update, remove

Always explain a command before running it, and ask before large downloads or deletions.

## Install

```
uv tool install nova-avatar==0.1.0            # Gemini and Groq modes, any Mac or Linux
uv tool install "nova-avatar[local]==0.1.0"   # adds offline mode (Apple Silicon only)
nova setup                                    # creates ~/.nova and downloads the voices (~260 MB)
nova setup --offline                          # also Whisper and Qwen (~3.6 GB), Apple Silicon only
```

- `uv tool install` puts NOVA in its own isolated environment and adds the `nova` command. Nothing else on the system changes.
- `nova setup` is safe to run again. It skips what is already downloaded and never overwrites an existing `.env` or `persona.md`.

Models come from their official pages (Kokoro from its v1.0 release; the others from Hugging Face, pinned to tested revisions):

| Model | Purpose | Licence |
|---|---|---|
| Kokoro v1.0 | English voice | Apache-2.0 |
| Piper `ne_NP` google | Nepali voice | MIT code; CC BY-SA 4.0 data |
| Piper `ne_NP` chitwan | Nepali voice | MIT code; CC0 data |
| Whisper large-v3-turbo | Offline hearing | MIT |
| Qwen3.5-4B, MLX 4-bit | Offline brain and camera | See its model card |

## What lives where

| Path | Contents | Removed by uninstall? |
|---|---|---|
| `~/.nova/.env` | The user's API keys and settings | No, ask first |
| `~/.nova/persona.md` | Who NOVA is | No, ask first |
| `~/.nova/knowledge/` | The user's documents and the built index | No, ask first |
| `~/.nova/models/` | Downloaded models (0.3–4 GB) | No; safe to delete, `nova setup` downloads them again |
| `~/.nova/data/` | Conversation history (SQLite) and logs | No, ask first |
| uv's tool folder | The NOVA program | Yes |

## Start and stop

```
nova start [--mode gemini|groq|offline] [--port 8765]   # background; opens the browser when healthy
nova status                                             # running? which modes?
nova logs                                               # follow the log
nova stop
nova restart
nova run                                                # foreground, Ctrl+C to stop
```

## Update

```
nova stop
uv tool install --force nova-avatar==<version>
nova setup          # fetches any new models for that version
nova start
```

## Remove

```
nova stop
uv tool uninstall nova-avatar
```

Then **ask** whether to delete `~/.nova`. It holds keys, persona, knowledge and history. If the user says yes, delete exactly that folder and nothing else.
