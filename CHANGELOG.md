# Changelog

Each release has a `## X.Y.Z` section. The release workflow refuses a tag without one, and uses the section as the GitHub release notes. The version comes from `pyproject.toml`: run `make version V=X.Y.Z`.

## 0.1.0

First public release, and the first on PyPI as `nova-avatar`.

- NOVA: a real-time talking AI colleague with a 3D avatar.
- Three modes: Gemini Live, Groq, and offline on Apple Silicon.
- Camera vision in Groq and offline modes.
- CI runs `make check` on every push and pull request.
- NOVA speaks Nepali:
  - Piper Nepali voices for Nepali sentences; Kokoro for English.
  - Whisper listens for Nepali in Groq and offline modes.
  - The persona replies in the user's language.
- Nepali numbers are read in Nepali, including thousands and lakh separators and decimals.
- NOVA is a Python package, `nova-avatar`, with a `nova` command:
  - `setup`, `start`, `stop`, `restart`, `status`, `logs`, `run`, `knowledge build`.
  - Everything the user owns lives in `~/.nova` (or `NOVA_HOME`).
  - The code moved from `backend/` to `nova_avatar/`.
- `nova knowledge build` turns any PDF, Markdown or text files into searchable, cited knowledge. The health check reports `knowledge_passages`.
- The packaged defaults are generic: a neutral persona and empty knowledge. The event's persona and briefing stay in the repository only.
- The Whisper download is pinned to a tested revision.
- The built-in instructions are generic: NOVA talks about "your knowledge documents"; teaching rules appear only when course notes are loaded.
- Camera: the page waits for the first frame instead of sending none, notices when the camera stops, and says when the browser blocks it. NOVA tells "camera off" apart from "on but no picture", and the log records the reason.
- The third-party notices list the licences of every model NOVA downloads.
- Offline mode keeps everything on the computer: camera vision is local only, and a failure stops instead of switching to Groq or Gemini.
- Groq and offline modes no longer read out context the model repeats, such as a `<knowledge>` block.
- The conversation socket admits only NOVA's own page. Other websites open in the browser can no longer connect to it. `NOVA_ALLOWED_HOSTS` adds extra host names.
- Release workflow: a tag must match `pyproject.toml` and have a changelog section. It runs every check, builds and smoke-tests the package, publishes it to PyPI and creates the GitHub release. CI builds the package on every push.
