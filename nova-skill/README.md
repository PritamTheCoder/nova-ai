# NOVA on Agensi

This folder holds the Agensi skill and the creator-side material for publishing it.

```
nova-skill/
├── README.md              ← this file (creator only, not uploaded)
├── LISTING.md             ← text for every field of the Agensi submit form
└── nova-voice-assistant/  ← THE SKILL: only this folder is zipped and uploaded
    ├── SKILL.md           ← frontmatter (name, description, summary, version, tags, keywords, use_cases)
    ├── references/        ← requirements, install, configuration, customization, troubleshooting, security
    ├── scripts/           ← preflight.py, check_config.py, check_server.py (standard library only)
    └── templates/.env.example
```

## Build the upload

```
make skill      # checks Agensi's rules, then writes dist/nova-voice-assistant-<version>.zip
```

Upload that ZIP on the Agensi submit page, then fill the form from `LISTING.md`.

## Agensi rules the checker enforces

`scripts/check_skill.py` runs on every `make check`, locally and in CI. It enforces:

- **SKILL.md frontmatter:**
  - `name` is lowercase with hyphens and equals the folder name.
  - `description` is 1–3 sentences.
  - `summary` is 300 characters or fewer.
  - `version` is X.Y.Z.
- **Files:**
  - Text files only. Binaries (`.bin`, `.so`, `.exe`, …) are refused, and images would not reach buyers.
  - At most 1,000 files, at most 200 text files besides SKILL.md, at most 6 million characters, and a ZIP of 50 MB or less.
- **Scripts.** Agensi runs each script alone from a temp file, so each one:
  - uses the standard library only;
  - imports nothing from its siblings;
  - is 20 KB or smaller;
  - never both reads files and uses the network.
- **Dangerous patterns** (these fail the scan):
  - piping a download into a shell;
  - `os.system`, `shell=True` or `chmod 777`;
  - `eval` or `exec`;
  - anything that looks like an API key.
- **Versions:** the frontmatter `version` and every `nova-avatar==` pin must equal `pyproject.toml`'s version.

## Release standard

There is one version, in `pyproject.toml`. NOVA, the skill and the install pins move together.

1. `make version V=1.0.0`: sets pyproject, the skill's `version`, every `nova-avatar==` pin, and runs `uv lock`.
2. Add a `## 1.0.0` section to `CHANGELOG.md`.
3. `make check`, then commit.
4. `git tag v1.0.0 && git push origin main v1.0.0`.
5. The **release** workflow (`.github/workflows/release.yml`):
   1. checks that the tag, pyproject and changelog agree;
   2. runs `make check`;
   3. builds the skill ZIP;
   4. creates the GitHub release with the changelog section as notes.

   Between building the ZIP and creating the release, it also builds `nova-avatar`, checks that the installed `nova version` equals the tag, and publishes it to PyPI.
6. Run `make skill` locally and upload the new ZIP to Agensi as an update to the existing listing.

CI never attaches the skill ZIP to the public GitHub release: buyers would get the paid skill for free.

## Publishing to PyPI (one-time setup)

The release workflow publishes with PyPI **trusted publishing**, so no token is stored anywhere. Before the first tag:

1. Sign in at pypi.org and open *Your projects → Publishing → Add a new pending publisher*.
2. Fill in:

   | Field | Value |
   |---|---|
   | PyPI project | `nova-avatar` |
   | Owner | `PritamTheCoder` |
   | Repository | `nova-ai` |
   | Workflow | `release.yml` |
   | Environment | `pypi` |

3. In GitHub, *Settings → Environments → New environment*, name it `pypi`. Optionally require your approval, so each publish waits for a click.

Until this is done, a tagged release stops at the publish step, and no GitHub release is created. That is deliberate: the skill must never point at a version PyPI doesn't have.
