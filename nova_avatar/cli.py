"""The `nova` command: set up, run and manage NOVA from its home folder (default ~/.nova).

NOVA's settings use paths relative to where it runs (.env, models/, data/, knowledge/), so the
command simply runs NOVA inside its home folder: everything the user owns lives there, and the
installed program stays untouched. Set NOVA_HOME to use another folder.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Final

DEFAULTS: Final = Path(__file__).resolve().parent / "defaults"
MODES: Final = {"gemini": "realtime", "groq": "groq", "offline": "pipeline"}
DEFAULT_PORT: Final = 8765
STATE_FILE: Final = Path("data") / "nova.json"  # pid, mode and port of the background server
LOG_FILE: Final = Path("data") / "nova.log"
START_TIMEOUT_S: Final = 120.0  # offline mode loads ~4 GB of models before it answers
STOP_TIMEOUT_S: Final = 10.0
_KNOWLEDGE_FILES: Final = ("sources.json", "concepts.json", "relationships.json", "chunks.json")

type Fetch = Callable[[bool], None]  # downloads the models into ./models; True: offline too


def nova_home() -> Path:
    return Path(os.environ.get("NOVA_HOME") or "~/.nova").expanduser().resolve()


@dataclass(frozen=True, slots=True)
class ServerState:
    pid: int
    mode: str
    port: int


def _default_fetch(offline: bool) -> None:
    from nova_avatar.models import fetch

    fetch(offline)


def setup(home: Path, offline: bool, fetch: Fetch = _default_fetch) -> None:
    """Create the home folder and download the models. Safe to re-run; never overwrites."""
    for folder in (home, home / "data", home / "knowledge" / "documents"):
        folder.mkdir(parents=True, exist_ok=True)
    env = home / ".env"
    if env.exists():
        print(f"  have {env} (left unchanged)")
    else:
        shutil.copyfile(DEFAULTS / "env.example", env)
        print(f"  made {env}: put your API keys there")
    env.chmod(0o600)  # API keys: readable by this user only
    persona = home / "persona.md"
    if not persona.exists():
        shutil.copyfile(DEFAULTS / "persona.md", persona)
        print(f"  made {persona}: who NOVA is; edit it to make NOVA yours")
    for name in _KNOWLEDGE_FILES:
        target = home / "knowledge" / name
        if not target.exists():
            shutil.copyfile(DEFAULTS / "knowledge" / name, target)
    previous = Path.cwd()
    os.chdir(home)  # the downloader writes into ./models
    try:
        fetch(offline)
    finally:
        os.chdir(previous)
    print(f"\nNOVA is set up in {home}. Add a key to {env}, then: nova start")


def _environment(home: Path, mode: str | None, port: int | None) -> dict[str, str]:
    env = dict(os.environ, NOVA_HOME=str(home))
    env.setdefault("NOVA_PERSONA_PATH", "persona.md")
    if mode is not None:
        env["NOVA_DEFAULT_MODE"] = MODES[mode]
    if port is not None:
        env["NOVA_PORT"] = str(port)
    return env


def run(home: Path, mode: str | None, port: int | None) -> None:
    """Serve NOVA in the foreground until Ctrl+C."""
    if not (home / ".env").exists():
        raise SystemExit(f"{home} is not set up yet: run `nova setup` first")
    os.chdir(home)
    os.environ.update(_environment(home, mode, port))
    import uvicorn

    from nova_avatar.application import configure_logging, create_app
    from nova_avatar.config import load_settings

    settings = load_settings()
    configure_logging()
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_config=None)


def read_state(home: Path) -> ServerState | None:
    """The background server, if its recorded process is still alive."""
    try:
        raw = json.loads((home / STATE_FILE).read_text(encoding="utf-8"))
        state = ServerState(int(raw["pid"]), str(raw["mode"]), int(raw["port"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    try:
        os.kill(state.pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass  # alive, owned by someone else
    return state


def health(port: int, timeout: float = 2.0) -> dict[str, object] | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=timeout) as r:
            data: object = json.load(r)
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None  # pyright: ignore[reportUnknownVariableType]


def start(
    home: Path,
    mode: str | None,
    port: int,
    open_browser: bool = True,
    command: Sequence[str] | None = None,
) -> ServerState:
    """Start NOVA in the background, wait until it answers, then open the browser."""
    if not (home / ".env").exists():
        raise SystemExit(f"{home} is not set up yet: run `nova setup` first")
    running = read_state(home)
    if running is not None:
        print(
            f"NOVA is already running (pid {running.pid}, {running.mode} mode, port {running.port})"
        )
        return running
    if health(port) is not None:
        raise SystemExit(f"Port {port} is already in use: `nova start --port {port + 1}`")
    (home / "data").mkdir(exist_ok=True)
    argv = command or (sys.executable, "-m", "nova_avatar.cli", "run")
    with (home / LOG_FILE).open("ab") as log:
        process = subprocess.Popen(
            list(argv),
            cwd=home,
            env=_environment(home, mode, port),
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,  # keeps running after this terminal closes
        )
    state = ServerState(process.pid, mode or "default", port)
    (home / STATE_FILE).write_text(
        json.dumps({"pid": state.pid, "mode": state.mode, "port": port}), encoding="utf-8"
    )
    print(f"Starting NOVA in {state.mode} mode (pid {process.pid}); log: {home / LOG_FILE}")
    deadline = time.monotonic() + START_TIMEOUT_S
    while health(port) is None:
        if process.poll() is not None:
            (home / STATE_FILE).unlink(missing_ok=True)
            raise SystemExit(f"NOVA exited; see the end of {home / LOG_FILE}")
        if time.monotonic() > deadline:
            raise SystemExit(f"NOVA did not answer within {START_TIMEOUT_S:.0f} s; see the log")
        time.sleep(0.5)
    url = f"http://127.0.0.1:{port}"
    print(f"NOVA is ready at {url} (open it in Chrome or Brave)")
    if open_browser:
        open_in_browser(url)
    return state


def open_in_browser(url: str) -> None:
    if sys.platform == "darwin":
        for app in ("Google Chrome", "Brave Browser"):
            if Path(f"/Applications/{app}.app").is_dir():
                subprocess.run(["open", "-a", app, url], check=False)
                return
    webbrowser.open(url)


def stop(home: Path) -> bool:
    state = read_state(home)
    if state is None:
        (home / STATE_FILE).unlink(missing_ok=True)
        print("NOVA is not running")
        return False
    os.kill(state.pid, signal.SIGTERM)
    deadline = time.monotonic() + STOP_TIMEOUT_S
    while time.monotonic() < deadline:
        try:
            if os.waitpid(state.pid, os.WNOHANG)[0] == state.pid:
                break  # our own child (started by this same process) has exited
        except ChildProcessError:
            pass  # started by an earlier `nova start`: not ours to reap
        try:
            os.kill(state.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.25)
    else:
        raise SystemExit(f"NOVA (pid {state.pid}) did not stop within {STOP_TIMEOUT_S:.0f} s")
    (home / STATE_FILE).unlink(missing_ok=True)
    print(f"Stopped NOVA (pid {state.pid})")
    return True


def status(home: Path) -> bool:
    state = read_state(home)
    if state is None:
        print(f"NOVA is not running (home: {home})")
        return False
    report = health(state.port)
    print(f"NOVA is running: pid {state.pid}, {state.mode} mode, http://127.0.0.1:{state.port}")
    if report is None:
        print("  but it is not answering yet; see `nova logs`")
        return False
    capabilities = report.get("capabilities")
    if isinstance(capabilities, dict):
        for name, value in capabilities.items():  # pyright: ignore[reportUnknownVariableType]
            print(f"  {name}: {'yes' if value else 'no'}")
    return True


def logs(home: Path, follow: bool, lines: int = 50) -> None:
    path = home / LOG_FILE
    if not path.exists():
        print(f"No log yet at {path}")
        return
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle.readlines()[-lines:]:
            print(line, end="")
        while follow:
            line = handle.readline()
            if line:
                print(line, end="", flush=True)
            else:
                time.sleep(0.5)


def build_knowledge(home: Path) -> None:
    from nova_avatar.documents import build

    report = build(home / "knowledge")
    print(f"Knowledge: {report.passages} passages from {report.documents} documents")
    for problem in report.skipped:
        print(f"  skipped {problem}")
    if report.documents == 0:
        print(f"  put PDF, Markdown or text files in {home / 'knowledge' / 'documents'}")
    if read_state(home) is not None:
        print("Run `nova restart` so NOVA uses it.")


def version() -> str:
    try:
        return metadata.version("nova-avatar")
    except metadata.PackageNotFoundError:
        return "development"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nova", description="NOVA: a talking 3D voice assistant on your computer."
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    setup_parser = commands.add_parser("setup", help="create ~/.nova and download the voices")
    setup_parser.add_argument(
        "--offline", action="store_true", help="also Whisper and Qwen (~3.6 GB, Apple Silicon)"
    )
    for name, help_text in (
        ("start", "start in the background and open the browser"),
        ("restart", "stop, then start again"),
        ("run", "run in the foreground (Ctrl+C to stop)"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument(
            "--mode", choices=sorted(MODES), help="default: NOVA_DEFAULT_MODE in .env (gemini)"
        )
        sub.add_argument("--port", type=int, help=f"default {DEFAULT_PORT}")
        if name != "run":
            sub.add_argument("--no-browser", action="store_true", help="do not open a browser")
    commands.add_parser("stop", help="stop the background server")
    commands.add_parser("status", help="is it running, and which modes work")
    logs_parser = commands.add_parser("logs", help="show the server log")
    logs_parser.add_argument("-f", "--follow", action="store_true", help="keep following it")
    knowledge = commands.add_parser("knowledge", help="build knowledge from your documents")
    knowledge.add_argument("action", choices=["build"])
    commands.add_parser("home", help="print NOVA's home folder")
    commands.add_parser("version", help="print the installed version")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    home = nova_home()
    command: str = args.command
    if command == "setup":
        setup(home, args.offline)
    elif command == "run":
        run(home, args.mode, args.port)
    elif command in ("start", "restart"):
        previous = read_state(home)
        if command == "restart":
            stop(home)
        # No --mode: keep the running server's mode, else NOVA_DEFAULT_MODE from .env.
        kept = previous.mode if previous and previous.mode in MODES else None
        mode: str | None = args.mode or kept
        port = args.port or (previous.port if previous else DEFAULT_PORT)
        start(home, mode, port, open_browser=not args.no_browser)
    elif command == "stop":
        stop(home)
    elif command == "status":
        sys.exit(0 if status(home) else 1)
    elif command == "logs":
        logs(home, args.follow)
    elif command == "knowledge":
        build_knowledge(home)
    elif command == "home":
        print(home)
    elif command == "version":
        print(version())


if __name__ == "__main__":
    main()
