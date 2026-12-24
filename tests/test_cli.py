"""The `nova` command and `nova knowledge build`: setup, the background server, documents."""

import json
import socket
import stat
import sys
from pathlib import Path

import pytest

from nova_avatar import cli
from nova_avatar.documents import build, split_passages
from nova_avatar.memory.knowledge import KnowledgeBase

SKILL_TEMPLATE = (
    Path(__file__).parent.parent
    / "nova-skill"
    / "nova-voice-assistant"
    / "templates"
    / ".env.example"
)


@pytest.fixture
def home(tmp_path: Path) -> Path:
    return tmp_path / "nova-home"


def test_setup_makes_a_home_and_never_overwrites(home: Path) -> None:
    fetched: list[bool] = []
    cli.setup(home, offline=True, fetch=fetched.append)
    assert fetched == [True]
    env = home / ".env"
    assert stat.S_IMODE(env.stat().st_mode) == 0o600  # keys: this user only
    assert "GEMINI_API_KEY=" in env.read_text(encoding="utf-8")
    assert (home / "persona.md").exists()
    assert (home / "knowledge" / "documents").is_dir()

    env.write_text("GEMINI_API_KEY=mine\n", encoding="utf-8")
    (home / "persona.md").write_text("my persona", encoding="utf-8")
    cli.setup(home, offline=False, fetch=fetched.append)
    assert env.read_text(encoding="utf-8") == "GEMINI_API_KEY=mine\n"
    assert (home / "persona.md").read_text(encoding="utf-8") == "my persona"
    assert fetched == [True, False]


def test_the_downloads_land_in_the_home_folder(home: Path) -> None:
    def fetch(offline: bool) -> None:
        Path("models").mkdir()
        (Path("models") / "marker").write_text("x", encoding="utf-8")

    cli.setup(home, offline=False, fetch=fetch)
    assert (home / "models" / "marker").exists()


def test_the_shipped_defaults_are_generic_and_load() -> None:
    persona = (cli.DEFAULTS / "persona.md").read_text(encoding="utf-8")
    for event_specific in ("Malpi", "presentation briefing", "MGT 322", "students"):
        assert event_specific not in persona
    knowledge = KnowledgeBase.load(cli.DEFAULTS / "knowledge")
    assert knowledge.concepts == () and knowledge.passages == ()


@pytest.mark.skipif(not SKILL_TEMPLATE.is_file(), reason="the Agensi skill is private")
def test_the_packaged_env_template_matches_the_skills() -> None:
    packaged = (cli.DEFAULTS / "env.example").read_text(encoding="utf-8")
    assert packaged == SKILL_TEMPLATE.read_text(encoding="utf-8")


def test_modes_map_to_the_server_settings(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOVA_DEFAULT_MODE", raising=False)
    environment = cli._environment  # pyright: ignore[reportPrivateUsage]
    env = environment(home, "offline", 9000)
    assert (env["NOVA_DEFAULT_MODE"], env["NOVA_PORT"]) == ("pipeline", "9000")
    assert env["NOVA_PERSONA_PATH"] == "persona.md"
    assert env["NOVA_HOME"] == str(home)
    assert "NOVA_DEFAULT_MODE" not in environment(home, None, None)  # .env decides


def test_start_needs_setup_first(home: Path) -> None:
    with pytest.raises(SystemExit, match="nova setup"):
        cli.start(home, None, 8765, open_browser=False)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


FAKE_SERVER = """
import json, os
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"capabilities": {"realtime": True}, "default_mode":
                           os.environ.get("NOVA_DEFAULT_MODE", "?")}).encode()
        self.send_response(200); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", int(os.environ["NOVA_PORT"])), H).serve_forever()
"""


def test_start_status_stop_a_background_server(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.setup(home, offline=False, fetch=lambda offline: None)
    port = free_port()
    command = (sys.executable, "-c", FAKE_SERVER)
    state = cli.start(home, "groq", port, open_browser=False, command=command)
    try:
        assert cli.read_state(home) == state
        report = cli.health(port)
        assert report is not None and report["default_mode"] == "groq"
        assert cli.status(home)
        again = cli.start(home, "groq", port, open_browser=False, command=command)
        assert again == state  # already running: not started twice
    finally:
        assert cli.stop(home)
    assert cli.read_state(home) is None
    assert not cli.status(home)
    assert "Stopped NOVA" in capsys.readouterr().out


def test_a_server_that_dies_is_reported(home: Path) -> None:
    cli.setup(home, offline=False, fetch=lambda offline: None)
    with pytest.raises(SystemExit, match="NOVA exited"):
        cli.start(
            home, None, free_port(), open_browser=False, command=(sys.executable, "-c", "1/0")
        )
    assert cli.read_state(home) is None
    assert "ZeroDivisionError" in (home / cli.LOG_FILE).read_text(encoding="utf-8")


def test_long_paragraphs_split_at_sentences() -> None:
    text = "Short intro.\n\n" + " ".join(f"Sentence number {n} is here." for n in range(80))
    passages = split_passages(text, limit=200)
    assert all(len(passage) <= 200 for passage in passages)
    assert passages[0].startswith("Short intro.")
    assert "Sentence number 79 is here." in passages[-1]


def test_knowledge_build_makes_searchable_cited_passages(home: Path) -> None:
    documents = home / "knowledge" / "documents"
    documents.mkdir(parents=True)
    (documents / "faq.md").write_text(
        "# Office FAQ\n\nThe lobby opens at eight in the morning.\n\nParking is behind the "
        "building.",
        encoding="utf-8",
    )
    (documents / "nepali.txt").write_text("काठमाडौं कार्यालय बिहान दस बजे खुल्छ।", encoding="utf-8")
    (documents / "image.png").write_bytes(b"\x89PNG")  # ignored: not a document
    report = build(home / "knowledge")
    assert (report.documents, report.skipped) == (2, ())
    knowledge = KnowledgeBase.load(home / "knowledge")
    result = knowledge.search("when does the lobby open")
    assert any("eight in the morning" in passage.text for passage in result.passages)
    sources = json.loads((home / "knowledge" / "sources.json").read_text(encoding="utf-8"))
    assert [source["citation"] for source in sources] == ["faq.md", "nepali.txt"]


def test_knowledge_build_keeps_hand_made_concepts(home: Path) -> None:
    knowledge = home / "knowledge"
    knowledge.mkdir(parents=True)
    concepts = '[{"id": "x", "name": "X", "summary": "s"}]'
    (knowledge / "concepts.json").write_text(concepts, encoding="utf-8")
    report = build(knowledge)
    assert report.documents == 0
    assert (knowledge / "concepts.json").read_text(encoding="utf-8") == concepts
    assert (knowledge / "relationships.json").read_text(encoding="utf-8").strip() == "[]"
