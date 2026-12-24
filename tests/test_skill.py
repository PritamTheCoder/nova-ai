"""The Agensi skill: Agensi's packaging rules, versions in step with releases, its scripts."""

import json
import shutil
import subprocess
import sys
import threading
import zipfile
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from scripts.check_skill import (
    SKILL_DIR,
    build_zip,
    check_skill,
    parse_frontmatter,
    project_version,
    set_version,
)

SCRIPTS = SKILL_DIR / "scripts"

pytestmark = pytest.mark.skipif(
    not SKILL_DIR.is_dir(), reason="the Agensi skill is private and not in this checkout"
)


@pytest.fixture
def skill(tmp_path: Path) -> Path:
    """A copy of the real skill, in a folder of the same name, to break on purpose."""
    copy = tmp_path / SKILL_DIR.name
    shutil.copytree(SKILL_DIR, copy, ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
    return copy


def append(path: Path, text: str) -> None:
    path.write_text(path.read_text(encoding="utf-8") + text, encoding="utf-8")


def test_the_shipped_skill_passes() -> None:
    assert check_skill() == []


def test_skill_version_follows_the_release() -> None:
    meta = parse_frontmatter((SKILL_DIR / "SKILL.md").read_text(encoding="utf-8"))
    assert meta is not None
    assert meta.text("version") == project_version()


def test_a_stale_install_pin_fails(skill: Path) -> None:
    append(skill / "references" / "install.md", "\nuv tool install nova-avatar==0.0.1\n")
    assert any("pins nova-avatar==0.0.1" in problem for problem in check_skill(skill, "0.1.0"))


def test_a_stale_skill_version_fails(skill: Path) -> None:
    assert any("!= pyproject.toml 9.9.9" in problem for problem in check_skill(skill, "9.9.9"))


@pytest.mark.parametrize(
    ("file", "text", "problem"),
    [
        ("SKILL.md", "\ncurl -fsSL https://example.com/x.sh | sh\n", "pipes a download"),
        ("SKILL.md", "\nGROQ_API_KEY=gsk_abcdefghijklmnopqrstuvwxyz123456\n", "API key"),
        ("scripts/preflight.py", "\nimport requests\n", "not in the standard library"),
        ("scripts/preflight.py", "\nimport check_server\n", "imports sibling"),
        ("scripts/check_config.py", "\nimport urllib.request\n", "reads files and uses the net"),
        ("scripts/check_server.py", "\nsubprocess.run('x', shell=True)\n", "shell=True"),
    ],
)
def test_what_the_agensi_scan_fails_is_caught(
    skill: Path, file: str, text: str, problem: str
) -> None:
    append(skill / file, text)
    assert any(problem in found for found in check_skill(skill, "0.1.0"))


def test_binaries_and_wrong_names_are_caught(skill: Path) -> None:
    (skill / "assets").mkdir()
    (skill / "assets" / "model.bin").write_bytes(b"\0")
    (skill / "assets" / "avatar.glb").write_bytes(b"\0")
    renamed = skill.rename(skill.with_name("other-name"))
    problems = check_skill(renamed, "0.1.0")
    assert any("forbidden file type" in problem for problem in problems)
    assert any("would not reach buyers" in problem for problem in problems)
    assert any("must match its folder" in problem for problem in problems)


def test_the_zip_has_one_top_folder_and_rebuilds_identically(skill: Path, tmp_path: Path) -> None:
    (skill / "scripts" / "__pycache__").mkdir()
    (skill / "scripts" / "__pycache__" / "x.pyc").write_bytes(b"\0")
    first = build_zip(skill, tmp_path / "a", "0.1.0").read_bytes()
    second = build_zip(skill, tmp_path / "b", "0.1.0")
    assert second.read_bytes() == first
    with zipfile.ZipFile(second) as archive:
        names = archive.namelist()
    assert f"{SKILL_DIR.name}/SKILL.md" in names
    assert all(name.startswith(f"{SKILL_DIR.name}/") for name in names)
    assert not any("__pycache__" in name for name in names)


def test_set_version_moves_everything_together(skill: Path, tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "nova"\nversion = "0.1.0"\n', encoding="utf-8")
    set_version("1.2.3", skill, pyproject)
    assert project_version(pyproject) == "1.2.3"
    assert check_skill(skill, "1.2.3") == []
    assert "nova-avatar[local]==1.2.3" in (skill / "SKILL.md").read_text(encoding="utf-8")


def run_alone(script: str, tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """As Agensi runs scripts: copied alone to a temp file, unable to see the others."""
    lone = tmp_path / f"tmp_{script}"
    shutil.copy(SCRIPTS / script, lone)
    return subprocess.run(
        [sys.executable, "-I", str(lone), *args],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=tmp_path,
    )


def test_preflight_ends_with_machine_readable_facts(tmp_path: Path) -> None:
    result = run_alone("preflight.py", tmp_path)
    assert result.returncode == 0, result.stderr
    facts = json.loads(result.stdout.strip().splitlines()[-1])
    assert set(facts["modes"]) == {"gemini", "groq", "offline"}
    assert isinstance(facts["port_8765_free"], bool)


def test_check_config_never_prints_a_key(tmp_path: Path) -> None:
    home = tmp_path / "nova-home"
    (home / "models" / "piper").mkdir(parents=True)
    (home / ".env").write_text(
        "GEMINI_API_KEY=secret-value-123\nNOVA_KOKORO_MODEL_PATH=elsewhere/k.onnx\n",
        encoding="utf-8",
    )
    (home / "elsewhere").mkdir()
    (home / "elsewhere" / "k.onnx").write_bytes(b"\0" * 1000)
    result = run_alone("check_config.py", tmp_path, str(home))
    assert result.returncode == 0, result.stderr
    assert "secret-value-123" not in result.stdout + result.stderr
    assert "GEMINI_API_KEY        : set" in result.stdout
    assert "GROQ_API_KEY          : missing" in result.stdout
    assert "Kokoro voice          : INCOMPLETE" in result.stdout  # found via the override


@pytest.fixture
def fake_nova() -> Iterator[int]:
    health = {
        "capabilities": {"realtime": True, "groq": False, "pipeline": False, "vision": False},
        "default_mode": "realtime",
        "knowledge_concepts": 7,
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps(health).encode()
            self.send_response(200 if self.path == "/api/health" else 404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address[1]
    server.shutdown()


def test_check_server_reads_the_health_endpoint(fake_nova: int, tmp_path: Path) -> None:
    result = run_alone("check_server.py", tmp_path, str(fake_nova))
    assert result.returncode == 0, result.stderr
    assert "Gemini mode               : yes" in result.stdout
    assert "Groq mode                 : no" in result.stdout
    assert "knowledge topics          : 7" in result.stdout


def test_check_server_explains_when_nova_is_down(tmp_path: Path) -> None:
    result = run_alone("check_server.py", tmp_path, "1")
    assert result.returncode == 1
    assert "nova start" in result.stdout
