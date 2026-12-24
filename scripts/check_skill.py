"""Check the Agensi skill against Agensi's published rules, keep its version in step, build its ZIP.

    uv run python -m scripts.check_skill                  # check only (part of `make check`)
    uv run python -m scripts.check_skill --build          # check, then build dist/<name>-<ver>.zip
    uv run python -m scripts.check_skill --set-version X  # set X in pyproject.toml and the skill

pyproject.toml's version is the one source of truth: the skill's frontmatter `version` and every
pinned `nova-avatar==` install command must match it, so a release can't ship a stale skill.
Rules from agensi.io/docs (packaging, what-you-can-sell, submit-on-the-website), December 2026.
"""

import argparse
import ast
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parent.parent
# Private: git-ignored, kept only on the maintainer's machine. Without it, only the release
# version is checked, so CI and other clones still pass.
SKILL_DIR: Final = ROOT / "nova-skill" / "nova-voice-assistant"
PYPROJECT: Final = ROOT / "pyproject.toml"
DIST: Final = ROOT / "dist"
PACKAGE: Final = "nova-avatar"  # the PyPI name the skill installs

MAX_ZIP_BYTES: Final = 50 * 1024 * 1024
MAX_FILES: Final = 1000
MAX_OTHER_TEXT_FILES: Final = 200  # what reaches the buyer besides SKILL.md files
MAX_CHARS: Final = 6_000_000
MAX_SCRIPT_BYTES: Final = 20 * 1024
MAX_SUMMARY: Final = 300
TEXT_SUFFIXES: Final = frozenset({".md", ".py", ".txt", ".json", ".yaml", ".yml", ".toml", ".sh"})
TEXT_NAMES: Final = frozenset({".env.example"})
FORBIDDEN_SUFFIXES: Final = frozenset(
    {".exe", ".dll", ".so", ".dylib", ".bin", ".app", ".dmg", ".msi", ".deb", ".rpm", ".wasm"}
    | {".class", ".jar", ".war"}
)
SKIPPED: Final = frozenset({".DS_Store", "__pycache__", ".git", "__MACOSX"})
NAME_RULE: Final = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
VERSION_RULE: Final = re.compile(r"^\d+\.\d+\.\d+$")
PIN: Final = re.compile(rf"{re.escape(PACKAGE)}(?:\[[a-z,]+\])?==([0-9A-Za-z.\-]+)")
# The scan fails these outright (agensi.io/docs/review-and-approval).
DANGEROUS: Final = (
    (re.compile(r"\|\s*(?:sudo\s+)?(?:ba|z)?sh\b"), "pipes a download into a shell"),
    (re.compile(r"\bos\.system\s*\("), "uses os.system"),
    (re.compile(r"shell\s*=\s*True"), "uses shell=True"),
    (re.compile(r"chmod\s+777"), "uses chmod 777"),
    (re.compile(r"\b(?:eval|exec)\s*\("), "uses eval/exec"),
)
SECRETS: Final = (
    re.compile(r"AIza[0-9A-Za-z_\-]{35}"),
    re.compile(r"gsk_[0-9A-Za-z]{20,}"),
    re.compile(r"sk-[0-9A-Za-z]{32,}"),
)
NETWORK_MODULES: Final = frozenset({"socket", "urllib", "http", "ssl", "ftplib", "smtplib"})


@dataclass(frozen=True, slots=True)
class Frontmatter:
    fields: dict[str, str | list[str]]

    def text(self, key: str) -> str:
        value = self.fields.get(key, "")
        return value if isinstance(value, str) else ""


def project_version(pyproject: Path = PYPROJECT) -> str:
    match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"))
    if match is None:
        raise SystemExit("pyproject.toml has no version")
    return match.group(1)


def parse_frontmatter(text: str) -> Frontmatter | None:
    """The YAML subset SKILL.md uses: `key: value`, `key: [a, b]` and `key:` + `  - item`."""
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---", 4)
    if end < 0:
        return None
    fields: dict[str, str | list[str]] = {}
    current: list[str] | None = None
    for line in text[4:end].splitlines():
        if not line.strip():
            continue
        item = re.match(r"^\s+-\s+(.*)$", line)
        if item and current is not None:
            current.append(item.group(1).strip())
            continue
        key, _, value = line.partition(":")
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            fields[key.strip()] = [part.strip() for part in value[1:-1].split(",") if part.strip()]
            current = None
        elif value:
            fields[key.strip()] = value.strip("'\"")
            current = None
        else:
            current = []
            fields[key.strip()] = current
    return Frontmatter(fields)


def package_files(skill_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in skill_dir.rglob("*")
        if path.is_file() and not any(part in SKIPPED for part in path.parts)
    )


def is_text(path: Path) -> bool:
    return path.suffix in TEXT_SUFFIXES or path.name in TEXT_NAMES


def check_script(path: Path, siblings: set[str]) -> list[str]:
    """Each script runs alone from a temp file: standard library only, small, no sibling imports."""
    problems: list[str] = []
    source = path.read_text(encoding="utf-8")
    if len(source.encode()) > MAX_SCRIPT_BYTES:
        problems.append(f"{path.name}: over {MAX_SCRIPT_BYTES // 1024} KB")
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [f"{path.name}: does not parse ({error})"]
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            problems.append(f"{path.name}: relative import (scripts can't see each other)")
    for module in sorted(imported):
        if module in siblings:
            problems.append(f"{path.name}: imports sibling {module} (scripts run alone)")
        elif module not in sys.stdlib_module_names:
            problems.append(f"{path.name}: imports {module}, not in the standard library")
    reads_files = any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open"
        for node in ast.walk(tree)
    )
    if reads_files and imported & NETWORK_MODULES:
        problems.append(f"{path.name}: reads files and uses the network (fails the scan)")
    return problems


def check_skill(skill_dir: Path = SKILL_DIR, version: str | None = None) -> list[str]:
    version = version or project_version()
    problems: list[str] = []
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        return [f"{skill_md} is missing"]
    meta = parse_frontmatter(skill_md.read_text(encoding="utf-8"))
    if meta is None:
        return ["SKILL.md has no frontmatter between --- lines"]
    name = meta.text("name")
    if not NAME_RULE.match(name):
        problems.append(f"name {name!r}: lowercase letters, numbers and hyphens only")
    if name != skill_dir.name:
        problems.append(f"name {name!r} must match its folder {skill_dir.name!r}")
    description = meta.text("description")
    if not description:
        problems.append("description is missing")
    elif len(re.findall(r"[.!?](?:\s|$)", description)) > 3:
        problems.append("description: one to three sentences")
    if len(meta.text("summary")) > MAX_SUMMARY:
        problems.append(f"summary: over {MAX_SUMMARY} characters")
    skill_version = meta.text("version")
    if not VERSION_RULE.match(skill_version):
        problems.append(f"version {skill_version!r} is not X.Y.Z")
    elif skill_version != version:
        problems.append(f"SKILL.md version {skill_version} != pyproject.toml {version}")

    files = package_files(skill_dir)
    if len(files) > MAX_FILES:
        problems.append(f"{len(files)} files: over {MAX_FILES}")
    others = [path for path in files if path.name != "SKILL.md" and is_text(path)]
    if len(others) > MAX_OTHER_TEXT_FILES:
        problems.append(
            f"{len(others)} text files besides SKILL.md: buyers get {MAX_OTHER_TEXT_FILES}"
        )
    characters = 0
    scripts = {path.stem for path in files if path.suffix == ".py"}
    for path in files:
        relative = path.relative_to(skill_dir)
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            problems.append(f"{relative}: forbidden file type")
            continue
        if not is_text(path):
            problems.append(f"{relative}: not a text file, so it would not reach buyers")
            continue
        text = path.read_text(encoding="utf-8")
        characters += len(text)
        for pattern, why in DANGEROUS:
            if pattern.search(text):
                problems.append(f"{relative}: {why}")
        if any(secret.search(text) for secret in SECRETS):
            problems.append(f"{relative}: contains what looks like an API key")
        for pinned in PIN.findall(text):
            if pinned != version:
                problems.append(f"{relative}: pins {PACKAGE}=={pinned}, release is {version}")
        if path.suffix == ".py":
            problems.extend(check_script(path, scripts - {path.stem}))
    if characters > MAX_CHARS:
        problems.append(f"{characters} characters: buyers get {MAX_CHARS}")
    return problems


def build_zip(skill_dir: Path = SKILL_DIR, dist: Path = DIST, version: str | None = None) -> Path:
    """One top folder around everything (allowed), fixed timestamps so rebuilds are identical."""
    version = version or project_version()
    dist.mkdir(exist_ok=True)
    target = dist / f"{skill_dir.name}-{version}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in package_files(skill_dir):
            arcname = f"{skill_dir.name}/{path.relative_to(skill_dir).as_posix()}"
            info = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    if target.stat().st_size > MAX_ZIP_BYTES:
        raise SystemExit(f"{target} is over 50 MB")
    return target


def set_version(new: str, skill_dir: Path = SKILL_DIR, pyproject: Path = PYPROJECT) -> None:
    if not VERSION_RULE.match(new):
        raise SystemExit(f"{new!r} is not X.Y.Z")
    text = pyproject.read_text(encoding="utf-8")
    pyproject.write_text(
        re.sub(r'(?m)^version\s*=\s*"[^"]+"', f'version = "{new}"', text, count=1), encoding="utf-8"
    )
    for path in package_files(skill_dir) if skill_dir.is_dir() else ():
        if not is_text(path):
            continue
        text = path.read_text(encoding="utf-8")
        updated = PIN.sub(lambda match: match.group(0).rsplit("==", 1)[0] + f"=={new}", text)
        if path.name == "SKILL.md":
            updated = re.sub(r"(?m)^version:.*$", f"version: {new}", updated, count=1)
        if updated != text:
            path.write_text(updated, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check and build the Agensi skill.")
    parser.add_argument("--build", action="store_true", help="write dist/<name>-<version>.zip")
    parser.add_argument("--set-version", metavar="X.Y.Z", help="bump pyproject and the skill")
    args = parser.parse_args()
    if args.set_version:
        set_version(args.set_version)
        print(f"version set to {args.set_version}: run `uv lock`, update CHANGELOG, then check")
    if not SKILL_DIR.is_dir():
        if args.build:
            raise SystemExit(f"no skill to build: {SKILL_DIR.relative_to(ROOT)} is not here")
        print(f"Agensi skill not present (private); release version {project_version()}")
        return
    problems = check_skill()
    if problems:
        print("Agensi skill check failed:")
        for problem in problems:
            print(f"  - {problem}")
        raise SystemExit(1)
    print(f"Agensi skill ok: {SKILL_DIR.name} {project_version()}")
    if args.build:
        target = build_zip()
        print(f"built {target.relative_to(ROOT)} ({target.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
