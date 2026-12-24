"""Turn the user's own documents into NOVA's searchable knowledge (`nova knowledge build`).

Reads every PDF, Markdown and text file in ``knowledge/documents/`` and writes the passages to
``knowledge/chunks.json`` and one source per document to ``knowledge/sources.json``: the files
the knowledge base searches while NOVA talks. Hand-made ``concepts.json`` and
``relationships.json`` are left alone (created empty when missing).
"""

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

DOCUMENT_SUFFIXES: Final = frozenset({".pdf", ".md", ".markdown", ".txt"})
MAX_PASSAGE_CHARS: Final = 900
_PARAGRAPH_BREAK: Final = re.compile(r"\n\s*\n")
_SENTENCE_END: Final = re.compile(r"(?<=[.!?।])\s+")
_SPACES: Final = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class BuildReport:
    documents: int
    passages: int
    skipped: tuple[str, ...]  # unreadable files, with the reason


def _pages(path: Path) -> Iterator[tuple[int, str]]:
    """(page number, text); Markdown and text files are one page."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader  # only needed when there is a PDF

        for number, page in enumerate(PdfReader(path).pages, start=1):
            yield number, page.extract_text() or ""
    else:
        yield 1, path.read_text(encoding="utf-8", errors="replace")


def split_passages(text: str, limit: int = MAX_PASSAGE_CHARS) -> list[str]:
    """Paragraphs merged up to ``limit`` characters; a longer paragraph splits at sentences."""
    pieces: list[str] = []
    for paragraph in _PARAGRAPH_BREAK.split(text):
        flat = _SPACES.sub(" ", paragraph).strip()
        if len(flat) <= limit:
            pieces.extend([flat] if flat else [])
            continue
        pieces.extend(sentence for sentence in _SENTENCE_END.split(flat) if sentence)
    passages: list[str] = []
    for piece in pieces:
        if passages and len(passages[-1]) + 1 + len(piece) <= limit:
            passages[-1] = f"{passages[-1]} {piece}"
        else:
            passages.append(piece[:limit] if len(piece) > limit else piece)
    return passages


def build(knowledge_dir: Path) -> BuildReport:
    documents_dir = knowledge_dir / "documents"
    documents_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(
        path
        for path in documents_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in DOCUMENT_SUFFIXES
    )
    sources: list[dict[str, object]] = []
    chunks: list[dict[str, object]] = []
    skipped: list[str] = []
    for path in files:
        source_id = f"doc{len(sources) + 1}"
        try:
            found: list[dict[str, object]] = [
                {"page": page, "text": passage, "source_ids": [source_id]}
                for page, text in _pages(path)
                for passage in split_passages(text)
            ]
        except Exception as error:  # a broken file must not stop the others
            skipped.append(f"{path.name}: {error}")
            continue
        if not found:
            skipped.append(f"{path.name}: no text found (a scanned PDF needs OCR first)")
            continue
        name = path.relative_to(documents_dir).as_posix()
        sources.append({"id": source_id, "citation": name, "url": None})
        chunks.extend(found)
    _write(knowledge_dir / "sources.json", sources)
    _write(knowledge_dir / "chunks.json", chunks)
    for name in ("concepts.json", "relationships.json"):
        if not (knowledge_dir / name).exists():
            _write(knowledge_dir / name, [])
    return BuildReport(len(sources), len(chunks), tuple(skipped))


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
