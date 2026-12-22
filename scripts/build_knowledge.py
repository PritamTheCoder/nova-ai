"""Extract passages and the bibliography from knowledge/presentation.pdf.

Writes knowledge/chunks.json and knowledge/sources.json. concepts.json and
relationships.json are hand-curated from the same PDF and are not touched.
"""

import json
import re
from pathlib import Path
from typing import Final, cast

from pypdf import PdfReader
from pypdf.generic import DictionaryObject

KNOWLEDGE_DIR: Final = Path("knowledge")
SOURCE_PAGES: Final = (16, 17)
CITATION: Final = re.compile(r"\[(\d+)\]")
SOURCE_START: Final = re.compile(r"^\[(\d+)\]\s*(.+)")
PAGE_HEADER: Final = re.compile(r"^BECOME LEADERS\s+•\s+MALPI INTERNATIONAL COLLEGE \d+$")
SLIDE_START: Final = re.compile(r"^\d{2} / ")
MAX_PASSAGE_CHARS: Final = 900


def page_lines(reader: PdfReader, page_number: int) -> list[str]:
    text = reader.pages[page_number - 1].extract_text() or ""
    return [line.strip() for line in text.splitlines() if line.strip()]


def split_passages(lines: list[str]) -> list[str]:
    """Group lines into slide-sized passages: a new passage starts at each 'NN / Title'."""
    blocks: list[list[str]] = [[]]
    for line in lines:
        if PAGE_HEADER.match(line):
            continue
        if SLIDE_START.match(line) or sum(len(part) for part in blocks[-1]) > MAX_PASSAGE_CHARS:
            blocks.append([])
        blocks[-1].append(line)
    return [" ".join(block) for block in blocks if block]


def page_urls(reader: PdfReader, page_number: int) -> list[str]:
    annotations = reader.pages[page_number - 1].get("/Annots") or []
    urls: list[str] = []
    for reference in cast(list[object], annotations):
        annotation = cast(DictionaryObject, reference.get_object())  # type: ignore[attr-defined]
        action = annotation.get("/A")
        if action is not None and "/URI" in action:
            urls.append(str(action["/URI"]))
    return urls


def extract_sources(reader: PdfReader) -> list[dict[str, object]]:
    sources: list[dict[str, object]] = []
    for page_number in SOURCE_PAGES:
        page_sources: list[dict[str, object]] = []
        for line in page_lines(reader, page_number):
            if match := SOURCE_START.match(line):
                page_sources.append({"id": match.group(1), "citation": match.group(2), "url": None})
            elif page_sources and not line.startswith(("Context source", "OB_First")):
                current = page_sources[-1]
                current["citation"] = f"{current['citation']} {line}"
        urls = page_urls(reader, page_number)
        # Each source carries exactly one "Open source" link; pair them only if the counts agree.
        if len(urls) == len(page_sources):
            for source, url in zip(page_sources, urls, strict=True):
                source["url"] = url
        sources.extend(page_sources)
    for source in sources:
        source["citation"] = str(source["citation"]).replace(" Open source", "").strip()
    return sources


def main() -> None:
    reader = PdfReader(KNOWLEDGE_DIR / "presentation.pdf")
    chunks = [
        {"page": page_number, "text": passage, "source_ids": CITATION.findall(passage)}
        for page_number in range(1, len(reader.pages) + 1)
        if page_number not in SOURCE_PAGES
        for passage in split_passages(page_lines(reader, page_number))
    ]
    sources = extract_sources(reader)
    (KNOWLEDGE_DIR / "chunks.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False))
    (KNOWLEDGE_DIR / "sources.json").write_text(json.dumps(sources, indent=2, ensure_ascii=False))
    print(
        f"{len(chunks)} passages, {len(sources)} sources, "
        f"{sum(1 for s in sources if s['url'])} with URLs"
    )


if __name__ == "__main__":
    main()
