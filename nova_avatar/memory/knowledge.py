"""Knowledge NOVA can cite: the documents it was given (a JSON concept graph plus BM25 full-text
passages) and, optionally, course notes for teaching (knowledge/course.json) and NOVA's own
documentation (knowledge/nova.json). Every item is
cited, and every search result says which collection it came from."""

import json
import re
import sqlite3
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, cast

_WORD: Final = re.compile(r"\w+")
_STOPWORDS: Final = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "of",
        "on",
        "or",
        "our",
        "s",
        "so",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "them",
        "there",
        "this",
        "to",
        "us",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "about",
    ]
)
_MIN_CONCEPT_SCORE: Final = 0.6  # half-matching a two-word name is noise
# Optional extra collections, each {"sources": [...], "concepts": [...], "relationships": [...]}.
EXTRA_COLLECTION_FILES: Final = (("course", "course.json"), ("nova", "nova.json"))
# What NOVA calls each collection when it speaks; passages always come from the documents.
COLLECTION_LABELS: Final = MappingProxyType(
    {
        "documents": "knowledge documents",
        "course": "course notes",
        "nova": "NOVA's own documentation",
    }
)


class KnowledgeError(ValueError):
    """The knowledge files are malformed or reference unknown ids."""


@dataclass(frozen=True, slots=True)
class Source:
    id: str
    citation: str
    url: str | None


@dataclass(frozen=True, slots=True)
class Concept:
    id: str
    name: str
    aliases: tuple[str, ...]
    summary: str
    source_ids: tuple[str, ...]
    pages: tuple[int, ...]
    collection: str = "documents"  # a key of COLLECTION_LABELS


@dataclass(frozen=True, slots=True)
class Relationship:
    subject_id: str
    predicate: str
    object_id: str
    source_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Passage:
    page: int
    text: str
    source_ids: tuple[str, ...]


def _cite(source_ids: Sequence[str]) -> str:
    return "".join(f"[{source_id}]" for source_id in source_ids)


@dataclass(frozen=True, slots=True)
class KnowledgeResult:
    concepts: tuple[Concept, ...]
    relationships: tuple[Relationship, ...]
    passages: tuple[Passage, ...]

    def to_tool_payload(self, sources: Mapping[str, Source]) -> dict[str, object]:
        names = {concept.id: concept.name for concept in self.concepts}
        cited_ids = tuple(
            dict.fromkeys(
                source_id
                for item in (*self.concepts, *self.relationships, *self.passages)
                for source_id in item.source_ids
            )
        )
        labels = tuple(
            dict.fromkeys(
                (
                    *(COLLECTION_LABELS[c.collection] for c in self.concepts),
                    *(COLLECTION_LABELS["documents"] for _ in self.passages[:1]),
                )
            )
        )
        return {
            "provenance": " and ".join(labels) if labels else COLLECTION_LABELS["documents"],
            "concepts": [
                {
                    "name": c.name,
                    "summary": c.summary,
                    "cite": _cite(c.source_ids),
                    "from": COLLECTION_LABELS[c.collection],
                }
                for c in self.concepts
            ],
            "relationships": [
                f"{names.get(r.subject_id, r.subject_id)} {r.predicate} "
                f"{names.get(r.object_id, r.object_id)} {_cite(r.source_ids)}".strip()
                for r in self.relationships
            ],
            "passages": [
                {"page": p.page, "text": p.text, "cite": _cite(p.source_ids)} for p in self.passages
            ],
            "sources": {
                source_id: sources[source_id].citation
                for source_id in cited_ids
                if source_id in sources
            },
        }


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(token for token in _WORD.findall(text.casefold()) if token not in _STOPWORDS)


def _read_list(path: Path) -> list[dict[str, object]]:
    try:
        data: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise KnowledgeError(f"cannot read {path.name}: {error}") from error
    if not isinstance(data, list):
        raise KnowledgeError(f"{path.name} must contain a JSON list")
    return cast(list[dict[str, object]], data)


def _strings(value: object) -> tuple[str, ...]:
    return tuple(str(item) for item in cast(list[object], value or []))


def _ints(value: object) -> tuple[int, ...]:
    return tuple(int(cast(int, item)) for item in cast(list[object], value or []))


class KnowledgeBase:
    def __init__(
        self,
        concepts: tuple[Concept, ...],
        relationships: tuple[Relationship, ...],
        passages: tuple[Passage, ...],
        sources: Mapping[str, Source],
    ) -> None:
        self.concepts = concepts
        self.relationships = relationships
        self.passages = passages
        self.sources = MappingProxyType(dict(sources))
        self._concepts_by_id = {concept.id: concept for concept in concepts}
        self._lock = threading.Lock()
        self._index = sqlite3.connect(":memory:", check_same_thread=False)
        self._index.execute("CREATE VIRTUAL TABLE passage USING fts5(text, position UNINDEXED)")
        self._index.executemany(
            "INSERT INTO passage (text, position) VALUES (?, ?)",
            ((passage.text, position) for position, passage in enumerate(passages)),
        )

    @classmethod
    def load(cls, directory: Path) -> "KnowledgeBase":
        try:
            sources = {
                str(row["id"]): Source(str(row["id"]), str(row["citation"]), _optional(row, "url"))
                for row in _read_list(directory / "sources.json")
            }
            concepts = tuple(
                Concept(
                    id=str(row["id"]),
                    name=str(row["name"]),
                    aliases=_strings(row.get("aliases")),
                    summary=str(row["summary"]),
                    source_ids=_strings(row.get("source_ids")),
                    pages=_ints(row.get("pages")),
                )
                for row in _read_list(directory / "concepts.json")
            )
            relationships = tuple(
                Relationship(
                    str(row["subject_id"]),
                    str(row["predicate"]),
                    str(row["object_id"]),
                    _strings(row.get("source_ids")),
                )
                for row in _read_list(directory / "relationships.json")
            )
            passages = tuple(
                Passage(
                    int(cast(int, row["page"])), str(row["text"]), _strings(row.get("source_ids"))
                )
                for row in _read_list(directory / "chunks.json")
            )
            extras = tuple(
                _read_collection(directory / file_name, collection)
                for collection, file_name in EXTRA_COLLECTION_FILES
            )
        except (KeyError, TypeError, ValueError) as error:
            if isinstance(error, KnowledgeError):
                raise
            raise KnowledgeError(f"malformed knowledge entry: {error}") from error
        source_ids = Counter(
            source_id
            for collection_sources in (sources, *(extra[0] for extra in extras))
            for source_id in collection_sources
        )
        clashing = sorted(source_id for source_id, count in source_ids.items() if count > 1)
        if clashing:
            raise KnowledgeError(f"source ids reused across collections: {', '.join(clashing)}")
        all_concepts = concepts + tuple(c for extra in extras for c in extra[1])
        duplicate_ids = sorted(
            concept_id
            for concept_id, count in Counter(c.id for c in all_concepts).items()
            if count > 1
        )
        if duplicate_ids:
            raise KnowledgeError(f"duplicate concept ids: {', '.join(duplicate_ids)}")
        all_sources = {**sources, **{k: v for extra in extras for k, v in extra[0].items()}}
        all_relationships = relationships + tuple(r for extra in extras for r in extra[2])
        _validate(all_concepts, all_relationships, passages, all_sources)
        return cls(all_concepts, all_relationships, passages, all_sources)

    def search(self, query: str, limit: int = 4) -> KnowledgeResult:
        query_tokens = frozenset(_tokens(query))
        if not query_tokens:
            return KnowledgeResult((), (), ())
        scored = sorted(
            (
                (score, concept)
                for concept in self.concepts
                if (score := _concept_score(concept, query_tokens)) >= _MIN_CONCEPT_SCORE
            ),
            key=lambda pair: -pair[0],
        )
        concepts = tuple(concept for _, concept in scored[:limit])
        matched_ids = frozenset(concept.id for concept in concepts)
        relationships = tuple(
            r
            for r in self.relationships
            if r.subject_id in matched_ids or r.object_id in matched_ids
        )
        neighbours = tuple(
            self._concepts_by_id[concept_id]
            for concept_id in dict.fromkeys(
                concept_id
                for r in relationships
                for concept_id in (r.subject_id, r.object_id)
                if concept_id not in matched_ids
            )
        )
        return KnowledgeResult(
            concepts + neighbours, relationships, self._search_passages(query_tokens, limit)
        )

    def _search_passages(self, query_tokens: frozenset[str], limit: int) -> tuple[Passage, ...]:
        # Every token is double-quoted, so no user text is interpreted as FTS5 syntax.
        match = " OR ".join(f'"{token}"' for token in sorted(query_tokens))
        with self._lock:
            rows = self._index.execute(
                "SELECT position FROM passage WHERE passage MATCH ? ORDER BY bm25(passage) LIMIT ?",
                (match, limit),
            ).fetchall()
        return tuple(self.passages[int(row[0])] for row in cast(list[tuple[int]], rows))

    @property
    def collections(self) -> frozenset[str]:
        """Which collections hold anything: the prompt only describes what is really there."""
        found = {concept.collection for concept in self.concepts}
        return frozenset(found | ({"documents"} if self.passages else set()))

    def digest(self) -> str:
        documents = tuple(f"- {c.name}" for c in self.concepts if c.collection == "documents")
        course = tuple(f"- {c.name}" for c in self.concepts if c.collection == "course")
        nova = tuple(f"- {c.name}" for c in self.concepts if c.collection == "nova")
        sections = (
            *documents,
            *(("Course notes (teaching topics):", *course) if course else ()),
            *(("About NOVA itself:", *nova) if nova else ()),
        )
        return "\n".join(sections)


def _read_collection(
    path: Path, collection: str
) -> tuple[dict[str, Source], tuple[Concept, ...], tuple[Relationship, ...]]:
    """An optional extra collection file; a missing file is an empty collection."""
    if not path.exists():
        return {}, (), ()
    try:
        data: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise KnowledgeError(f"cannot read {path.name}: {error}") from error
    if not isinstance(data, dict):
        raise KnowledgeError(f"{path.name} must contain a JSON object")
    course = cast(dict[str, list[dict[str, object]]], data)
    sources = {
        str(row["id"]): Source(str(row["id"]), str(row["citation"]), _optional(row, "url"))
        for row in course.get("sources", [])
    }
    concepts = tuple(
        Concept(
            id=str(row["id"]),
            name=str(row["name"]),
            aliases=_strings(row.get("aliases")),
            summary=str(row["summary"]),
            source_ids=_strings(row.get("source_ids")),
            pages=(),
            collection=collection,
        )
        for row in course.get("concepts", [])
    )
    relationships = tuple(
        Relationship(
            str(row["subject_id"]),
            str(row["predicate"]),
            str(row["object_id"]),
            _strings(row.get("source_ids")),
        )
        for row in course.get("relationships", [])
    )
    return sources, concepts, relationships


def _optional(row: Mapping[str, object], key: str) -> str | None:
    value = row.get(key)
    return str(value) if value is not None else None


def _concept_score(concept: Concept, query_tokens: frozenset[str]) -> float:
    def phrase_score(phrase: str) -> float:
        phrase_tokens = frozenset(_tokens(phrase))
        return len(phrase_tokens & query_tokens) / len(phrase_tokens) if phrase_tokens else 0.0

    return max(phrase_score(phrase) for phrase in (concept.name, *concept.aliases))


def _validate(
    concepts: Sequence[Concept],
    relationships: Sequence[Relationship],
    passages: Sequence[Passage],
    sources: Mapping[str, Source],
) -> None:
    concept_ids = frozenset(concept.id for concept in concepts)
    unknown_concepts = tuple(
        concept_id
        for r in relationships
        for concept_id in (r.subject_id, r.object_id)
        if concept_id not in concept_ids
    )
    unknown_sources = tuple(
        source_id
        for item in (*concepts, *relationships, *passages)
        for source_id in item.source_ids
        if source_id not in sources
    )
    if unknown_concepts:
        raise KnowledgeError(f"unknown concept ids: {', '.join(dict.fromkeys(unknown_concepts))}")
    if unknown_sources:
        raise KnowledgeError(f"unknown source ids: {', '.join(dict.fromkeys(unknown_sources))}")
