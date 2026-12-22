import json
import shutil
from pathlib import Path

import pytest

from backend.memory.knowledge import KnowledgeBase, KnowledgeError, KnowledgeResult

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "knowledge"


@pytest.fixture
def fixture_kb() -> KnowledgeBase:
    return KnowledgeBase.load(FIXTURE_DIR)


def test_load_rejects_relationship_to_unknown_concept(tmp_path: Path) -> None:
    shutil.copytree(FIXTURE_DIR, tmp_path, dirs_exist_ok=True)
    bad = [{"subject_id": "initiative", "predicate": "x", "object_id": "ghost", "source_ids": []}]
    (tmp_path / "relationships.json").write_text(json.dumps(bad))
    with pytest.raises(KnowledgeError, match="ghost"):
        KnowledgeBase.load(tmp_path)


def test_load_rejects_unknown_source_reference(tmp_path: Path) -> None:
    shutil.copytree(FIXTURE_DIR, tmp_path, dirs_exist_ok=True)
    concepts = json.loads((tmp_path / "concepts.json").read_text())
    concepts[0]["source_ids"] = ["99"]
    (tmp_path / "concepts.json").write_text(json.dumps(concepts))
    with pytest.raises(KnowledgeError, match="99"):
        KnowledgeBase.load(tmp_path)


def test_search_returns_concept_and_one_hop_relationships(fixture_kb: KnowledgeBase) -> None:
    result = fixture_kb.search("tell me about psychological ownership")
    assert result.concepts[0].id == "psychological_ownership"
    assert any(r.object_id == "initiative" for r in result.relationships)


def test_search_matches_aliases(fixture_kb: KnowledgeBase) -> None:
    assert fixture_kb.search("what is responsibility?").concepts[0].id == "accountability"


def test_search_finds_passages_by_full_text(fixture_kb: KnowledgeBase) -> None:
    result = fixture_kb.search("how do agents use tools")
    assert result.passages[0].page == 7


def test_search_tolerates_fts_syntax_characters(fixture_kb: KnowledgeBase) -> None:
    for query in ['what\'s "AI"?', "OR", "*", "NEAR(", "a AND", "-", "ownership^2"]:
        fixture_kb.search(query)


def test_search_returns_empty_result_for_blank_query(fixture_kb: KnowledgeBase) -> None:
    assert fixture_kb.search("  ?! ") == KnowledgeResult((), (), ())


def test_tool_payload_carries_citations(fixture_kb: KnowledgeBase) -> None:
    payload = fixture_kb.search("psychological ownership").to_tool_payload(fixture_kb.sources)
    assert payload["provenance"] == "presentation briefing"
    assert "Psychological ownership supports Initiative [1]" in payload["relationships"]  # type: ignore[operator]
    assert "1" in payload["sources"]  # type: ignore[operator]


def test_digest_lists_every_concept_name(fixture_kb: KnowledgeBase) -> None:
    digest = fixture_kb.digest()
    assert all(c.name in digest for c in fixture_kb.concepts)


def test_real_knowledge_loads_and_covers_spec_entities() -> None:
    kb = KnowledgeBase.load(Path("knowledge"))
    names = {c.name.casefold() for c in kb.concepts}
    assert {
        "founder's mindset",
        "psychological ownership",
        "internal locus of control",
        "leadership",
        "delegation",
        "accountability",
        "automation complacency",
        "psychological safety",
        "organizational structure",
        "ai agents",
        "human-ai collaboration",
    } <= names
    briefing_sources = {s for c in kb.concepts if c.collection == "briefing" for s in c.source_ids}
    assert len([s for s in kb.sources if s.isdigit()]) == 15  # briefing bibliography
    assert briefing_sources <= kb.sources.keys()


# --- OB course notes (knowledge/course.json) ------------------------------------------------

COURSE = {
    "sources": [{"id": "c1", "citation": "Vroom (1964), Work and Motivation", "url": None}],
    "concepts": [
        {
            "id": "expectancy_theory",
            "name": "Expectancy theory",
            "aliases": ["vroom"],
            "summary": "Effort depends on expectancy, instrumentality and valence.",
            "source_ids": ["c1"],
        }
    ],
}


def _with_course(tmp_path: Path, course: object) -> Path:
    shutil.copytree(FIXTURE_DIR, tmp_path, dirs_exist_ok=True)
    (tmp_path / "course.json").write_text(json.dumps(course))
    return tmp_path


def test_course_notes_are_searchable_and_labelled(tmp_path: Path) -> None:
    kb = KnowledgeBase.load(_with_course(tmp_path, COURSE))
    payload = kb.search("vroom expectancy").to_tool_payload(kb.sources)
    concepts = payload["concepts"]
    assert isinstance(concepts, list)
    assert concepts[0]["from"] == "OB course notes"  # type: ignore[index]
    assert "OB course notes" in str(payload["provenance"])
    assert "c1" in payload["sources"]  # type: ignore[operator]


def test_briefing_results_stay_labelled_as_briefing(tmp_path: Path) -> None:
    kb = KnowledgeBase.load(_with_course(tmp_path, COURSE))
    payload = kb.search("psychological ownership").to_tool_payload(kb.sources)
    assert payload["provenance"] == "presentation briefing"
    assert payload["concepts"][0]["from"] == "presentation briefing"  # type: ignore[index]


def test_course_source_ids_must_not_reuse_briefing_ids(tmp_path: Path) -> None:
    clashing = {**COURSE, "sources": [{"id": "1", "citation": "x", "url": None}]}
    clashing["concepts"] = [{**COURSE["concepts"][0], "source_ids": ["1"]}]  # type: ignore[index]
    with pytest.raises(KnowledgeError, match="source ids"):
        KnowledgeBase.load(_with_course(tmp_path, clashing))


def test_digest_lists_course_topics_separately(tmp_path: Path) -> None:
    kb = KnowledgeBase.load(_with_course(tmp_path, COURSE))
    briefing, course = kb.digest().split("OB course notes")
    assert "Expectancy theory" in course
    assert "Expectancy theory" not in briefing


def test_knowledge_without_course_file_still_loads(fixture_kb: KnowledgeBase) -> None:
    assert all(c.collection == "briefing" for c in fixture_kb.concepts)


def test_real_course_notes_cover_core_ob_topics() -> None:
    kb = KnowledgeBase.load(Path("knowledge"))
    course = {c.name.casefold() for c in kb.concepts if c.collection == "course"}
    assert {
        "maslow's hierarchy of needs",
        "herzberg's two-factor theory",
        "expectancy theory",
        "tuckman's stages of group development",
        "lewin's change model",
        "big five personality traits",
        "attribution theory",
        "transformational leadership",
        "organizational culture",
        "conflict handling styles",
    } <= course
    assert all(c.source_ids for c in kb.concepts if c.collection == "course")


ROMAN_UNITS = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX")


@pytest.mark.parametrize("number", range(1, 10))
def test_every_official_mgt322_unit_is_findable_by_number(number: int) -> None:
    kb = KnowledgeBase.load(Path("knowledge"))
    top = kb.search(f"unit {number}").concepts[0]
    assert top.name.startswith(f"MGT 322 Unit {ROMAN_UNITS[number - 1]}:")


@pytest.mark.parametrize(
    ("query", "fact"),
    [
        ("pass marks", "45"),
        ("internal evaluation weight", "50%"),
        ("attendance requirement", "80%"),
        ("prescribed textbooks", "Nelson"),
        ("ob models", "custodial"),
        ("virtual teams", "time zone"),
        ("managing transitions", "Bridges"),
        ("types of organizational culture", "adhocracy"),
    ],
)
def test_real_course_notes_answer_syllabus_questions(query: str, fact: str) -> None:
    kb = KnowledgeBase.load(Path("knowledge"))
    summaries = " ".join(c.summary for c in kb.search(query).concepts)
    assert fact in summaries


@pytest.mark.parametrize(
    ("query", "fact"),
    [
        ("how does NOVA work", "Gemini"),
        ("NOVA avatar capybara", "capybara"),
        ("does NOVA recognise faces privacy camera", "facial recognition"),
    ],
)
def test_briefing_explains_nova_itself(query: str, fact: str) -> None:
    kb = KnowledgeBase.load(Path("knowledge"))
    concepts = kb.search(query).concepts
    assert any(c.collection == "nova" for c in concepts)
    assert fact in " ".join(c.summary for c in concepts)
