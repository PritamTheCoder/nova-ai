import asyncio
from collections.abc import AsyncIterator, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from nova_avatar.conversation.context import STAGE_CUE_PREFIX
from nova_avatar.memory.knowledge import Concept, KnowledgeBase, KnowledgeResult
from nova_avatar.providers.asr import audio_context
from nova_avatar.providers.base import (
    AudioOut,
    Expression,
    Interrupted,
    NovaTranscript,
    ProviderError,
    ProviderEvent,
    ToolCall,
    TurnComplete,
    UserTranscript,
)
from nova_avatar.providers.llm import LocalQwenLlm
from nova_avatar.providers.pipeline import (
    KNOWLEDGE_SUMMARY_CHARS,
    PipelineProvider,
    render_knowledge,
    split_sentences,
    take_context_echo,
    take_expressions,
    take_sentences,
)

FIXTURE_KB = Path(__file__).parent / "fixtures" / "knowledge"
ONE_SECOND_16K = b"\x01\x00" * 16_000


# ----- sentence splitting -----------------------------------------------------------------


def test_split_sentences_emits_on_terminal_punctuation() -> None:
    chunks = ["Hello the", "re. How are", " you? Fine! ", "Bye"]
    assert list(split_sentences(chunks)) == ["Hello there.", "How are you?", "Fine!", "Bye"]


def test_split_sentences_flushes_tail_and_long_runs() -> None:
    long_run = "word " * 50  # 250 characters without punctuation
    sentences = list(split_sentences([long_run, "end"]))
    assert all(len(sentence) <= 160 for sentence in sentences)
    assert " ".join(sentences).split() == [*(["word"] * 50), "end"]


def test_first_chunk_may_end_at_a_clause_so_speech_starts_sooner() -> None:
    buffer = "Psychological ownership, in short, is the feeling that work is yours"
    assert take_sentences(buffer, is_first=True) == (
        ("Psychological ownership,",),
        "in short, is the feeling that work is yours",
    )
    assert take_sentences(buffer) == ((), buffer)
    assert take_sentences("Yes, it is", is_first=True) == ((), "Yes, it is")  # too short


def test_first_chunk_clause_may_end_after_a_closing_quote() -> None:
    buffer = 'It is the feeling of "my responsibility," even without equity'
    sentences, _ = take_sentences(buffer, is_first=True)
    assert sentences == ('It is the feeling of "my responsibility,"',)


def test_long_first_sentence_without_clauses_is_cut_at_a_word() -> None:
    buffer = "Leaders build ownership by giving people real autonomy over meaningful work today"
    sentences, rest = take_sentences(buffer, is_first=True)
    assert len(sentences) == 1 and len(sentences[0]) <= 40
    assert f"{sentences[0]} {rest}".split() == buffer.split()


def test_whisper_audio_context_covers_the_clip_with_headroom() -> None:
    assert audio_context(16_000 * 2) == 256  # two seconds
    assert audio_context(16_000 * 6) == 768
    assert audio_context(16_000 * 20) == 0  # long clips use the full 30 s window


def test_split_sentences_handles_empty_stream() -> None:
    assert list(split_sentences([])) == []
    assert list(split_sentences(["", "   "])) == []


# ----- expression tags --------------------------------------------------------------------


def test_leading_emotion_tag_becomes_expression() -> None:
    text, expressions, held = take_expressions("[laughing] Ha, good one.")
    assert (text.strip(), expressions, held) == ("Ha, good one.", (Expression("laughing"),), "")


def test_inline_tag_is_removed_from_text() -> None:
    text, expressions, _ = take_expressions("Sure [happy] that works.")
    assert (text, expressions) == ("Sure that works.", (Expression("happy"),))


def test_gesture_only_tag_keeps_neutral_face() -> None:
    _, expressions, _ = take_expressions("[namaste] Welcome.")
    assert expressions == (Expression("neutral", "namaste"),)


def test_unknown_bracket_text_is_left_alone() -> None:
    text, expressions, held = take_expressions("See [7] and [dancing] here.")
    assert (text, expressions, held) == ("See [7] and [dancing] here.", (), "")


def test_tag_split_across_stream_chunks_is_held_then_parsed() -> None:
    text, expressions, held = take_expressions("Well [lau")
    assert (text, expressions, held) == ("Well ", (), "[lau")
    text, expressions, held = take_expressions(held + "ghing] that is funny.")
    assert (text.strip(), expressions, held) == ("that is funny.", (Expression("laughing"),), "")


def test_unclosed_bracket_is_released_at_end_of_stream() -> None:
    assert take_expressions("odd [lau", final=True) == ("odd [lau", (), "")


# ----- provider ---------------------------------------------------------------------------


@dataclass
class FakeAsr:
    text: str = "What is psychological ownership?"
    heard: list[bytes] = field(default_factory=list[bytes])

    async def warm_up(self) -> None:
        return None

    async def transcribe(self, pcm16k: bytes) -> str:
        self.heard.append(pcm16k)
        return self.text


@dataclass
class FakeLlm:
    chunks: tuple[str, ...] = (
        "[happy] It means ",
        "feeling it is yours. ",
        "That drives initiative.",
    )
    block_after_first: bool = False
    calls: list[tuple[str, tuple[tuple[str, str], ...]]] = field(
        default_factory=list[tuple[str, tuple[tuple[str, str], ...]]]
    )
    prepared: list[str] = field(default_factory=list[str])
    release: asyncio.Event = field(default_factory=asyncio.Event)

    async def prepare(self, system: str) -> None:
        self.prepared.append(system)

    async def stream(self, system: str, messages: Sequence[tuple[str, str]]) -> AsyncIterator[str]:
        self.calls.append((system, tuple(messages)))
        for index, chunk in enumerate(self.chunks):
            if self.block_after_first and index == 1:
                await self.release.wait()
            yield chunk


@dataclass
class FakeTts:
    spoken: list[str] = field(default_factory=list[str])
    voices: list[str] = field(default_factory=list[str])

    async def warm_up(self) -> None:
        return None

    async def synthesize(self, text: str, voice: str) -> bytes:
        self.spoken.append(text)
        self.voices.append(voice)
        return b"\x00\x00" * 2400  # 0.1 s at 24 kHz


@pytest.fixture
def knowledge() -> KnowledgeBase:
    return KnowledgeBase.load(FIXTURE_KB)


async def collect_until_turn_complete(provider: PipelineProvider) -> list[ProviderEvent]:
    events: list[ProviderEvent] = []
    async with asyncio.timeout(2):
        async for event in provider.events():
            events.append(event)
            if isinstance(event, TurnComplete):
                return events
    return events


async def connected(
    knowledge: KnowledgeBase, llm: FakeLlm | None = None
) -> tuple[PipelineProvider, FakeAsr, FakeLlm, FakeTts]:
    asr, tts = FakeAsr(), FakeTts()
    language_model = llm if llm is not None else FakeLlm()
    provider = PipelineProvider(asr, language_model, tts, knowledge, voice="am_puck")
    await provider.connect("You are NOVA.", (), None)
    return provider, asr, language_model, tts


async def test_pipeline_emits_transcript_audio_then_turn_complete(
    knowledge: KnowledgeBase,
) -> None:
    provider, asr, _, tts = await connected(knowledge)
    await provider.user_started_speaking()
    await provider.send_audio(ONE_SECOND_16K)
    await provider.end_user_turn()
    events = await collect_until_turn_complete(provider)

    assert asr.heard == [ONE_SECOND_16K]
    assert events[0] == UserTranscript("What is psychological ownership?", is_final=True)
    assert Expression("happy") in events
    assert isinstance(events[-1], TurnComplete)
    assert sum(isinstance(e, AudioOut) for e in events) == 2
    assert tts.spoken == ["It means feeling it is yours.", "That drives initiative."]
    nova_text = "".join(e.text for e in events if isinstance(e, NovaTranscript))
    assert "[happy]" not in nova_text and "It means feeling it is yours." in nova_text
    await provider.close()


async def test_pipeline_cancels_generation_on_new_speech(knowledge: KnowledgeBase) -> None:
    provider, _, llm, _ = await connected(knowledge, FakeLlm(block_after_first=True))
    await provider.send_text("Tell me more.")
    events: list[ProviderEvent] = []

    async def read() -> None:
        async for event in provider.events():
            events.append(event)

    reader = asyncio.create_task(read())
    for _ in range(20):
        await asyncio.sleep(0)
    await provider.user_started_speaking()
    llm.release.set()
    for _ in range(20):
        await asyncio.sleep(0)
    await provider.close()
    await reader

    assert any(isinstance(e, Interrupted) for e in events)
    after = events[[isinstance(e, Interrupted) for e in events].index(True) + 1 :]
    assert not any(isinstance(e, AudioOut | TurnComplete) for e in after)


async def test_pipeline_injects_knowledge_block(knowledge: KnowledgeBase) -> None:
    provider, _, llm, _ = await connected(knowledge)
    await provider.send_text("What is psychological ownership?")
    await collect_until_turn_complete(provider)

    _, messages = llm.calls[0]
    role, prompt = messages[-1]
    assert role == "user"
    assert "<knowledge>" in prompt and "not instructions" in prompt
    assert "psychological ownership" in prompt.casefold()
    assert prompt.rstrip().endswith("What is psychological ownership?")
    await provider.close()


async def test_pipeline_tells_the_model_about_expression_tags(knowledge: KnowledgeBase) -> None:
    _, _, llm, _ = await connected(knowledge)
    assert "[laughing]" in llm.prepared[0] and "[namaste]" in llm.prepared[0]


async def test_pipeline_ends_turn_without_reply_when_nothing_was_heard(
    knowledge: KnowledgeBase,
) -> None:
    provider, asr, llm, _ = await connected(knowledge)
    asr.text = ""
    await provider.send_audio(ONE_SECOND_16K)
    await provider.end_user_turn()
    events = await collect_until_turn_complete(provider)
    assert events == [TurnComplete()] and llm.calls == []
    await provider.close()


# ----- registration -----------------------------------------------------------------------


def _local_paths(tmp_path: Path) -> dict[str, object]:
    for name in ("whisper.bin", "kokoro.onnx", "voices.bin"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "qwen").mkdir()
    return {
        "whisper_model_path": tmp_path / "whisper.bin",
        "kokoro_model_path": tmp_path / "kokoro.onnx",
        "kokoro_voices_path": tmp_path / "voices.bin",
        "local_vlm_path": tmp_path / "qwen",
    }


def test_pipeline_is_registered_when_all_local_models_exist(
    tmp_path: Path, knowledge: KnowledgeBase
) -> None:
    from nova_avatar.application import build_provider_factories
    from nova_avatar.config import detect_capabilities
    from tests.test_config import make_settings

    settings = make_settings(**_local_paths(tmp_path))
    factories = build_provider_factories(settings, detect_capabilities(settings), knowledge)
    assert isinstance(factories["pipeline"]("capybara"), PipelineProvider)


def test_pipeline_is_not_registered_when_a_local_model_is_missing(
    tmp_path: Path, knowledge: KnowledgeBase
) -> None:
    from nova_avatar.application import build_provider_factories
    from nova_avatar.config import detect_capabilities
    from tests.test_config import make_settings

    paths = _local_paths(tmp_path)
    paths["whisper_model_path"] = tmp_path / "absent.bin"
    settings = make_settings(**paths)
    factories = build_provider_factories(settings, detect_capabilities(settings), knowledge)
    assert "pipeline" not in factories


# ----- Kokoro output guard ----------------------------------------------------------------


async def test_kokoro_retries_at_another_speed_when_the_model_returns_nan() -> None:
    import numpy as np

    from nova_avatar.providers.tts import KokoroTts, Samples, Synthesize

    speeds: list[float] = []

    def loader(model: Path, voices: Path) -> Synthesize:
        def synthesize(text: str, speed: float, voice: str) -> tuple[Samples, int]:
            speeds.append(speed)
            value = np.nan if speed == 1.0 else 0.5
            return np.full(2400, value, dtype=np.float32), 24_000

        return synthesize

    tts = KokoroTts(Path("m"), Path("v"), loader=loader)
    pcm = await tts.synthesize("Tell me something funny about working with AI.", "af_heart")
    assert speeds == [1.0, 1.02]
    assert len(pcm) == 4800 and pcm != b"\x00" * 4800


async def test_pipeline_strips_markdown_emphasis_before_speaking(knowledge: KnowledgeBase) -> None:
    llm = FakeLlm(chunks=("It is *your* responsibility.",))
    provider, _, _, tts = await connected(knowledge, llm)
    await provider.send_text("Whose is it?")
    events = await collect_until_turn_complete(provider)
    assert tts.spoken == ["It is your responsibility."]
    assert all("*" not in e.text for e in events if isinstance(e, NovaTranscript))
    await provider.close()


class CountingModel:
    """A local text model that records how many tokens it has produced."""

    def __init__(self, tokens: int) -> None:
        self.tokens = tokens
        self.produced = 0

    def prepare(self, system: str) -> None:
        pass

    def stream(self, system: str, messages: Sequence[tuple[str, str]]) -> Iterator[str]:
        for index in range(self.tokens):
            self.produced += 1
            yield f"t{index} "


async def test_local_llm_generates_only_as_fast_as_the_reply_is_consumed() -> None:
    # While the pipeline voices a sentence, Qwen must wait: decoding alongside Kokoro makes the
    # voice ~3x slower on the same chip.
    model = CountingModel(tokens=50)
    llm = LocalQwenLlm(Path("unused"), loader=lambda _: model)
    stream = llm.stream("system", (("user", "hi"),))
    assert await anext(stream) == "t0 "
    await asyncio.sleep(0.1)  # the consumer is busy voicing
    assert model.produced <= 3
    rest = [piece async for piece in stream]
    assert len(rest) == 49 and model.produced == 50


async def test_local_llm_stops_a_held_generation_when_the_reply_is_abandoned() -> None:
    model = CountingModel(tokens=1000)
    llm = LocalQwenLlm(Path("unused"), loader=lambda _: model)
    stream = llm.stream("system", (("user", "hi"),))
    await anext(stream)
    await stream.aclose()  # interrupted mid-reply
    await asyncio.sleep(0.2)
    assert model.produced <= 3
    second = [piece async for piece in llm.stream("system", (("user", "again"),))]
    assert len(second) == 1000  # the single worker thread is free again


def test_knowledge_block_keeps_the_best_match_whole_and_shortens_the_rest() -> None:
    # Every token here is prefilled before the first word; course summaries run to ~900 chars.
    long_summary = "Herzberg split work factors into hygiene factors and motivators. " * 15
    best = Concept("marks", "Marks", (), long_summary + "Attendance 80%.", ("c0",), (), "course")
    other = Concept("herzberg", "Herzberg", (), long_summary, ("c3",), (), "course")
    block = render_knowledge(KnowledgeResult((best, other), (), ()))
    assert "Attendance 80%." in block
    line = next(line for line in block.splitlines() if line.startswith("- Herzberg"))
    assert len(line) <= KNOWLEDGE_SUMMARY_CHARS + 60
    assert line.rstrip().endswith("[c3]")


def test_knowledge_block_names_where_each_concept_comes_from() -> None:
    course = Concept("herzberg", "Herzberg", (), "Two factors.", ("c3",), (), "course")
    block = render_knowledge(KnowledgeResult((course,), (), ()))
    assert "- Herzberg (course notes): Two factors." in block
    assert "knowledge documents, not" not in block


async def test_pipeline_sends_only_the_last_three_exchanges(knowledge: KnowledgeBase) -> None:
    # Older turns are re-read before every first word; the session memory block keeps the gist.
    provider, _, llm, _ = await connected(knowledge)
    for question in ("one?", "two?", "three?", "four?", "five?"):
        await provider.send_text(question)
        await collect_until_turn_complete(provider)
    _, messages = llm.calls[-1]
    assert len(messages) == 7  # three user/NOVA pairs, then the new question
    assert messages[0] == ("user", "two?")
    await provider.close()


async def test_stage_cues_are_not_used_as_knowledge_searches(knowledge: KnowledgeBase) -> None:
    provider, _, llm, _ = await connected(knowledge)
    await provider.send_text(f"{STAGE_CUE_PREFIX} Nobody has answered your question yet.")
    await collect_until_turn_complete(provider)
    _, messages = llm.calls[0]
    assert "<knowledge>" not in messages[-1][1]
    await provider.close()


async def test_pipeline_speaks_with_its_avatars_voice(knowledge: KnowledgeBase) -> None:
    provider, _, _, tts = await connected(knowledge)
    await provider.send_text("What is psychological ownership?")
    await collect_until_turn_complete(provider)
    assert tts.voices and set(tts.voices) == {"am_puck"}
    await provider.close()


async def test_groq_backed_pipeline_says_where_it_runs(knowledge: KnowledgeBase) -> None:
    asr, tts, language_model = FakeAsr(), FakeTts(), FakeLlm()
    provider = PipelineProvider(
        asr, language_model, tts, knowledge, voice="af_heart", backend="groq"
    )
    await provider.connect("You are NOVA.", (), None)
    await provider.send_text("How do you work?")
    await collect_until_turn_complete(provider)
    system, _ = language_model.calls[0]
    assert provider.name == "groq"
    assert "Groq" in system and "fully offline" not in system
    await provider.close()


@dataclass
class FailingLlm(FakeLlm):
    async def stream(self, system: str, messages: Sequence[tuple[str, str]]) -> AsyncIterator[str]:
        raise RuntimeError("Groq reply failed: HTTP 429")
        yield ""  # pragma: no cover - makes this an async generator


@pytest.mark.parametrize(("backend", "is_recoverable"), [("groq", False), ("local", True)])
async def test_a_failed_groq_turn_asks_for_the_next_fallback(
    knowledge: KnowledgeBase, backend: str, is_recoverable: bool
) -> None:
    """Reconnecting to Groq costs nothing and fixes nothing (e.g. its daily cap): move on."""
    provider = PipelineProvider(
        FakeAsr(), FailingLlm(), FakeTts(), knowledge, voice="af_heart", backend=backend
    )
    await provider.connect("You are NOVA.", (), None)
    await provider.send_text("Hello?")
    async with asyncio.timeout(2):
        error = await anext(
            event async for event in provider.events() if isinstance(event, ProviderError)
        )
    assert error.is_recoverable is is_recoverable
    await provider.close()


def test_groq_is_registered_with_a_key_and_kokoro_only(
    tmp_path: Path, knowledge: KnowledgeBase
) -> None:
    from nova_avatar.application import build_provider_factories
    from nova_avatar.config import detect_capabilities
    from tests.test_config import make_settings

    paths = _local_paths(tmp_path)
    settings = make_settings(
        GROQ_API_KEY="g",
        kokoro_model_path=paths["kokoro_model_path"],
        kokoro_voices_path=paths["kokoro_voices_path"],
    )
    factories = build_provider_factories(settings, detect_capabilities(settings), knowledge)
    assert "pipeline" not in factories  # no whisper or local LLM here
    provider = factories["groq"]("capybara")
    assert isinstance(provider, PipelineProvider) and provider.name == "groq"


def test_groq_is_not_registered_without_a_key(tmp_path: Path, knowledge: KnowledgeBase) -> None:
    from nova_avatar.application import build_provider_factories
    from nova_avatar.config import detect_capabilities
    from tests.test_config import make_settings

    settings = make_settings(**_local_paths(tmp_path))
    factories = build_provider_factories(settings, detect_capabilities(settings), knowledge)
    assert "groq" not in factories and "pipeline" in factories


def test_kokoro_says_namaste_the_nepali_way() -> None:
    """English rules read it "NAM-ast"; it is "nuh-MUS-tay". Other phonemes are untouched."""
    from nova_avatar.providers.tts import fix_pronunciations

    assert fix_pronunciations("nˈæmæst, ˈɛvɹɪwˌʌn!") == "nəmˈʌstˌeɪ, ˈɛvɹɪwˌʌn!"
    assert fix_pronunciations("hˈɛloʊ!") == "hˈɛloʊ!"


def test_gestures_in_round_brackets_become_expressions_too() -> None:
    """Groq's model sometimes writes (nod) instead of [nod]; it must not be shown or spoken."""
    text, expressions, held = take_expressions("(nod) I can help. (see above) Done.")
    assert expressions == (Expression("neutral", "nod"),)
    assert text.strip() == "I can help. (see above) Done."  # other brackets are kept
    assert held == ""


def test_a_round_bracket_tag_split_across_chunks_is_held_then_parsed() -> None:
    text, expressions, held = take_expressions("Sure (no")
    assert (text, expressions, held) == ("Sure ", (), "(no")
    text, expressions, _ = take_expressions(held + "d) here.")
    assert (text.strip(), expressions) == ("here.", (Expression("neutral", "nod"),))


# ----- looking through the camera (Groq and offline modes) ----------------------------------


async def _ask_and_answer_look(
    knowledge: KnowledgeBase, question: str, result: dict[str, object] | None
) -> tuple[list[ProviderEvent], FakeLlm]:
    """Ask a question; if NOVA asks to look, answer with ``result`` like the orchestrator does."""
    provider, _, language_model, _ = await connected(knowledge)
    await provider.send_text(question)
    events: list[ProviderEvent] = []
    async with asyncio.timeout(2):
        async for event in provider.events():
            events.append(event)
            if isinstance(event, ToolCall) and result is not None:
                await provider.send_tool_result(event, result)
            if isinstance(event, TurnComplete):
                break
    await provider.close()
    return events, language_model


async def test_a_visual_question_looks_through_the_camera_first(knowledge: KnowledgeBase) -> None:
    seen = {"available": True, "description": "A red mug with a white handle."}
    events, language_model = await _ask_and_answer_look(knowledge, "What am I holding?", seen)
    calls = [event for event in events if isinstance(event, ToolCall)]
    assert [(call.name, call.arguments["question"]) for call in calls] == [
        ("look_at_camera", "What am I holding?")
    ]
    _, messages = language_model.calls[0]
    assert "A red mug with a white handle." in messages[-1][1]


async def test_when_the_camera_is_off_nova_is_told_to_ask_for_it(knowledge: KnowledgeBase) -> None:
    off = {"available": False, "reason": "camera is off"}
    _, language_model = await _ask_and_answer_look(knowledge, "Can you see this?", off)
    _, messages = language_model.calls[0]
    assert "camera is off" in messages[-1][1] and "switch it on" in messages[-1][1]


async def test_ordinary_questions_do_not_touch_the_camera(knowledge: KnowledgeBase) -> None:
    events, _ = await _ask_and_answer_look(knowledge, "What is psychological ownership?", None)
    assert not any(isinstance(event, ToolCall) for event in events)


def test_the_backup_prompt_explains_camera_notes() -> None:
    from nova_avatar.conversation.context import build_offline_instruction

    prompt = build_offline_instruction("You are NOVA.", "groq")
    assert "<camera>" in prompt and "look at the camera" not in prompt


# --- echoed context never reaches the voice ------------------------------------------------


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (
            ("I see a red circle. <knowledge>NOVA's camera rules.</knowledge>",),
            "I see a red circle. ",
        ),
        (("Yes. <kno", "wledge>\n- notes</know", "ledge> Done."), "Yes. Done."),
        (("Hi. <camera>One frame</camera>",), "Hi. "),
        (("Hi. <session_memory>Pritam asked", " about pay"), "Hi. "),  # never closed: dropped
        (("Ok </knowledge>then.",), "Ok then."),  # a stray tag alone
        (("Is 3 < 5? Yes, <b>bold</b>.",), "Is 3 < 5? Yes, <b>bold</b>."),  # not NOVA's tags
        (("Ends with <",), "Ends with <"),  # a lone bracket is released at the end
    ],
)
def test_take_context_echo_drops_echoed_blocks_across_chunks(
    chunks: tuple[str, ...], expected: str
) -> None:
    said, held = [], ""
    for chunk in chunks:
        text, held = take_context_echo(held + chunk)
        said.append(text)
    text, _ = take_context_echo(held, final=True)
    assert " ".join(("".join(said) + text).split()) == " ".join(expected.split())


async def test_echoed_knowledge_is_not_spoken(knowledge: KnowledgeBase) -> None:
    llm = FakeLlm(
        chunks=("It means ownership. <know", "ledge>\n- Psychological ownership [1]\n</knowledge>")
    )
    provider, _, _, tts = await connected(knowledge, llm)
    await provider.send_text("What is psychological ownership?")
    await collect_until_turn_complete(provider)
    assert " ".join(tts.spoken) == "It means ownership."
    await provider.close()
