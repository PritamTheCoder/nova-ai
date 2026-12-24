"""Nepali: which voice speaks a sentence, Piper's phoneme encoding, and Whisper's language."""

from pathlib import Path

import numpy as np
import pytest

from nova_avatar.providers.asr import Audio, Transcribe, WhisperAsr
from nova_avatar.providers.pipeline import take_sentences
from nova_avatar.providers.piper import (
    BilingualTts,
    PiperTts,
    PiperVoice,
    Speak,
    is_nepali,
    nepali_numbers,
    phoneme_ids,
    resample,
)
from nova_avatar.providers.tts import OUTPUT_SAMPLE_RATE, Samples


class RecordingTts:
    def __init__(self, name: str) -> None:
        self.name = name
        self.spoken: list[tuple[str, str]] = []
        self.warmed = False

    async def warm_up(self) -> None:
        self.warmed = True

    async def synthesize(self, text: str, voice: str) -> bytes:
        self.spoken.append((text, voice))
        return self.name.encode()


def test_devanagari_marks_a_sentence_as_nepali() -> None:
    assert is_nepali("नमस्ते! म NOVA हुँ।")
    assert not is_nepali("Timi kasto chau?")  # romanized replies stay with the English voice
    assert not is_nepali("Hello there.")


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("10 बजे", "१० बजे"),  # espeak-ng would say "ten"
        ("रु 1,000 हो", "रु १००० हो"),  # a grouped number is read digit by digit
        ("1,00,000 जना", "१००००० जना"),  # the lakh grouping too
        ("3.5 प्रतिशत", "३ दशमलव ५ प्रतिशत"),
        ("१,५०० रुपैयाँ।", "१५०० रुपैयाँ।"),
        ("यो 2083 साल हो. अनि, 5 जना", "यो २०८३ साल हो. अनि, ५ जना"),  # sentence punctuation stays
    ],
)
def test_numbers_are_written_for_nepali_speech(text: str, spoken: str) -> None:
    assert nepali_numbers(text) == spoken


async def test_bilingual_voice_sends_each_sentence_to_its_language() -> None:
    english, nepali = RecordingTts("en"), RecordingTts("ne")
    tts = BilingualTts(english, nepali)
    await tts.warm_up()
    assert english.warmed and nepali.warmed
    assert await tts.synthesize("Hello there.", "af_heart") == b"en"
    assert await tts.synthesize("नमस्ते, म NOVA हुँ।", "af_heart") == b"ne"
    assert english.spoken == [("Hello there.", "af_heart")]
    assert nepali.spoken == [("नमस्ते, म NOVA हुँ।", "af_heart")]


def test_danda_ends_a_sentence() -> None:
    sentences, rest = take_sentences("म NOVA हुँ। आज के गर्ने? बाँकी")
    assert sentences == ("म NOVA हुँ।", "आज के गर्ने?")
    assert rest == "बाँकी"


def test_voice_spec_names_a_file_and_an_optional_speaker() -> None:
    assert PiperVoice.parse("models/piper/a.onnx#3") == PiperVoice(Path("models/piper/a.onnx"), 3)
    assert PiperVoice.parse("models/piper/b.onnx") == PiperVoice(Path("models/piper/b.onnx"))
    assert PiperVoice(Path("v.onnx")).config_path == Path("v.onnx.json")


def test_phoneme_ids_pad_every_phoneme_and_merge_diphthongs() -> None:
    id_map = {"^": [1], "_": [0], "$": [2], "a": [14], "ɪ": [74], "aɪ": [161], "n": [26]}
    clusters = frozenset({("a", "ɪ")})
    assert phoneme_ids("naɪ", id_map, clusters) == [1, 0, 26, 0, 161, 0, 2]
    assert phoneme_ids("n?", id_map, clusters) == [1, 0, 26, 0, 2]  # unknown "?" is skipped


def test_resample_to_the_players_rate_keeps_the_duration() -> None:
    one_second = np.sin(np.linspace(0, 100, 22_050)).astype(np.float32)
    resampled = resample(one_second, 22_050, OUTPUT_SAMPLE_RATE)
    assert resampled.size == OUTPUT_SAMPLE_RATE and resampled.dtype == np.float32
    assert resample(one_second, OUTPUT_SAMPLE_RATE, OUTPUT_SAMPLE_RATE) is one_second


async def test_piper_uses_the_avatars_nepali_voice_and_returns_24khz_pcm() -> None:
    female, male = PiperVoice(Path("google.onnx"), 0), PiperVoice(Path("chitwan.onnx"))
    loaded: list[PiperVoice] = []

    def loader(voice: PiperVoice) -> Speak:
        loaded.append(voice)

        def speak(text: str) -> tuple[Samples, int]:
            return np.full(22_050, 0.25, dtype=np.float32), 22_050

        return speak

    tts = PiperTts({"af_heart": female, "am_puck": male}, loader=loader)
    pcm = await tts.synthesize("नमस्ते।", "am_puck")
    assert loaded == [male]
    assert len(pcm) == OUTPUT_SAMPLE_RATE * 2  # one second of PCM16 at 24 kHz
    await tts.synthesize("नमस्ते।", "unknown_voice")  # falls back to the first voice
    assert loaded == [male, female]


async def test_piper_returns_no_audio_when_the_model_produces_nan() -> None:
    def loader(voice: PiperVoice) -> Speak:
        return lambda text: (np.full(100, np.nan, dtype=np.float32), OUTPUT_SAMPLE_RATE)

    tts = PiperTts({"af_heart": PiperVoice(Path("v.onnx"))}, loader=loader)
    assert await tts.synthesize("नमस्ते।", "af_heart") == b""


def test_piper_needs_a_voice() -> None:
    with pytest.raises(ValueError, match="at least one voice"):
        PiperTts({})


async def test_whisper_loads_with_the_configured_language() -> None:
    languages: list[str] = []

    def loader(path: Path, language: str) -> Transcribe:
        languages.append(language)

        def transcribe(audio: Audio) -> str:
            return "नमस्ते"

        return transcribe

    asr = WhisperAsr(Path("whisper.bin"), "ne", loader=loader)
    assert await asr.transcribe(b"\x00\x01" * 16_000) == "नमस्ते"
    assert languages == ["ne"]


def test_nepali_voice_is_used_only_when_its_files_exist(tmp_path: Path) -> None:
    from nova_avatar.application import build_voice
    from nova_avatar.config import detect_capabilities
    from nova_avatar.providers.tts import KokoroTts
    from tests.test_config import make_settings

    for name in ("kokoro.onnx", "voices.bin", "ne.onnx", "ne.onnx.json"):
        (tmp_path / name).write_bytes(b"")
    kokoro = {
        "kokoro_model_path": tmp_path / "kokoro.onnx",
        "kokoro_voices_path": tmp_path / "voices.bin",
    }
    with_nepali = make_settings(**kokoro, nepali_voices={"human": f"{tmp_path / 'ne.onnx'}#2"})
    without = make_settings(**kokoro, nepali_voices={"human": str(tmp_path / "absent.onnx")})
    assert isinstance(build_voice(with_nepali, detect_capabilities(with_nepali)), BilingualTts)
    assert isinstance(build_voice(without, detect_capabilities(without)), KokoroTts)
