import pytest

from nova_avatar.conversation.cues import cue_for
from nova_avatar.providers.base import EMOTIONS, GESTURES, Expression


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Ha ha, that's a good one. ", Expression("laughing")),
        ("Hahaha! ", Expression("laughing")),
        ("Namaste everyone, ", Expression("happy", "namaste")),
        ("Thank you for asking. ", Expression("happy", "namaste")),
        ("Hello Pritam, ", Expression("happy", "wave")),
        ("Well done, that's right. ", Expression("excited", "thumbs_up")),
        ("Yes, exactly. ", Expression("happy", "nod")),
        ("Not quite. Herzberg ", Expression("concerned", "shake_head")),
        ("Wow, that is a big number. ", Expression("surprised")),
        ("Hmm, let me think. ", Expression("thinking")),
        ("I'm not sure about that one. ", Expression("thinking", "shrug")),
        ("Unfortunately the study ", Expression("concerned")),
        ("For example, a developer ", Expression("neutral", "open_hands")),
    ],
)
def test_cue_for_finds_the_moment_in_speech(text: str, expected: Expression) -> None:
    assert cue_for(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Herzberg split work factors into two groups. ",
        "No",  # might still become "Nothing"
        "Nothing changes. ",  # "no" only counts as a reply on its own
        "The hel",  # a word still arriving
        "This is correct",  # no character after the word yet
        "His team ",  # "hi" inside a word
    ],
)
def test_cue_for_ignores_plain_or_unfinished_speech(text: str) -> None:
    assert cue_for(text) is None


def test_every_cue_uses_known_emotions_and_gestures() -> None:
    samples = ("haha. ", "namaste ", "hello ", "well done ", "yes, ", "no, ", "wow ", "hmm ")
    cues = tuple(cue for text in samples if (cue := cue_for(text)) is not None)
    assert len(cues) == len(samples)
    assert all(cue.emotion in EMOTIONS and cue.gesture in GESTURES for cue in cues)
