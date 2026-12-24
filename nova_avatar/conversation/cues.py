"""Read a face and gesture off what NOVA is saying, as the words arrive.

The live model used to pick expressions through a tool call, which it made before speaking
and which delayed every such reply by 300-400 ms. Reading the output caption instead costs
nothing: the cue reaches the avatar alongside the words.
"""

import re
from typing import Final

from nova_avatar.providers.base import Expression


def _rule(pattern: str, *, at_start: bool = False) -> re.Pattern[str]:
    # The word must be followed by a character, so a word still arriving ("No" of "Nothing")
    # never fires; replies ("Yes,", "No.") must also be the first words of the segment.
    anchor = r"^\W*" if at_start else r"\b"
    tail = r"(?=[,.!?])" if at_start else r"(?=[^\w'])"
    return re.compile(f"{anchor}(?:{pattern}){tail}", re.IGNORECASE)


# First match wins, so stronger moments come first.
_CUES: Final[tuple[tuple[re.Pattern[str], Expression], ...]] = (
    (_rule(r"ha(?:\s?ha)+|he(?:\s?he)+|lol"), Expression("laughing")),
    (_rule(r"namaste|namaskar|dhanyabad|thank you|thanks"), Expression("happy", "namaste")),
    (_rule(r"hello|hi there|welcome|goodbye|bye|see you"), Expression("happy", "wave")),
    (
        _rule(r"well done|great (?:job|answer|question)|excellent|spot on|nailed it|correct"),
        Expression("excited", "thumbs_up"),
    ),
    (_rule(r"yes|yeah|exactly|absolutely|that's right", at_start=True), Expression("happy", "nod")),
    (_rule(r"no|nope|not quite|not really", at_start=True), Expression("concerned", "shake_head")),
    (_rule(r"wow|whoa|really"), Expression("surprised")),
    (_rule(r"i'm not sure|i don't know|hard to say"), Expression("thinking", "shrug")),
    (_rule(r"hmm+|let me think|good question"), Expression("thinking")),
    (_rule(r"sorry|unfortunately|i'm afraid"), Expression("concerned")),
    (_rule(r"for example|for instance|imagine|think of it"), Expression("neutral", "open_hands")),
)


def cue_for(text: str) -> Expression | None:
    """The expression this stretch of speech calls for, or None for plain speech."""
    return next((cue for pattern, cue in _CUES if pattern.search(text)), None)
