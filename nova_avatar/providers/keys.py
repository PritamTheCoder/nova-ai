"""Round-robin rotation over the configured Gemini keys (one per account)."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

# shortcut: a key that hit its quota is rested for a fixed time, not until the quota resets
# (Gemini does not say when); new sessions retry it after this.
QUOTA_COOLDOWN_SECONDS: Final = 300.0


@dataclass(frozen=True, slots=True)
class KeyLease:
    key: str
    slot: int  # 1-based, safe to log; the key itself never is


class KeyRing:
    def __init__(self, keys: Sequence[str], clock: Callable[[], float] = time.monotonic) -> None:
        if not keys:
            raise ValueError("KeyRing needs at least one key")
        self._keys = tuple(keys)
        self._next_index = 0
        self._clock = clock
        self._rested_until: dict[int, float] = {}  # slot -> clock time it may be used again

    def __len__(self) -> int:
        return len(self._keys)

    def mark_out_of_quota(self, slot: int) -> None:
        self._rested_until[slot] = self._clock() + QUOTA_COOLDOWN_SECONDS

    def next(self) -> KeyLease | None:
        """The next key with quota left, or None when every key is resting."""
        now = self._clock()
        for _ in self._keys:
            index = self._next_index
            self._next_index = (index + 1) % len(self._keys)
            if self._rested_until.get(index + 1, 0.0) <= now:
                return KeyLease(self._keys[index], index + 1)
        return None
