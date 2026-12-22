# mlx-vlm ships no type hints; unknown-type reports are silenced only in this boundary file.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""MLX (Apple silicon) model loading. mlx-vlm ships without type hints, so this module is the
untyped boundary; everything it returns is plainly typed."""

import copy
import tempfile
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, Final, cast

from mlx_vlm.generate.common import PromptCacheState
from mlx_vlm.generate.dispatch import generate, stream_generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load

MAX_TOKENS: Final = 80
MAX_REPLY_TOKENS: Final = 160  # three short spoken sentences, with room to finish
# Qwen's recommended sampling for non-thinking chat; greedy decoding loops on a 4B model.
REPLY_TEMPERATURE: Final = 0.7
REPLY_TOP_P: Final = 0.8
_TURN_START: Final = "<|im_start|>"


def load_local_qwen(
    model_path: Path, build_prompt: Callable[[str], str]
) -> Callable[[bytes, str], str]:
    """Load Qwen3.5 once; the returned function must run on the loading thread."""
    model, loaded_processor = load(str(model_path))
    processor = cast(Any, loaded_processor)  # mlx-vlm types the processor loosely

    def describe(jpeg: bytes, question: str) -> str:
        prompt = apply_chat_template(
            processor,
            model.config,
            build_prompt(question),
            num_images=1,
            enable_thinking=False,  # Qwen3.5 otherwise spends its tokens reasoning aloud
        )
        with tempfile.NamedTemporaryFile(suffix=".jpg") as frame:
            frame.write(jpeg)
            frame.flush()
            result = generate(
                model,
                processor,
                cast(str, prompt),
                image=[frame.name],
                max_tokens=MAX_TOKENS,
                verbose=False,
            )
        return result.text.strip()

    return describe


class LocalQwenText:
    """Text-only chat with Qwen3.5. Every method must run on the thread that created it.

    The system prompt is prefilled once into a KV-cache snapshot that each reply copies, so a
    reply only prefills its own history and question. mlx-vlm cannot trim the linear-attention
    state of this hybrid model, so its own prompt cache would otherwise redo the whole prompt.
    """

    def __init__(self, model_path: Path) -> None:
        self._model, loaded_processor = load(str(model_path))
        self._processor = cast(Any, loaded_processor)
        self._turn_start_id: int = self._processor.tokenizer.convert_tokens_to_ids(_TURN_START)
        self._system: str | None = None
        self._snapshot: PromptCacheState | None = None

    def _render(self, system: str, messages: Sequence[tuple[str, str]]) -> str:
        chat = [
            {"role": "system", "content": system},
            *({"role": role, "content": text} for role, text in messages),
        ]
        prompt = apply_chat_template(
            self._processor, self._model.config, chat, enable_thinking=False
        )
        return cast(str, prompt)

    def prepare(self, system: str) -> None:
        """Prefill ``system`` into the snapshot; a no-op when it is already prepared."""
        if system == self._system:
            return
        rendered = self._render(system, (("user", "?"),))
        cut = rendered.find(f"{_TURN_START}user")
        if cut < 0:  # an unfamiliar chat template: every reply prefills in full
            self._system, self._snapshot = system, None
            return
        state = PromptCacheState()
        # Force the next template token, so the cache ends exactly where every turn continues.
        for _ in stream_generate(
            self._model,
            self._processor,
            rendered[:cut],
            max_tokens=1,
            prompt_cache_state=state,
            logit_bias={self._turn_start_id: 1e9},
        ):
            pass
        self._system, self._snapshot = system, state

    def stream(self, system: str, messages: Sequence[tuple[str, str]]) -> Iterator[str]:
        self.prepare(system)
        snapshot = self._snapshot
        state = PromptCacheState()
        if snapshot is not None and snapshot.token_ids is not None and snapshot.cache is not None:
            state.update(snapshot.token_ids, copy.deepcopy(snapshot.cache))
        for result in stream_generate(
            self._model,
            self._processor,
            self._render(system, messages),
            max_tokens=MAX_REPLY_TOKENS,
            temperature=REPLY_TEMPERATURE,
            top_p=REPLY_TOP_P,
            prompt_cache_state=state,
        ):
            if result.text:
                yield result.text
