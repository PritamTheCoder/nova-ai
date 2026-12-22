"""Client → server WebSocket messages, validated at the trust boundary."""

import base64
import binascii
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

MAX_TEXT_CHARS: Final = 2_000
MAX_FRAME_BYTES: Final = 2 * 1024 * 1024
MAX_NAME_CHARS: Final = 60


class _Message(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class StartMessage(_Message):
    type: Literal["start"]


class StopMessage(_Message):
    type: Literal["stop"]


class TextMessage(_Message):
    type: Literal["text"]
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class VadMessage(_Message):
    type: Literal["vad"]
    speaking: bool


class PlaybackDoneMessage(_Message):
    type: Literal["playback_done"]
    received_chunks: int = Field(ge=0)


class SetParticipantMessage(_Message):
    type: Literal["set_participant"]
    name: str | None = Field(default=None, max_length=MAX_NAME_CHARS)


class ResetMessage(_Message):
    type: Literal["reset"]


class FrameMessage(_Message):
    type: Literal["frame"]
    request_id: str = Field(min_length=1, max_length=64)
    jpeg: bytes | None = Field(default=None, validation_alias="jpeg_b64")

    @field_validator("jpeg", mode="before")
    @classmethod
    def decode_jpeg(cls, value: object) -> bytes | None:
        if value is None:
            return None
        if not isinstance(value, str) or len(value) > MAX_FRAME_BYTES * 4 // 3 + 4:
            raise ValueError("frame must be base64 text of at most 2 MB")
        try:
            return base64.b64decode(value, validate=True)
        except binascii.Error as error:
            raise ValueError("frame is not valid base64") from error


class AvatarMessage(_Message):
    """Which avatar is on screen; each one speaks in its own voice."""

    type: Literal["avatar"]
    kind: Literal["human", "capybara"]


class ModeMessage(_Message):
    type: Literal["mode"]
    mode: Literal["realtime", "groq", "pipeline"]


class CameraMessage(_Message):
    type: Literal["camera"]
    enabled: bool


type ClientMessage = Annotated[
    StartMessage
    | StopMessage
    | TextMessage
    | VadMessage
    | PlaybackDoneMessage
    | SetParticipantMessage
    | ResetMessage
    | FrameMessage
    | ModeMessage
    | AvatarMessage
    | CameraMessage,
    Field(discriminator="type"),
]

CLIENT_MESSAGE_ADAPTER: Final[TypeAdapter[ClientMessage]] = TypeAdapter(ClientMessage)
