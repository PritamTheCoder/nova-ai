from google.genai import types

from nova_avatar.providers.base import (
    AudioOut,
    GoingAway,
    Interrupted,
    NovaTranscript,
    ResumptionUpdate,
    ToolCall,
    ToolSpec,
    TurnComplete,
    UserTranscript,
)
from nova_avatar.providers.realtime import build_connect_config, parse_server_message


def audio_part(data: bytes) -> types.Part:
    return types.Part(inline_data=types.Blob(data=data, mime_type="audio/pcm;rate=24000"))


def test_parse_audio_chunk_yields_audio_out() -> None:
    message = types.LiveServerMessage(
        server_content=types.LiveServerContent(
            model_turn=types.Content(role="model", parts=[audio_part(b"\x01\x02")])
        )
    )
    assert parse_server_message(message) == (AudioOut(b"\x01\x02"),)


def test_parse_interrupted_yields_interrupted() -> None:
    message = types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True))
    assert parse_server_message(message) == (Interrupted(),)


def test_parse_tool_call_yields_tool_calls_with_ids() -> None:
    message = types.LiveServerMessage(
        tool_call=types.LiveServerToolCall(
            function_calls=[
                types.FunctionCall(id="c1", name="recall", args={"speaker": "Pritam"}),
                types.FunctionCall(id="c2", name="search_knowledge", args={"query": "x"}),
            ]
        )
    )
    assert parse_server_message(message) == (
        ToolCall("c1", "recall", {"speaker": "Pritam"}),
        ToolCall("c2", "search_knowledge", {"query": "x"}),
    )


def test_parse_resumption_update_only_when_resumable() -> None:
    resumable = types.LiveServerMessage(
        session_resumption_update=types.LiveServerSessionResumptionUpdate(
            new_handle="h1", resumable=True
        )
    )
    not_resumable = types.LiveServerMessage(
        session_resumption_update=types.LiveServerSessionResumptionUpdate(
            new_handle="h2", resumable=False
        )
    )
    assert parse_server_message(resumable) == (ResumptionUpdate("h1"),)
    assert parse_server_message(not_resumable) == ()


def test_parse_go_away_yields_seconds_left() -> None:
    message = types.LiveServerMessage(go_away=types.LiveServerGoAway(time_left="12.5s"))
    assert parse_server_message(message) == (GoingAway(12.5),)


def test_parse_transcriptions_yield_user_and_nova_text() -> None:
    message = types.LiveServerMessage(
        server_content=types.LiveServerContent(
            input_transcription=types.Transcription(text="Hello", finished=True),
            output_transcription=types.Transcription(text="Hi there"),
        )
    )
    assert parse_server_message(message) == (
        UserTranscript("Hello", is_final=True),
        NovaTranscript("Hi there", is_final=False),
    )


def test_parse_message_with_several_fields_preserves_order() -> None:
    message = types.LiveServerMessage(
        server_content=types.LiveServerContent(
            output_transcription=types.Transcription(text="Done."),
            model_turn=types.Content(role="model", parts=[audio_part(b"\x00")]),
            turn_complete=True,
        )
    )
    assert parse_server_message(message) == (
        NovaTranscript("Done.", is_final=False),
        AudioOut(b"\x00"),
        TurnComplete(),
    )


def test_parse_empty_message_yields_nothing() -> None:
    assert parse_server_message(types.LiveServerMessage()) == ()


def test_connect_config_enables_compression_resumption_and_transcription() -> None:
    tool = ToolSpec("recall", "d", {"type": "object", "properties": {}, "required": []})
    config = build_connect_config("be kind", (tool,), voice="Kore", resume_handle="h9")
    assert config.response_modalities == [types.Modality.AUDIO]
    assert config.context_window_compression is not None
    assert config.session_resumption is not None
    assert config.session_resumption.handle == "h9"
    assert config.input_audio_transcription is not None
    assert config.output_audio_transcription is not None
    assert config.tools is not None
