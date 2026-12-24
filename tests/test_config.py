from pathlib import Path

import pytest

from nova_avatar.config import Settings, detect_capabilities

# No local models unless a test asks: the defaults point at models/, which exists only on
# machines that ran `make install`, and tests must not depend on that.
NO_LOCAL_MODELS: dict[str, object] = {
    "local_vlm_path": None,
    "kokoro_model_path": None,
    "kokoro_voices_path": None,
    "whisper_model_path": None,
    "nepali_voices": {},
}


def make_settings(**values: object) -> Settings:
    return Settings(_env_file=None, **{**NO_LOCAL_MODELS, **values})  # pyright: ignore[reportCallIssue]


def test_model_paths_default_to_the_models_folder() -> None:
    settings = Settings(_env_file=None)  # pyright: ignore[reportCallIssue]
    assert settings.kokoro_model_path == Path("models/kokoro/kokoro-v1.0.int8.onnx")
    assert settings.whisper_model_path == Path("models/whisper/ggml-large-v3-turbo-q5_0.bin")


def test_capabilities_report_no_gemini_when_key_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = make_settings(database_path=tmp_path / "n.db")
    assert detect_capabilities(settings).has_gemini is False


def test_capabilities_report_gemini_when_key_present() -> None:
    settings = make_settings(GEMINI_API_KEY="k")
    assert detect_capabilities(settings).has_gemini is True


def test_capabilities_report_missing_local_file_as_unavailable(tmp_path: Path) -> None:
    settings = make_settings(
        kokoro_model_path=tmp_path / "absent.onnx",
        kokoro_voices_path=tmp_path / "absent.bin",
    )
    assert detect_capabilities(settings).has_kokoro is False


def test_capabilities_report_existing_local_files_as_available(tmp_path: Path) -> None:
    model, voices = tmp_path / "m.onnx", tmp_path / "v.bin"
    model.write_bytes(b"x")
    voices.write_bytes(b"x")
    settings = make_settings(kokoro_model_path=model, kokoro_voices_path=voices)
    assert detect_capabilities(settings).has_kokoro is True


def test_secret_is_not_rendered_in_repr() -> None:
    settings = make_settings(GEMINI_API_KEY="sk-test-123")
    assert "sk-test-123" not in repr(settings)


def test_collects_rotation_keys_in_order_across_spellings() -> None:
    settings = make_settings(GEMINI_API_KEY="a", GEMINI_API_KEY2="b", GEMINI_APIKEY3="c")
    assert [key.get_secret_value() for key in settings.gemini_api_keys()] == ["a", "b", "c"]


def test_rotation_keys_skip_blanks_and_duplicates() -> None:
    settings = make_settings(GEMINI_API_KEY=" ", GEMINI_API_KEY_2="b", GEMINI_API_KEY3="b")
    assert [key.get_secret_value() for key in settings.gemini_api_keys()] == ["b"]


def test_capabilities_report_gemini_when_only_a_rotation_key_is_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = make_settings(GEMINI_APIKEY3="c")
    assert detect_capabilities(settings).has_gemini is True


def test_rotation_secrets_are_not_rendered_in_repr() -> None:
    settings = make_settings(GEMINI_API_KEY2="sk-second-456")
    assert "sk-second-456" not in repr(settings)
