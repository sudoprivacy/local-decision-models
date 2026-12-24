"""The pinned office fast path must leave multimodal and provider policy intact."""

import sys
from hashlib import sha256
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "office-windows"))
import office_text_blocks as release  # noqa: E402

fs = pytest.importorskip("deepagents.middleware.filesystem")
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402


@pytest.fixture
def portable(monkeypatch):
    packages = Path(fs.__file__).parents[2]
    assert packages.name == "packages"
    monkeypatch.setattr(sys, "executable", str(packages.parent / "runtime" / "python.exe"))
    original = fs._scrub_message_multimodal_content
    monkeypatch.setattr(fs, "_scrub_message_multimodal_content", original)
    return original


def install():
    exec(release.block(), {"__name__": "test_worker"})
    return fs._scrub_message_multimodal_content


def test_scope_and_launcher_integrity(monkeypatch):
    source = b"if True:\n" + release.ANCHOR
    monkeypatch.setattr(release, "BASE_SHA", sha256(source).hexdigest())
    result = release.build(source)
    assert result.startswith(source)
    assert result.count(b"def _office_plain_messages") == 1
    with pytest.raises(ValueError):
        release.build(result)
    doubled = source + release.ANCHOR
    monkeypatch.setattr(release, "BASE_SHA", sha256(doubled).hexdigest())
    with pytest.raises(ValueError):
        release.build(doubled)


@pytest.mark.parametrize("key", list(release.FILES))
def test_modified_installation_is_not_patched(portable, monkeypatch, key):
    monkeypatch.setitem(release.FILES, key, "0" * 64)
    with pytest.raises(RuntimeError, match="dependency"):
        install()
    assert fs._scrub_message_multimodal_content is portable


def test_existing_override_is_preserved(portable, monkeypatch):
    def custom(*args, **kwargs):
        raise AssertionError

    monkeypatch.setattr(fs, "_scrub_message_multimodal_content", custom)
    with pytest.raises(RuntimeError, match="conversion"):
        install()
    assert fs._scrub_message_multimodal_content is custom


def test_exact_text_does_not_call_the_block_translators(portable, monkeypatch):
    from langchain_core.messages.block_translators import langchain_v0

    fast = install()
    seen = []
    fn = langchain_v0._convert_v0_multimodal_input_to_v1

    def count(blocks):
        seen.append(len(blocks))
        return fn(blocks)

    monkeypatch.setattr(langchain_v0, "_convert_v0_multimodal_input_to_v1", count)
    msg = HumanMessage(content="开灯")
    config = dict(profile={}, tolerates_non_pdf_files=False)
    assert portable(msg, **config) is msg
    assert seen == [1]
    assert fast(msg, **config) is msg
    assert seen == [1]
    msg.content = [{"type": "text", "text": "开灯"}]
    assert fast(msg, **config) is msg
    assert seen == [1, 1]


def test_recheck_current_content_and_overridden_property(portable, monkeypatch):
    fast = install()
    with pytest.raises(RuntimeError):
        install()
    messages = [HumanMessage(content=text) for text in ("", "开灯", '{"type":"image"}', "😀" * 300)]
    config = dict(profile={"image_inputs": False}, tolerates_non_pdf_files=False)
    seen = []
    original = HumanMessage.content_blocks
    for msg in messages:
        assert portable(msg, **config) is msg and fast(msg, **config) is msg
    msg = messages[1]
    msg.content = [{"type": "image", "url": "https://example.invalid/image"}]
    assert fast(msg, **config) == portable(msg, **config)
    assert fast(msg, **config) is not msg
    monkeypatch.setattr(
        HumanMessage, "content_blocks", property(lambda m: seen.append(m) or original.fget(m))
    )
    assert fast(messages[0], **config) is messages[0]
    assert seen == messages[:1]


@pytest.mark.parametrize("accept", [True, False])
def test_mixed_messages_match_provider_policy(portable, accept):
    class ProviderMessage(HumanMessage):
        @property
        def content_blocks(self):
            return [{"type": "image", "url": "https://example.invalid/custom"}]

    fast = install()
    inputs = [
        AIMessage(content="ok"),
        ProviderMessage(content="custom"),
        HumanMessage(content=[{"type": "image", "url": "https://example.invalid/image"}]),
        HumanMessage(content=[{"type": "text", "text": "test"}, {"type": "audio", "base64": "AQI="}]),
        HumanMessage(content=[{"type": "file", "mime_type": "application/pdf", "base64": "AQI="}]),
        HumanMessage(content=[{"type": "file", "mime_type": "text/plain", "base64": "AQI="}]),
        ToolMessage(content=[{"type": "image", "base64": "AQI="}], tool_call_id="tool"),
        ToolMessage(content="text", tool_call_id="tool"),
    ]
    config = dict(
        profile={"image_inputs": accept, "pdf_inputs": accept, "audio_inputs": accept},
        tolerates_non_pdf_files=accept,
    )
    for msg in inputs:
        before = msg.model_copy(deep=True)
        actual, expected = fast(msg, **config), portable(msg, **config)
        assert actual == expected and (actual is msg) == (expected is msg)
        assert msg == before
    if not accept:
        assert fast(inputs[1], **config) is not inputs[1]
