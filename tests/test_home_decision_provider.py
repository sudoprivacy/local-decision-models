import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "preview", Path(__file__).resolve().parents[1] / "scripts/home_decision_provider.py"
)
preview = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview)


def test_decision_uses_current_text_verbatim():
    assert (
        preview.last_user_text(
            [
                {"role": "user", "content": "旧请求"},
                {"role": "assistant", "content": "旧建议"},
                {"role": "user", "content": [{"type": "text", "text": "这次开灯"}]},
            ]
        )
        == "这次开灯"
    )


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "tool", "content": "on"}],
        [{"role": "user", "content": [{"type": "image_url"}]}],
        [{"role": "user", "content": [{"type": "text", "text": "开灯"}, {"type": "text"}]}],
        [{"role": "user", "content": "a" * 513}],
    ],
)
def test_unusable_turn_rejected(messages):
    with pytest.raises(ValueError):
        preview.last_user_text(messages)
