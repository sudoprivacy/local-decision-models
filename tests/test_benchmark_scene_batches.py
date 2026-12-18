from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.benchmark_scene_batches import compare, departure
from scripts.home_registered_scene import validate_scene_steps


def test_rotation_and_actions():
    engine = SimpleNamespace(max_batch_size=4, model=Mock())
    rows = []
    frame, expected = departure()
    validate_scene_steps(frame)
    assert len(frame["steps"]) == 15
    assert all({**step, "action": wanted["action"]} == wanted
               for step, wanted in zip(frame["steps"], expected, strict=True))

    def request(body, text):
        assert body == frame and text
        hook = engine.model.register_forward_pre_hook.call_args.args[0]
        size = engine.max_batch_size
        for start in range(0, 15, size):
            hook(None, (), {"input_ids": SimpleNamespace(shape=(min(size, 15 - start), 204))})
        return dict(scene_id=body["scene"]["id"], revision=body["revision"], observed_at=body["observed_at"],
                    steps=expected, inference_ms=1, executed=False)

    compare(engine, request, rows.append)
    assert engine.max_batch_size == 4
    engine.model.register_forward_pre_hook.return_value.remove.assert_called_once()
    assert len(rows) == 24 and all(r["correct"] and r["same"] for r in rows)
    for size in (4, 8, 15):
        timed = [r for r in rows if not r["warmup"] and r["batch"] == size]
        assert len(timed) == 6
        assert all(len(r["shapes"]) == (15 + size - 1) // size for r in timed)


def test_exception_releases_hook_and_resets_batch():
    engine = SimpleNamespace(max_batch_size=4, model=Mock())
    with pytest.raises(RuntimeError, match="stopped"):
        compare(engine, Mock(side_effect=RuntimeError("stopped")), Mock())
    engine.model.register_forward_pre_hook.return_value.remove.assert_called_once()
    assert engine.max_batch_size == 4
