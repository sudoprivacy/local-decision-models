from hashlib import sha256
from unittest.mock import Mock

import numpy as np
import pytest
from home_action_completeness import load_task_views
from home_room_selection import select_power_group


def store(tmp_path, *, n=4096, dtype=np.float64, last=3):
    paths = []
    digests = []
    for i in (1, 2, last):
        p = tmp_path / f"projection-{i}.npz"
        np.savez(p, center=np.zeros(n, dtype=dtype), weight=np.full(n, i, dtype=dtype))
        paths.append(p)
        digests.append(sha256(p.read_bytes()).hexdigest())
    return paths, digests


def test_load_pins_all_views_in_order(tmp_path):
    paths, digests = store(tmp_path)
    views = load_task_views(paths, digests)
    assert [v[1][0] for v in views] == [1, 2, 3]
    assert all(not a.flags.writeable for view in views for a in view)
    for inputs in ((paths, digests[::-1]), (paths[:-1], digests), (paths, []), (paths, digests[:1] * 3)):
        with pytest.raises(ValueError):
            load_task_views(*inputs)


@pytest.mark.parametrize("invalid", [{"n": 64}, {"dtype": np.float32}, {"last": 0}, {"last": np.nan}])
def test_invalid_channel_projections_rejected(tmp_path, invalid):
    with pytest.raises(ValueError):
        load_task_views(*store(tmp_path, **invalid))


ROOM = {"devices": [
    {"label": label, "product_type": 7, "online": True, "state": {"channel_power": {"1": False, "2": True}}}
    for label in ("A", "B")
]}
PROPOSAL = {"target": "A", "action": "close_contact", "room_contact": {"channel": 1, "before": False, "goal": True}}


def group(review, **kwargs):
    flags = dict(device_class="relay", review_all_lamps=True, member_batch=Mock(), use_member_direction=True)
    flags.update(kwargs)
    return select_power_group(" 原话 ", ROOM, Mock(return_value=("clarify", 5)), channel_review=review, **flags)


def test_callback_only_for_reviewable_group_abstention():
    review = Mock(return_value=({**PROPOSAL, "other_field": 1}, 7))
    assert group(None)["action"] == "clarify"
    for key in ("use_member_direction", "review_all_lamps", "member_batch"):
        assert group(review, **{key: False})["action"] == "clarify"
    assert group(review, device_class="lamp")["action"] == "clarify"
    review.assert_not_called()
    assert group(review) == {**PROPOSAL, "inference_ms": 12}
    review.assert_called_once_with(" 原话 ", ROOM, "relay")
    assert group(Mock(return_value=(None, 17))) == {"target": "clarify", "action": "clarify", "inference_ms": 22}
    with pytest.raises(ValueError):
        group(Mock(return_value=({**PROPOSAL, "target": "C"}, 5)))


def test_no_fallback_after_accepted_group_or_failed_group_verification():
    review = Mock(side_effect=AssertionError("Unexpected channel review"))
    for verdict, expected in (("different", "clarify"), ("exact", "close_contact")):
        choose = Mock(side_effect=[("全部双路继电器", 1), (verdict, 2), ("close_contact", 3)])
        plan = select_power_group("测试", ROOM, choose, device_class="relay", member_batch=Mock(),
                                  review_all_lamps=True, use_member_direction=True, channel_review=review)
        assert plan["action"] == expected
    review.assert_not_called()


def test_provider_rejects_unpaired_configuration():
    from types import SimpleNamespace

    from home_decision_provider import Scorer

    for key in ("channel_review", "channel_review_sha256", "lamp_task_veto", "lamp_task_veto_sha256",
                "lamp_object_review", "lamp_object_review_sha256", "named_lamp_task", "named_lamp_task_sha256"):
        option = {key: ["a", "b", "c"]}
        with pytest.raises(ValueError, match="Task review needs"):
            Scorer(SimpleNamespace(**option))


def test_raw_turn_and_snapshot_pass_through_only_for_immediate_operate(monkeypatch):
    from home_room_request_purpose import select_purpose_action

    room = {"devices": ROOM["devices"], "observed_at": "2026-12-17T08:00:00Z"}
    handoff = Mock()
    called = Mock(return_value={"target": "A", "action": "clarify", "inference_ms": 10})
    monkeypatch.setattr("home_room_request_purpose.select_room_action", called)
    for purpose in ("operate", "read", "hold"):
        called.reset_mock()
        select_purpose_action(" 原话 ", room, [], None, Mock(return_value=(purpose, 17)),
                              ground_panel=True, channel_review=handoff)
        if purpose == "hold":
            called.assert_not_called()
        else:
            assert called.call_args.args[:2] == (" 原话 ", room)
            assert called.call_args.kwargs.get("channel_review") is (handoff if purpose == "operate" else None)
