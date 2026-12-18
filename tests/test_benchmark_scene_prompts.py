from copy import deepcopy

import pytest

from scripts.benchmark_scene_prompts import compact_steps, compare, samples
from scripts.home_registered_scene import scene_step_options, validate_scene_steps


def test_compact_inputs_preserve_device_and_wording():
    examples = list(samples())
    assert len(examples) == 20
    for _, text, frame, expected in examples:
        validate_scene_steps(frame)
        before = deepcopy(frame)
        for i, ((state, _, options), (_, _, old)) in enumerate(zip(
                compact_steps(text, frame), scene_step_options(text, frame), strict=True)):
            step = frame["steps"][i]
            assert list(options) == list(old)
            assert list(state.values()) == [text, frame["scene"]["name"], frame["scene"]["description"],
                                            step["label"], step["property"], step["channel"], step["before"], step["goal"]]
            if expected:
                assert expected[i]["action"] in options
                assert expected[i] == dict(step, action=expected[i]["action"])
        assert frame == before


def fixture_reply(frame):
    return {"mode": "advice", "executed": False, "observed_at": frame["observed_at"],
            "revision": frame["revision"], "scene_id": frame["scene"]["id"], "inference_ms": 45,
            "steps": [dict(step, action="clarify") for step in frame["steps"]]}


def test_alternation_and_no_credit_for_an_abstention():
    rows = []
    def request(builder, raw, frame):
        return fixture_reply(frame), [(1, 55)] * len(frame["steps"])
    compare(request, rows.append)
    assert len(rows) == 42
    assert all(t["same"] and not t["executed"] for t in rows)
    assert all(t["results"]["old"]["exact"] is False for t in rows if t["group"] != "passive")
    assert all(t["results"]["compact"]["exact"] is None for t in rows if t["group"] == "passive")
    assert all(list(x["results"]) == list(reversed(y["results"])) for x, y in zip(rows[2:22], rows[22:], strict=True))


@pytest.mark.parametrize("field", ["revision", "observed_at", "scene_id", "executed", "mode", "steps", "batch"])
def test_rejects_unverifiable_replies(field):
    def invalid(builder, raw, frame):
        reply = fixture_reply(frame)
        if field == "steps":
            reply["steps"][0]["label"] = "other"
        elif field != "batch":
            reply[field] = "unknown"
        return reply, [(len(frame["steps"]), 64)] if field == "batch" else [(1, 6)] * len(frame["steps"])
    with pytest.raises(ValueError):
        compare(invalid, lambda x: None)
