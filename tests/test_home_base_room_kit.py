"""Use synthetic upstream weights to check the full private room kit."""

import json
from copy import deepcopy

import pytest
from test_home_base_effect_pair import pair as pair_fixture
from test_home_base_request_kit import contact as contact_fixture
from test_home_base_request_kit import panel as panel_fixture
from test_home_base_request_kit import planner as planner_fixture
from test_home_base_request_kit import prepared as prepared_fixture
from test_home_base_request_kit import record

contact, panel, planner, prepared, pair = (
    contact_fixture,
    panel_fixture,
    planner_fixture,
    prepared_fixture,
    pair_fixture,
)


def package(source, effects, count=True):
    import home_base_room_kit as kit

    upstream, model, inner, pin, rev, members = source
    parent = upstream.seal(model, inner, pin, rev, members, check_count=count)
    root = inner.parent / "room"
    root.mkdir()
    inner.rename(root / "request")
    checkpoints = tuple(effects[1](i, "other") for i in (4, 5))
    return kit, model, root, parent, checkpoints


def test_seal_requires_counted_review(prepared, pair):
    kit, model, root, parent, checks = package(prepared, pair, False)
    with pytest.raises(ValueError, match="invalid_amount_parent"):
        kit.seal(model, root, parent, checks)
    assert [f.name for f in root.iterdir()] == ["request"]


def test_recheck_before_loading_any_runtime(prepared, pair, monkeypatch):
    kit, model, root, parent, checks = package(prepared, pair)
    monkeypatch.setattr(kit.room.kit.base.replay, "runtime", lambda *_: pytest.fail("9B loaded"))
    with pytest.raises(ValueError, match="duplicate_effect_model"):
        kit.seal(model, root, parent, (checks[0], checks[0]))
    pin = kit.seal(model, root, parent, checks)
    info = kit.verify(model, root, pin)
    assert info["parent"] == parent and info["digest"] == pin
    assert info["effect_reviewers"] == 2 and info["check_count"] is True
    assert info["device_commands"] == 0 and str(root) not in str(info)
    with pytest.raises(ValueError, match="room_digest_mismatch"):
        kit.load(model, root, "0" * 64)
    unexpected = root / "unexpected"
    unexpected.touch()
    with pytest.raises(ValueError, match="invalid_room_inventory"):
        kit.load(model, root, pin)
    unexpected.unlink()
    marker = root / "room.json"
    original = marker.read_bytes()
    meta = json.loads(original)
    meta["runtime"] = {}
    marker.write_bytes(kit.encoded(meta))
    with pytest.raises(ValueError, match="room_runtime_mismatch"):
        kit.load(model, root, kit.sha(marker.read_bytes()))
    marker.write_bytes(original)
    for target in [root / "effect0.safetensors", root / "request" / "request.json"]:
        raw = target.read_bytes()
        target.write_bytes(raw + b" ")
        with pytest.raises(ValueError):
            kit.load(model, root, pin)
        target.write_bytes(raw)
    assert kit.verify(model, root, pin) == info


def test_scores_once_and_rechecks_the_exact_timing_batch(prepared, pair, monkeypatch):
    kit, model, root, parent, checks = package(prepared, pair)
    pin = kit.seal(model, root, parent, checks)
    initializations, calls = [], []
    rec = record()
    rec["snapshot"]["devices"].append(dict(label="乙灯", product_type=3, state={}))
    rec["text"] = "等二十秒打开甲灯，乙灯别动"
    original = deepcopy(rec)

    def runtime(base, adapter, training):
        initializations.append((base, adapter))

        def score(rows):
            calls.append(deepcopy(rows))
            if len(rows) == 2:
                return [[1 / len(q["options"])] * len(q["options"]) for _, q in rows], 5
            qs = kit.room.replay.questions(rec, final_state=True)
            assert rows == [(q["state"], q["question"]) for q in qs]
            return [
                [float(c == code) for c in q["codes"]]
                for q, code in zip(qs, ("stop", "stop", "stop", "hold"), strict=True)
            ], 7

        return score

    monkeypatch.setattr(kit.room.kit.base.replay, "runtime", runtime)
    submit = kit.load(model, root, pin)
    result = submit(rec)
    assert initializations == [(model, root / "request" / "planner" / "core" / "adapter")]
    assert len(calls) == 1 and len(calls[0]) == 4 and rec == original
    assert result.receipt["plan"]["route"] == "stop" and not result.receipt["plan"]["executed"]
    assert result.timing is None and len(result.binding) == 64
    assert rec["text"] not in repr(result)

    actual = kit.amounts.build

    def extra(score, *args):
        def run(r):
            answer = actual(score, *args)(r)
            _, ms = kit.duration.timing_vote(kit.amounts._input(r), r["text"], score)
            answer["plan"]["inference_ms"] += ms
            return answer

        return run

    monkeypatch.setattr(kit.amounts, "build", extra)
    measured = submit(rec)
    assert measured.timing["questions"] == calls[-1] and measured.timing["ms"] == 5
    assert measured.binding != result.binding and measured.receipt["plan"]["inference_ms"] == 12
    assert [len(c) for c in calls] == [4, 4, 2]
    assert all(s["用户原话"] == rec["text"] for c in calls for s, _ in c)

    def broken(score, *args):
        def run(r):
            extra(score, *args)(r)
            score([])

        return run

    monkeypatch.setattr(kit.amounts, "build", broken)
    with pytest.raises(ValueError, match="unexpected_room_retry"):
        submit(rec)
    assert [len(c) for c in calls[-2:]] == [4, 2]
    monkeypatch.setattr(kit.amounts, "build", lambda score, *_: lambda r: score([]))
    with pytest.raises(ValueError, match="unexpected_room_questions"):
        submit(rec)
    assert len(calls) == 6
