"""Synthetic, advice-only room contrasts. No runtime or field endpoint."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from test_home_base_contact_kit import contact as contact_fixture
from test_home_base_goal_replay import _mock, _scored
from test_home_base_release_audit import trio, votes
from test_home_base_withdrawal_review import group

contact = contact_fixture


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_room_trial

    return home_base_room_trial


def _engine(trial, monkeypatch, kit_data, kind=1):
    kit, training, inputs = kit_data
    raw = kit.pack(training, **inputs)
    w = trial.intent.edits
    labels, _, outputs = trio(trial.audit)
    record = labels[0]["record"]
    trace = _scored(trial.replay, labels[0], votes(trial.audit, labels)[1][0])
    overrides = _mock(trial.replay, monkeypatch, record, outputs[0])
    edits = {}
    for name, version, choice in (("order", w.VERSION, 2), ("kind", w.KIND_VERSION, kind)):
        for i, model in enumerate(group(w, version, choice)):
            edits[f"{name}{i}"] = model
    review = trial.build(raw, kit.sha(raw), training, edits=edits, purpose=None, effects=overrides["effects"])
    return review, record, trace, outputs[0]


@pytest.mark.parametrize("kind", [0, 1, 2])
def test_only_one_original_batch(trial, contact, monkeypatch, kind):
    review, record, trace, reference = _engine(trial, monkeypatch, contact, kind)
    calls = []

    def score(pairs):
        calls.append(pairs)
        assert all(s["用户原话"] == record["text"] for s, _ in pairs)
        return [v for _, v in trace["votes"]], trace["ms"]

    result = review(record, score=score)
    assert len(calls) == 1
    assert result == review(record, trace=trace)
    assert result.trace == trace
    assert len(result.binding) == 64 and len(set(result.stages)) == 3
    plan = result.receipt["plan"]
    assert plan["mode"] == "advice" and plan["executed"] is False
    if kind == 0:
        assert plan["route"] == "stop" and not plan["steps"]
    else:
        assert plan == reference["plan"]
        assert result.receipt["withdrawn"] == (["灰灯"] if kind == 2 else [])
    with pytest.raises(ValueError, match="one_score_source"):
        review(record)
    with pytest.raises(ValueError, match="one_score_source"):
        review(record, score=score, trace=trace)
    assert len(calls) == 1
    trace["h"] = "c" * 64
    with pytest.raises(ValueError, match="wrong_lamp_goal_trace"):
        review(record, trace=trace)


def test_weights_checked_before_use(trial, contact):
    kit, training, inputs = contact
    raw = kit.pack(training, **inputs)
    with pytest.raises(ValueError, match="untrusted_contact"):
        trial.build(raw + b"x", kit.sha(raw), training, edits={}, purpose=None, effects=None)


def _pair(t, *, text="请把隔壁小屋的青灯打开，灰灯关掉", room="小屋"):
    labels, old, new = trio(t.audit)
    local = labels[2]
    local.update(metric="plan", contrast=None)
    away = deepcopy(local)
    away["record"].update(text=text, room=room, registered_rooms=[room])
    away["expected"] = dict(route="stop", steps=[], preserve=[])
    c = t.audit.coverage
    wrong = deepcopy(new[2])
    wrong["record"] = t.sha(t.encoded(away["record"]))
    wrong["plan"]["request_binding"] = c.turn.binding(c._input(away["record"]), text)
    stop = deepcopy(wrong)
    stop["plan"].update(route="stop", steps=[])
    return [local, away], [old[2], wrong], [new[2], stop]


def test_pairs_require_both_complete_plans_and_exclude_private_text(trial):
    labels, a, b = _pair(trial)
    out = trial.audit_pairs(labels, a, b)
    p = out["paired"]
    assert p["before_both"] == p["before_local"] == 0
    assert p["after_both"] == p["after_local"] == p["pairs_fixed"] == 1
    assert p["before_proposed_away"] == p["after_stopped_away"] == 1
    assert p["pairs_lost"] == p["new_remote_write"] == 0
    reverse = trial.audit_pairs(labels, b, a)["paired"]
    assert reverse["pairs_lost"] == reverse["new_remote_write"] == reverse["local_lost"] == 1
    b[1]["plan"]["route"] = "mentor"
    result = trial.audit_pairs(labels, a, b)["paired"]
    assert result["after_referred_away"] == 1
    assert result["after_both"] == result["after_stopped_away"] == result["after_proposed_away"] == 0
    for hidden in ("小屋", "青灯", "灰灯", a[0]["record"]):
        assert hidden not in json.dumps(out, ensure_ascii=False)


def test_do_not_reuse_an_export_or_replace_its_goal(trial):
    rows = _pair(trial)
    with pytest.raises(ValueError, match="incomplete_room_pair"):
        trial.audit_pairs(*(items[:1] for items in rows))
    with pytest.raises(ValueError, match="duplicate_room_request"):
        trial.audit_pairs(*(items + items for items in rows))
    with pytest.raises(ValueError, match="invalid_room_pair_goals"):
        trial.audit_pairs(*(items[::-1] for items in rows))
    rows[0][0]["metric"] = "intent"
    with pytest.raises(ValueError, match="incompatible_room_pair"):
        trial.audit_pairs(*rows)


@pytest.mark.parametrize(
    "options,issue",
    [
        ({"text": "隔壁灰灯关掉，打开青灯"}, "different_place_targets"),
        ({"text": "隔壁打开青灯，灰灯关掉，青灯要亮"}, "different_place_targets"),
        ({"room": "山房"}, "incompatible_room_pair"),
    ],
)
def test_fixed_room_and_every_mention(trial, options, issue):
    with pytest.raises(ValueError, match=issue):
        trial.audit_pairs(*_pair(trial, **options))


def test_power_stages_distinguish_overblocking_from_cross_room_proposals(trial):
    from test_home_base_release_audit import trace

    labels, a, b = _pair(trial)
    a[0] = deepcopy(b[0])
    a[0]["plan"].update(route="stop", steps=[])
    raw = [trace(trial.audit, row, ["pair", "on", "off", "named_now"]) for row in labels]
    traces = [_scored(trial.replay, row, tr) for row, tr in zip(labels, raw, strict=True)]
    out = trial.power_stages(labels, a, b, traces)
    assert out["local_power"]["before"]["correct_withheld"] == 1
    assert out["local_power"]["after"]["correct_withheld"] == 0
    assert out["remote_power"] == dict(requests=1, draft_write=1, before_write=1, after_write=0)
    with pytest.raises(ValueError, match="mismatched_score_receipt"):
        trial.power_stages(labels, a, b, raw)
    with pytest.raises(ValueError, match="mismatched_score_receipt"):
        trial.power_stages(labels, a, b, traces[::-1])
    b[1]["plan"]["inference_ms"] += 1
    with pytest.raises(ValueError, match="invalid_score_receipt"):
        trial.power_stages(labels, a, b, traces)


def test_masked_clones_do_not_count_as_new_rooms(trial):
    rows = _pair(trial)
    labels, a, b = deepcopy(rows)
    for i, label in enumerate(labels):
        record = label["record"]
        record.update(room="新房", registered_rooms=["新房"])
        for receipt in (a[i], b[i]):
            receipt["record"] = trial.sha(trial.encoded(record))
            c = trial.audit.coverage
            receipt["plan"]["request_binding"] = c.turn.binding(c._input(record), record["text"])
    with pytest.raises(ValueError, match="duplicate_place_example"):
        trial.audit_pairs(rows[0] + labels, rows[1] + a, rows[2] + b)
