"""Positive target-set review and multi-catalog local Pro LAN rehearsals."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from ldm import home_base as h
from ldm.contracts import DomainError
from ldm.home_base_yeelight import _proposal


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_catalog_rehearsal as lab
    import home_base_pair_targets as targets

    return lab, targets


def specimen(api, *, steps=("off", "on"), text="请关壁灯83，开壁灯8", additions=()):
    lab, targets = api
    import home_base_turn as turn

    names = ("壁灯83", "壁灯8")
    room = h.Room(
        "音乐室",
        tuple(h.Device(name, "lamp") for name in (names[1], "工作灯", names[0], *additions))
        + (h.Device("卷帘", "curtain"),),
    )
    assert lab.room_pair(room, text) == names
    keep = tuple(n for n, op in zip(names, steps, strict=True) if op == "preserve")
    ops = tuple((n, op) for n, op in zip(names, steps, strict=True) if op != "preserve")
    b = turn.binding(room, text)
    plan = _proposal(room, text, h.Decision("write", ops, keep), 12, (), turn.VERSION, b)
    values = {
        "用途": "操作",
        "范围": "本房两灯",
        "约束": "独立",
        **{
            n: {"off": "关闭", "on": "打开", "preserve": "保留", "brightness:49": "亮度49%"}[op]
            for n, op in zip(names, steps, strict=True)
        },
        targets.TARGET: targets.BOTH if not keep else ops[0][0],
    }
    review = dict(
        request_binding=b,
        question_sha256=targets.base.digest(targets.question(text, names)),
        raw=json.dumps(values, ensure_ascii=False),
        elapsed_ms=610,
    )
    return [room, text, plan, review]


def test_target_field_after_each_action_and_version_pin(api):
    lab, t = api
    from home_base_pair_methods import EXPLAINED_VERSION, reviewer

    room, text, plan, review = specimen(api)
    names = lab.room_pair(room, text)
    prompt, source, schema, _ = reviewer(t.VERSION).question(text, names)
    assert json.loads(source) == {"用户原话": text, "本房灯名": list(names)}
    assert list(schema["properties"])[-3:] == [*names, t.TARGET]
    assert schema["required"] == list(schema["properties"])
    assert all(label in prompt for label in (t.NONE, t.BOTH, t.UNKNOWN))
    with pytest.raises(ValueError, match="wrong_catalog_review"):
        lab.rehearse_pair(room, text, plan, review, version=EXPLAINED_VERSION)
    for reserved in (t.TARGET, t.BOTH, t.NONE, t.UNKNOWN):
        with pytest.raises(ValueError, match="ambiguous_target_pair"):
            t.question(f"打开{reserved}并且关闭灯泡", (reserved, "灯泡"))


@pytest.mark.parametrize("wrong", ["壁灯83", "壁灯8", "本次不操作", "无法确定"])
def test_a_scope_conflict_cannot_drop_a_step(api, wrong):
    lab, t = api
    args = specimen(api)
    row = json.loads(args[-1]["raw"])
    row[t.TARGET] = wrong
    args[-1]["raw"] = json.dumps(row)
    report = lab.rehearse_pair(*args, version=t.VERSION)
    assert not report["agreement"] and report["withheld"] == 4 and report["mock_packets"] == 0


@pytest.mark.parametrize(
    "change", [{"用途": "停"}, {"范围": "其他"}, {"约束": "受限"}, {"壁灯8": "不明"}, {"壁灯8": "关闭"}]
)
def test_limits_and_action_disagreement_never_project(api, change):
    lab, t = api
    args = specimen(api)
    args[-1]["raw"] = json.dumps({**json.loads(args[-1]["raw"]), **change})
    assert lab.rehearse_pair(*args, version=t.VERSION)["withheld"] == 4


def test_validate_both_answers_before_opening_fixture(api, monkeypatch):
    lab, t = api
    monkeypatch.setattr(lab, "_LampFixture", lambda *_: pytest.fail("invalid review reached mock"))
    args = specimen(api)
    raw = args[-1]["raw"]
    for invalid in (
        None,
        "{}",
        '{"用途":"停",' + raw[1:],
        raw.replace("关闭", "断开"),
        raw.replace("本次立即操作的灯", "意图"),
    ):
        args[-1]["raw"] = invalid
        with pytest.raises(ValueError):
            lab.rehearse_pair(*args, version=t.VERSION)
    args[-1]["raw"] = raw
    args[2]["executed"] = True
    with pytest.raises(ValueError, match="invalid_bound_advice"):
        lab.rehearse_pair(*args, version=t.VERSION)


@pytest.mark.parametrize(
    "steps,text,counts",
    [
        (("off", "on"), "请关壁灯83，开壁灯8", (3, 1, 1, 0)),
        (("off", "off"), "壁灯83和壁灯8都关掉", (3, 1, 1, 0)),
        (("on", "preserve"), "开壁灯83，壁灯8算了", (2, 0, 2, 0)),
        (("preserve", "off"), "别动壁灯83，关掉壁灯8", (2, 0, 2, 0)),
        (("brightness:49", "off"), "壁灯83调到49%，关壁灯8", (2, 1, 0, 2)),
    ],
)
def test_rehearse_unequal_numbered_names_and_restore_all(api, steps, text, counts):
    lab, t = api
    args = specimen(api, steps=steps, text=text, additions=("工作灯东", "阅读灯"))
    copy = deepcopy(args)
    result = lab.rehearse_pair(*args, version=t.VERSION)
    changed, two, already, dark = counts
    assert result == dict(
        agreement=True,
        configurations=4,
        mock_changed=changed,
        two_changed=two,
        already_at_goal=already,
        level_requires_power=dark,
        withheld=0,
        mock_packets=2 * changed,
        physical_commands_sent=0,
    )
    assert args == copy


def test_rehearsal_catches_unrelated_lamp_state_change(api, monkeypatch):
    lab, t = api
    original = lab._LampFixture.respond

    def disturb(self, request):
        reply = original(self, request)
        if request["method"] == "gateway_set.prop":
            self.nodes[1]["params"]["ct"] += 1
        return reply

    monkeypatch.setattr(lab._LampFixture, "respond", disturb)
    with pytest.raises(DomainError, match="mock_room_readback_mismatch"):
        lab.rehearse_pair(*specimen(api), version=t.VERSION)


def streams(api, path, *, repeat=False, missing=False):
    from home_base_prepare import encoded, sha
    from home_base_scope_trial import TRIAL

    room, text, plan, review = specimen(api)
    source = dict(
        room=room.name,
        text=text,
        snapshot={
            "devices": [
                dict(label=d.name, product_type=3 if d.kind == "lamp" else 6, state={}) for d in room.devices
            ]
        },
    )
    files = []
    for key, row in (("inputs", source), ("proposals", dict(trial=TRIAL, plan=plan)), ("reviews", review)):
        data = encoded(row) + b"\n"
        if repeat:
            data += data
        if missing and key == "reviews":
            data = encoded(dict(row, raw=None)) + b"\n"
        target = path / key
        target.write_bytes(data)
        files.append((target, sha(data)))
    return files


def test_private_batch_aggregates_without_room_identifiers(api, tmp_path):
    lab, t = api
    files = streams(api, tmp_path)
    result = lab.run_batch(*files, version=t.VERSION)
    assert result["cases"] == 1 and result["counts"]["agreement"] == 1
    assert result["counts"]["mock_packets"] == 6 and result["counts"]["physical_commands_sent"] == 0
    assert "壁灯" not in str(result) and "音乐室" not in str(result)
    with pytest.raises(ValueError, match="wrong_catalog_review"):
        lab.run_batch(*files, version=t.base.VERSION)


def test_repeated_or_missing_data_rejected_before_first_socket(api, tmp_path, monkeypatch):
    lab, t = api
    monkeypatch.setattr(lab, "_LampFixture", lambda *_: pytest.fail("invalid batch reached mock"))
    for arg in ("repeat", "missing"):
        with pytest.raises(ValueError, match="missing_or_repeated_pair"):
            lab.run_batch(*streams(api, tmp_path, **{arg: True}), version=t.VERSION)
    files = streams(api, tmp_path)
    files[-1][0].write_bytes(b"{}")
    with pytest.raises(ValueError, match="wrong_private_fixture"):
        lab.run_batch(*files, version=t.VERSION)


@pytest.mark.parametrize(
    "second, blocked", [((12, 15), True), ((12, 14), False), ((7, 8), False), (None, False)]
)
def test_extra_review_requires_exact_span_with_original_offsets(api, monkeypatch, second, blocked):
    import home_base_pair_omission as guard

    lab, t = api
    text = "请关壁灯83，开壁灯8和排气扇"
    assert text[12:15] == "排气扇"
    room, text, plan, review = specimen(api, text=text)
    before = deepcopy(plan)
    a, b = guard.Tagger(()).eval(), guard.Tagger(()).eval()
    monkeypatch.setattr(a, "predict", lambda rows: [((12, 15),)])
    monkeypatch.setattr(b, "predict", lambda rows: [() if second is None else (second,)])
    updated = guard.review_pair(room, text, plan, a, b)
    assert plan == before
    if blocked:
        assert updated == dict(plan, route="stop", steps=[], preserve=[], abstained="matched_extra_target")
        assert lab.rehearse_pair(room, text, updated, review, version=t.VERSION)["withheld"] == 4
    else:
        assert updated == plan and updated is not plan


def test_pair_omission_never_revives_a_prior_stop(api, monkeypatch):
    import home_base_pair_omission as guard

    room, text, plan, _ = specimen(api)
    stopped = dict(plan, route="stop", steps=[], preserve=[], abstained="possible_unregistered_target")
    assert guard.review_pair(room, text, stopped, None, None) == stopped
    a, b = guard.Tagger(()).eval(), guard.Tagger(()).eval()
    with pytest.raises(ValueError, match="repeated_detector"):
        guard.review_pair(room, text, plan, a, a)
    with pytest.raises(ValueError, match="expected_frozen_detector"):
        guard.review_pair(room, text, plan, a.train(), b)
    monkeypatch.setattr(a, "predict", lambda rows: [((2, 4),)])
    with pytest.raises(ValueError, match="overlaps_registered_name"):
        guard.review_pair(room, text, plan, a.eval(), b)
    with pytest.raises(ValueError, match="invalid_bound_advice"):
        guard.review_pair(room, text + "。", plan, a, b)
