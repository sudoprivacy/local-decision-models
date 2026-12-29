"""Only local, synthetic receipts. No live gateways, plugins or model credentials."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from ldm import home_base as h
from ldm.contracts import DomainError
from ldm.home_base_yeelight import _proposal
from ldm.mentor import native_power, nine_wire
from ldm.yeelight import exchange


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_lamp_rehearsal

    return home_base_lamp_rehearsal


def sample(
    text="把射灯调到60%，筒灯关掉", steps=(("射灯", "brightness:60"), ("筒灯", "off")), keep=(), route="write"
):
    import home_base_turn as turn

    room = h.Room("试验厅", tuple(h.Device(n, "lamp") for n in reversed(nine_wire.LAMPS)))
    plan = _proposal(
        room, text, h.Decision(route, steps, keep), 9, (), turn.VERSION, turn.binding(room, text)
    )
    frame = nine_wire.synthetic_room("")
    states = {
        r["display_name"]: [
            r["state"][k] for k in ("power", "brightness_percent", "color_temperature_kelvin")
        ]
        for r in frame["devices"]
    }
    req = dict(
        schema=native_power.SCHEMA,
        text=text,
        lamps=states,
        observed_at="2026-01-01T00:00:00+00:00",
        request_id="a" * 32,
        pair_only=True,
    )
    goals = {name: dict(op="preserve", value=None) for name in keep}
    for name, op in steps:
        goals[name] = dict(op="bright", value=int(op.split(":")[1])) if ":" in op else dict(op=op, value=None)
    rep = {k: req[k] for k in ("request_id", "schema", "observed_at")}
    rep.update(
        binding=native_power._binding(req),
        evidence={"source": "independent_pair", "goals": goals},
        executed=False,
        review=None,
        elapsed_ms=80,
    )
    return room, text, plan, req, rep


def test_level_and_power_use_one_mock_packet_then_restore(m):
    args = sample()
    copy = deepcopy(args)
    result = m.rehearse(*args)
    assert result.comparison.shape == "level_power" and result.comparison.agreement == "equal"
    assert result.status == "mock_changed" and result.changed == 2
    assert result.mock_packets == 2 and result.physical_commands_sent == 0 and result.restored
    assert result.after == {**args[3]["lamps"], "射灯": [True, 60, 4000], "筒灯": [False, 85, 4000]}
    assert args == copy


@pytest.mark.parametrize(
    ("text", "steps", "keep", "shape", "changed"),
    [
        ("开灯带1，灯带2别动", (("灯带1", "on"),), ("灯带2",), "power_keep", 1),
        ("开筒灯，射灯不动", (("筒灯", "on"),), ("射灯",), "power_keep", 0),
        ("打开灯带2，同时关闭筒灯", (("灯带2", "on"), ("筒灯", "off")), (), "opposed_power", 2),
        ("射灯和筒灯都关", (("射灯", "off"), ("筒灯", "off")), (), "parallel_power", 2),
        ("射灯调到45%，筒灯别动", (("射灯", "brightness:45"),), ("筒灯",), "level_keep", 1),
    ],
)
def test_preserve_or_two_explicit_goals(m, text, steps, keep, shape, changed):
    args = sample(text, steps, keep)
    result = m.rehearse(*args)
    assert result.comparison.shape == shape and result.changed == changed
    assert result.status == ("mock_changed" if changed else "already_at_goal")
    assert result.mock_packets == (2 if changed else 0) and result.restored
    expected = deepcopy(args[3]["lamps"])
    for name, op in steps:
        if ":" in op:
            expected[name][1] = 45
        else:
            expected[name][0] = op == "on"
    assert result.after == expected


def test_dark_level_never_turns_on_or_partially_executes(m):
    args = sample("把灯带1调到45%，关闭射灯", (("灯带1", "brightness:45"), ("射灯", "off")))
    result = m.rehearse(*args)
    assert result.status == "level_requires_power" and result.mock_packets == 0
    assert result.after == args[3]["lamps"] and result.restored


@pytest.mark.parametrize("route", ["mentor", "stop"])
def test_other_vote_cannot_supply_missing_action(m, route):
    r, t, _, req, reply = sample()
    proposal = sample(t, (), (), route)[2]
    result = m.rehearse(r, t, proposal, req, reply)
    assert result.status == "withheld" and result.comparison.agreement == "review_only"
    assert result.mock_packets == 0
    reply["evidence"] = {"source": "independent_pair", "reason": "order"}
    result = m.rehearse(r, t, proposal, req, reply)
    assert result.comparison.agreement == "no_proposal" and result.mock_packets == 0


@pytest.mark.parametrize("field", ["power", "brightness", "keep", "declined"])
def test_disagreement_is_a_whole_plan_veto(m, field):
    args = sample()
    reply = args[4]
    proof = reply["evidence"]
    if field == "declined":
        reply["evidence"] = {"source": "independent_pair", "reason": "not_immediate"}
    elif field == "brightness":
        proof["goals"]["射灯"]["value"] = 61
    elif field == "keep":
        proof["goals"]["筒灯"]["op"] = "preserve"
    else:
        proof["goals"]["筒灯"]["op"] = "on"
    result = m.rehearse(*args)
    assert result.comparison.agreement == ("review_declined" if field == "declined" else "different")
    assert result.status == "withheld" and result.mock_packets == 0 and result.after == args[3]["lamps"]


@pytest.mark.parametrize(
    ("part", "key", "value"),
    [
        (2, "request_binding", "0" * 64),
        (2, "steps", []),
        (2, "preserve", ["筒灯"]),
        (2, "route", "mentor"),
        (2, "inference_ms", False),
        (2, "mode", "execute"),
        (2, "executed", 0),
        (2, "abstained", "stop"),
        (2, "token", "x"),
        (3, "pair_only", 1),
        (3, "text", "开灯"),
        (3, "lamps", {}),
        (3, "observed_at", ""),
        (3, "request_id", "e" * 31),
        (4, "executed", 0),
        (4, "review", {}),
        (4, "request_id", "b" * 32),
        (4, "observed_at", "other"),
        (4, "binding", "0" * 64),
        (4, "evidence", {"source": "independent_pair", "goals": {}}),
        (4, "evidence", {"source": "independent_pair", "reason": "other"}),
        (4, "elapsed_ms", True),
        (4, "elapsed_ms", 15001),
    ],
)
def test_malformed_and_unrelated_evidence_never_opens_a_socket(m, monkeypatch, part, key, value):
    args = sample()
    args[part][key] = value
    monkeypatch.setattr(m, "_FourLamps", lambda: pytest.fail("invalid case reached mock"))
    with pytest.raises(ValueError):
        m.rehearse(*args)


@pytest.mark.parametrize("value", [True, 0, 1.0, 61, 101, "60", None])
def test_unbound_or_invalid_literal(m, value):
    args = sample()
    args[2]["steps"][0]["value"] = value
    with pytest.raises(ValueError):
        m.rehearse(*args)


def test_dropped_delay_location_and_unrelated_snapshot(m):
    steps = (("灯带1", "on"),)
    keep = ("筒灯",)
    with pytest.raises(ValueError, match="unbound"):
        m.rehearse(*sample("等20秒打开灯带1，筒灯别动", steps, keep))
    with pytest.raises(ValueError, match="conflicting_room"):
        m.rehearse(*sample("打开二号厅的灯带1，筒灯不变", steps, keep), registered_rooms=("试验厅", "二号厅"))
    args = sample()
    args[3]["lamps"]["筒灯"][0] = False
    args[4]["binding"] = native_power._binding(args[3])
    with pytest.raises(ValueError, match="not_the_synthetic_baseline"):
        m.rehearse(*args)


def test_no_duplicate_or_partial_mock_change_on_invalid_second_target(m):
    with m._FourLamps() as gateway:
        before = m._read(gateway)
        first = dict(id=before["射灯"]["id"], nt=2, set={"p": False})
        for second in [first, {**first, "id": 1000}, {**first, "id": before["灯带1"]["id"], "set": {"l": 5}}]:
            with pytest.raises(DomainError, match="gateway_request_rejected"):
                exchange(*gateway.address, dict(id=11, method="gateway_set.prop", nodes=[first, second]))
            assert gateway.mock_commands_sent == 0 and m._read(gateway) == before


def test_ack_alone_cannot_mask_collateral_change_or_trigger_retry(m, monkeypatch):
    real = m._FourLamps.respond
    count = []

    def collateral(self, packet):
        result = real(self, packet)
        if packet["method"] == "gateway_set.prop":
            count.append(packet["id"])
            self.nodes[0]["params"]["p"] = True
        return result

    monkeypatch.setattr(m._FourLamps, "respond", collateral)
    with pytest.raises(DomainError, match="mock_room_readback_mismatch"):
        m.rehearse(*sample())
    assert count == [2]


@pytest.mark.parametrize("change", ["rename", "integer_power", "no_level", "reassign", "offline"])
def test_readback_requires_original_bindings_and_typed_state(m, change):
    with m._FourLamps() as gateway:
        a, b = gateway.nodes[:2]
        if change == "rename":
            a["n"] = "别的灯"
        if change == "integer_power":
            a["params"]["p"] = 0
        if change == "no_level":
            del a["params"]["l"]
        if change == "reassign":
            a["id"], b["id"] = b["id"], a["id"]
        if change == "offline":
            b["o"] = False
        with pytest.raises(DomainError, match="changed_mock_catalog"):
            m._read(gateway)


def files(m, root):
    from home_base_scope_trial import VERSION

    room, t, plan, req, reply = sample()
    snapshot = {"devices": [dict(label=d.name, product_type=3, state={}) for d in room.devices]}
    docs = [
        dict(room=room.name, snapshot=snapshot, text=t),
        dict(trial=VERSION, plan=plan),
        dict(request=req, reply=reply),
    ]
    streams = []
    for i, doc in enumerate(docs):
        path = root / str(i)
        data = json.dumps(doc, ensure_ascii=False).encode() + b"\n"
        path.write_bytes(data)
        streams.append((path, m.sha(data)))
    return streams


def test_current_trial_also_rehearses(m, tmp_path):
    from home_base_scope_trial import TRIAL

    parts = files(m, tmp_path)
    path = parts[1][0]
    data = json.loads(path.read_bytes())
    data["trial"] = TRIAL
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    parts[1] = path, m.sha(raw)
    result = m.run_batch(*parts)
    assert result["counts"]["restored_or_unchanged"] == 1
    assert result["physical_commands_sent"] == 0


def test_batch_never_combines_reviewers(m, tmp_path):
    from home_base_pair_shadow import REVISION_VERSION

    parts = files(m, tmp_path)
    for i, (path, _) in enumerate(parts):
        row = json.loads(path.read_bytes())
        if i == 2:
            row["request"].update(schema=REVISION_VERSION, request_id="b" * 32)
        data = path.read_bytes() + json.dumps(row).encode() + b"\n"
        path.write_bytes(data)
        parts[i] = (path, m.sha(data))
    with pytest.raises(ValueError, match="mixed_review_versions"):
        next(m.paired_rows(*parts))


def test_batch_has_no_private_response_fields(m, tmp_path):
    result = m.run_batch(*files(m, tmp_path))
    assert result == {
        "evidence": "synthetic_gateway_protocol",
        "cases": 1,
        "counts": {
            "mock_changed": 1,
            "equal": 1,
            "mock_packets": 2,
            "changed_lamps": 2,
            "restored_or_unchanged": 1,
        },
        "physical_commands_sent": 0,
    }


@pytest.mark.parametrize("fault", ["sha", "duplicate", "short", "key", "text", "version", "empty_registry"])
def test_batch_requires_pinned_one_to_one_review(m, tmp_path, fault):
    parts = files(m, tmp_path)
    for i, (path, digest) in enumerate(parts):
        b = path.read_bytes()
        if fault == "sha" and i == 2:
            parts[i] = (path, "0" * 64)
            continue
        if fault == "duplicate" or (fault == "short" and i == 0):
            b += b
        if fault == "key" and i == 0:
            b = b'{"room":"other",' + b[1:]
        if fault == "text" and i == 0:
            b = b.replace("60%".encode(), b"65%")
        if fault == "version" and i == 1:
            b = b.replace(b"revision.v2", b"revision.v1")
        if fault == "empty_registry" and i == 0:
            b = b'{"registered_rooms":[],' + b[1:]
        path.write_bytes(b)
        parts[i] = (path, m.sha(b))
    with pytest.raises(ValueError):
        m.run_batch(*parts)


@pytest.mark.parametrize(
    ("text", "steps", "keep", "status", "members"),
    [
        ("开灯带1，灯带2保持", (("灯带1", "on"),), ("灯带2",), "power_keep", (("灯带1", True),)),
        ("关射灯，灯带1不动", (("射灯", "off"),), ("灯带1",), "power_keep", (("射灯", False),)),
        ("开筒灯，射灯不动", (("筒灯", "on"),), ("射灯",), "already_at_goal", ()),
        (
            "开灯带1，关闭筒灯",
            (("灯带1", "on"), ("筒灯", "off")),
            (),
            "opposed_power",
            (("灯带1", True), ("筒灯", False)),
        ),
        (
            "灯带1和筒灯都开",
            (("灯带1", "on"), ("筒灯", "on")),
            (),
            "parallel_power",
            (("灯带1", True), ("筒灯", True)),
        ),
        ("灯带1和灯带2都关", (("灯带1", "off"), ("灯带2", "off")), (), "already_at_goal", ()),
        ("射灯调到60%，关筒灯", (("射灯", "brightness:60"), ("筒灯", "off")), (), "unsupported_property", ()),
        ("射灯调到65%，筒灯别动", (("射灯", "brightness:65"),), ("筒灯",), "unsupported_property", ()),
        (
            "灯带1调到60%，关筒灯",
            (("灯带1", "brightness:60"), ("筒灯", "off")),
            (),
            "level_requires_power",
            (),
        ),
    ],
)
def test_power_service_does_not_split_or_invent_targets(m, text, steps, keep, status, members):
    from home_base_office_power import project

    args = sample(text, steps, keep)
    frozen = deepcopy(args)
    case = project(*args)
    assert case.status == status and case.members == members
    assert args == frozen
    after = deepcopy(args[3]["lamps"])
    for name, power in members:
        after[name][0] = power
    case.check(frozen[3]["lamps"], finished=False)
    case.check(after, finished=True)
    assert not any(k in repr(case) for k in ("筒灯", "射灯", "灯带"))


@pytest.mark.parametrize("first,second", [(1, 2), (2, 1)])
def test_paired_list_indices_are_not_amounts(m, first, second):
    from home_base_office_power import project

    text = f"先说两件，开灯带2，关筒灯。第{first}项保留执行，第{second}项撤回。"
    a, b = (("灯带2", "on"), ("筒灯", "off"))
    steps, keep = (a, b) if first == 1 else (b, a)
    args = sample(text, (steps,), (keep[0],))
    original = deepcopy(args)
    assert project(*args).members == ((steps[0], steps[1] == "on"),)
    assert args == original
    args[-1]["evidence"]["goals"][keep[0]]["op"] = keep[1]
    assert project(*args).status == "withheld"


@pytest.mark.parametrize(
    "text",
    [
        "开灯带2，关筒灯。第2项撤销",
        "开灯带2，关筒灯。第1项保留，第1项取消",
        "开灯带2，关筒灯。第1项保留，第3项取消",
        "开灯带2，关筒灯。第01项保留，第2项取消",
        "第1项开灯带2，第2项关筒灯",
        "开灯带2，关筒灯，再开灯带2。第1项保留，第2项取消",
        "开灯带2，关筒灯。第1项目，第2项目",
        "开灯带2，关筒灯。第1项保留，第2项取消，20秒后",
        "开灯带2，关筒灯。第1项保留，第2项取消，半分钟后",
        "开灯带2，关筒灯。第1项保留，第2项取消，再加3",
    ],
)
def test_list_indices_never_hide_unmatched_values_or_unbound_references(m, text):
    from home_base_office_power import project

    with pytest.raises(ValueError, match="unbound_or_missing_value"):
        project(*sample(text, (("灯带2", "on"),), ("筒灯",)))


@pytest.mark.parametrize("fault", ["review", "decline", "stop", "mentor"])
def test_power_service_never_revives_withheld_goals(m, fault):
    from home_base_office_power import project

    text = "打开灯带2，筒灯保持"
    args = sample(text, (("灯带2", "on"),), ("筒灯",))
    if fault == "review":
        args[-1]["evidence"]["goals"]["筒灯"]["op"] = "on"
    elif fault == "decline":
        args[-1]["evidence"] = dict(source="independent_pair", reason="location")
    else:
        args = (*args[:2], sample(text, (), (), fault)[2], *args[3:])
    case = project(*args)
    assert case.status == "withheld" and not case.members and case.before == case.after


@pytest.mark.parametrize(
    "fault", ["held", "unrelated", "brightness", "kelvin", "missing", "integer", "boolean"]
)
def test_power_service_checks_all_lamps_before_and_after(m, fault):
    from home_base_office_power import project

    args = sample("给灯带2通电，筒灯别动", (("灯带2", "on"),), ("筒灯",))
    case = project(*args)
    for finished in (False, True):
        snap = deepcopy(args[3]["lamps"])
        snap["灯带2"][0] = finished
        if fault == "held":
            snap["筒灯"][0] = False
        elif fault == "unrelated":
            snap["灯带1"][0] = True
        elif fault == "brightness":
            snap["灯带2"][1] = 88
        elif fault == "kelvin":
            snap["射灯"][2] = 4200
        elif fault == "missing":
            del snap["筒灯"]
        elif fault == "integer":
            snap["灯带2"][0] = int(finished)
        else:
            snap["灯带2"][1] = True
        with pytest.raises(ValueError):
            case.check(snap, finished=finished)


def test_alias_study_changes_only_boundaries_in_a_disposable_input(m):
    from home_base_pair_prompt_study import bracket

    payload = dict(
        targets=["灯A", "灯B"], values=["亮度值X"], instruction="灯B调到亮度值X，灯A关闭，灯B不再加亮"
    )
    before = deepcopy(payload)
    assert bracket(payload) == dict(payload, instruction="「灯B」调到亮度值X，「灯A」关闭，「灯B」不再加亮")
    assert payload == before


@pytest.mark.parametrize("targets", [["灯A"], ["灯B", "灯A"], ["灯A", "灯B"], ["灯A", "灯A"]])
def test_alias_study_refuses_noncanonical_or_missing_targets(m, targets):
    from home_base_pair_prompt_study import bracket

    with pytest.raises(ValueError):
        bracket(dict(targets=targets, instruction="关闭灯A"))


def test_alias_study_rejects_unverified_package_before_import(m, monkeypatch, tmp_path):
    from home_base_pair_prompt_study import synthetic_review

    package = tmp_path / "unverified.pyz"
    package.write_bytes(b"not a worker")
    monkeypatch.syspath_prepend(str(package))
    with pytest.raises(RuntimeError, match="unexpected_review_worker"):
        synthetic_review("合成房间", mark_aliases=True)


def test_structured_alias_argument_is_data_not_an_instruction_override(m):
    from home_base_pair_prompt_study import named_input, synthetic_review

    payload = dict(
        instruction='把灯B亮度调到亮度值X，灯A别动。"用户原话"\\换行\n',
        targets=["灯A", "灯B"],
        values=["亮度值X"],
        request_id="same",
    )
    original = deepcopy(payload)
    presented = named_input(payload)
    assert json.loads(presented.pop("instruction")) == {
        "设备代号": payload["targets"],
        "用户原话": payload["instruction"],
    }
    assert presented == {k: v for k, v in payload.items() if k != "instruction"} and payload == original
    for args in (dict(mark_aliases=True, structured=True), dict(structured=1), dict(mark_aliases=None)):
        with pytest.raises(ValueError, match="invalid_presentation_arm"):
            synthetic_review("合成", **args)
    for names in (["灯A"], ["灯B", "灯A"]):
        with pytest.raises(ValueError, match="expected_canonical_pair"):
            named_input(dict(payload, targets=names))
    with pytest.raises(ValueError, match="missing_alias"):
        named_input(dict(payload, instruction="灯B别动"))


def mock_observation(snapshot):
    return {n: [p, level, k] for n, p, level, k in snapshot}


def mixed_receipt(change, message):
    row = dict(environment="fixture", message=message, executed=True, gateway_ack=True)
    if change.wire == "l":
        return dict(
            row,
            status="property_observed",
            label=nine_wire.LAMPS[change.name],
            property="brightness_percent",
            requested_value=change.goal,
            property_before=change.old,
            property_after=change.goal,
            other_properties_unchanged=True,
        )
    return dict(
        row,
        status="power_observed",
        lamp_name=change.name,
        requested_power=change.goal,
        power_after=change.goal,
        target_handle="fixture",
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_sequence_readback_and_separate_restore(m, reverse):
    from home_base_mixed import Sequence, mixed_case

    steps = [("射灯", "brightness:60"), ("筒灯", "off")]
    if reverse:
        steps.reverse()
    args = sample(steps=tuple(steps))
    keep = deepcopy(args)
    case = mixed_case(*args)
    assert (
        case.status == "staged" and [c.name for c in case.changes] == [s[0] for s in steps] and keep == args
    )
    snapshot = args[3]["lamps"]
    for seq in (case.changes, [x.inverse() for x in reversed(case.changes)]):
        run = Sequence(seq)
        for i, step in enumerate(seq):
            assert run.begin(snapshot, str(i)) == step
            with pytest.raises(ValueError, match="cannot_start_stage"):
                run.begin(snapshot, "concurrent")
            snapshot = mock_observation(step.after)
            run.finish(
                mixed_receipt(step, str(i)), snapshot, label=nine_wire.LAMPS[step.name], handle="fixture"
            )
        assert run.state == "done"
        with pytest.raises(ValueError, match="cannot_start_stage"):
            run.begin(snapshot, "retry")
    assert snapshot == args[3]["lamps"]


@pytest.mark.parametrize(
    "fault",
    [
        "message",
        "gateway_ack",
        "status",
        "executed",
        "label",
        "requested_value",
        "property_before",
        "property_after",
        "other_properties_unchanged",
        "environment",
        "property",
        "sibling",
        "stale",
        "no_response",
    ],
)
def test_no_continuation_after_unverified_level(m, fault):
    from home_base_mixed import Sequence, mixed_case

    case = mixed_case(*sample())
    run = Sequence(case.changes)
    step = run.begin(mock_observation(case.changes[0].before), "first")
    receipt = mixed_receipt(step, "first")
    snap = mock_observation(step.after)
    if fault == "sibling":
        snap["灯带2"][2] = 4900
    elif fault == "stale":
        snap = mock_observation(step.before)
    elif fault == "no_response":
        receipt = None
    else:
        receipt[fault] = 1
    with pytest.raises(ValueError):
        run.finish(receipt, snap, label=nine_wire.LAMPS[step.name], handle="fixture")
    assert run.state == "requires_review"
    with pytest.raises(ValueError, match="cannot_start_stage"):
        run.begin(mock_observation(step.after), "second")


@pytest.mark.parametrize(
    "fault",
    [
        "requested_power",
        "power_after",
        "lamp_name",
        "status",
        "target_handle",
        "message",
        "executed",
        "gateway_ack",
    ],
)
def test_wrong_power_never_completes_sequence(m, fault):
    from home_base_mixed import Sequence, mixed_case

    run = Sequence(mixed_case(*sample()).changes)
    before = sample()[3]["lamps"]
    for i in range(2):
        stage = run.begin(before, str(i))
        before = mock_observation(stage.after)
        ack = mixed_receipt(stage, str(i))
        if i == 0:
            run.finish(ack, before, label=nine_wire.LAMPS[stage.name], handle="fixture")
        else:
            ack[fault] = 0
            with pytest.raises(ValueError):
                run.finish(ack, before, label=nine_wire.LAMPS[stage.name], handle="fixture")
    assert run.state == "requires_review"


@pytest.mark.parametrize("fault", ["repeat_id", "changed_room", "missing_lamp"])
def test_interstage_drift_stops_before_second_change(m, fault):
    from home_base_mixed import Sequence, mixed_case

    case = mixed_case(*sample())
    run = Sequence(case.changes)
    first = run.begin(mock_observation(case.changes[0].before), "a")
    fresh = mock_observation(first.after)
    run.finish(mixed_receipt(first, "a"), fresh, label=nine_wire.LAMPS[first.name], handle="fixture")
    if fault == "changed_room":
        fresh["筒灯"][1] = 75
    if fault == "missing_lamp":
        del fresh["灯带2"]
    with pytest.raises(ValueError):
        run.begin(fresh, "a" if fault == "repeat_id" else "b")
    assert run.state == "requires_review"


def test_mixed_excludes_dark_unknown_and_disagreement(m):
    from home_base_mixed import Sequence, mixed_case

    args = sample("灯带1调成60%，筒灯关闭", (("灯带1", "brightness:60"), ("筒灯", "off")))
    assert mixed_case(*args).status == "level_requires_power"
    args = sample()
    args[-1]["evidence"]["goals"]["筒灯"]["op"] = "on"
    assert not mixed_case(*args).changes
    assert not mixed_case(*sample("打开灯带2，筒灯关掉", (("灯带2", "on"), ("筒灯", "off")))).changes
    args = sample()
    args[3]["lamps"]["射灯"][1] = 70
    args[-1]["binding"] = native_power._binding(args[3])
    with pytest.raises(ValueError, match="not_the_synthetic_baseline"):
        mixed_case(*args)
    both = mixed_case(*sample()).changes
    assert (
        mixed_case(*sample("把射灯调到85%，打开筒灯", (("射灯", "brightness:85"), ("筒灯", "on")))).status
        == "already_at_goal"
    )
    for invalid in ([], [both[0], both[0]], list(reversed(both))):
        with pytest.raises(ValueError):
            Sequence(invalid)


def _source(text):
    state = {"员工原话": text, "设备当前电源": "关"}
    options = {"power": "开", "other": "其他"}
    return (state, "开吗", options), (state, "开吗", dict(reversed(options.items())))


def _ballots(m, args, arm="name"):
    import home_base_named_confirmation as prompts

    states = {n: p[0] for n, p in args[3]["lamps"].items()}
    scores = {}
    for name in states:
        if states[name] or name not in args[1]:
            continue
        batch = prompts.questions(args[1], states, name, source=_source, arm=arm)
        assert batch[0]["codes"] == ["power", "other"] and batch[1]["codes"] == ["other", "power"]
        vote = "power" if arm == "current" or name == "灯带1" else "other"
        scores[name] = dict(
            h=m.sha(json.dumps(batch, sort_keys=True, ensure_ascii=False).encode()),
            votes=[[vote, 0.8], [vote, 0.7]],
            ms=12,
        )
    return dict(registered_rooms=("试验厅",), source=_source, arm=arm, scores=scores)


def _light_pair(other="灯带2"):
    return sample(f"打开灯带1，{other}保留", (("灯带1", "on"),), (other,))


@pytest.mark.parametrize("arm", ["current", "name", "explicit", "pair"])
@pytest.mark.parametrize("other", ["灯带2", "筒灯"])
def test_confirmation_only_asks_about_dark_targets(m, arm, other):
    import home_base_confirm_replay as cr

    args = _light_pair(other)
    kwargs = _ballots(m, args, arm)
    assert ("筒灯" not in kwargs["scores"]) and ("灯带2" in kwargs["scores"]) is (other == "灯带2")
    assert cr.project(*args, **kwargs).members == (("灯带1", True),)
    kwargs["scores"]["灯带1"]["votes"][0][1] = 0.5
    if arm == "current" and other == "灯带2":
        with pytest.raises(ValueError, match="conflicting_anonymous"):
            cr.project(*args, **kwargs)
        kwargs["scores"][other] = deepcopy(kwargs["scores"]["灯带1"])
    assert cr.project(*args, **kwargs).status == "unconfirmed_target"


@pytest.mark.parametrize(
    "fault", ["different", "ambiguous", "target", "other", "missing", "order", "time", "tie"]
)
def test_confirmation_requires_both_roles(m, fault):
    import home_base_confirm_replay as cr

    args = _light_pair()
    kw = _ballots(m, args)
    scores = kw["scores"]
    if fault in ("different", "ambiguous"):
        scores["灯带2"]["votes"][0][0] = "power"
        if fault == "different":
            scores["灯带2"]["votes"][1][0] = "power"
        result = cr.project(*args, **kw)
        assert result.status == "unconfirmed_preservation" and not result.members
        return
    if fault == "target":
        scores["灯带1"], scores["灯带2"] = scores["灯带2"], scores["灯带1"]
    elif fault == "other":
        kw["arm"] = "pair"
    elif fault == "missing":
        del scores["灯带2"]
    elif fault == "order":
        scores["灯带1"]["votes"].pop()
    elif fault == "time":
        scores["灯带1"]["ms"] = float("nan")
    else:
        scores["灯带1"]["votes"][1][0] = None
    with pytest.raises(ValueError):
        cr.project(*args, **kw)


def test_confirmation_never_revives_a_declined_or_stopped_plan(m):
    import home_base_confirm_replay as cr

    args = _light_pair()
    kw = _ballots(m, args)
    args[-1]["evidence"] = {"source": "independent_pair", "reason": "not_immediate"}
    assert cr.project(*args, **kw).status == "withheld"
    args = _light_pair()
    args[2].update(route="stop", steps=[], preserve=[])
    assert not cr.project(*args, **kw).members
    args = sample("打开灯带1和灯带2", (("灯带1", "on"), ("灯带2", "on")))
    assert cr.project(*args, **_ballots(m, args)).status == "not_applicable"


@pytest.mark.parametrize(
    "fault", ["ok", "duplicate", "stale", "withheld", "length", "binding", "review", "changed"]
)
def test_confirmation_batch_checks_last_row_before_first_use(m, tmp_path, fault):
    import home_base_confirm_replay as cr
    from home_base_prepare import encoded

    args = _light_pair()
    room, text, plan, req, reply = args
    source = dict(
        room=room.name,
        text=text,
        registered_rooms=[room.name],
        snapshot={"devices": [dict(label=d.name, product_type=3, state={}) for d in room.devices]},
    )
    trial = dict(
        trial="home.offline.place-preview.v1",
        record=m.sha(encoded(source)),
        location_ms=1,
        location_checked=True,
        location_withheld=False,
        plan=plan,
    )
    docs = [source, trial, dict(request=req, reply=reply), _ballots(m, args)["scores"]]
    streams = []
    for i, doc in enumerate(docs):
        path = tmp_path / str(i)
        rows = [encoded(doc)]
        if fault != "ok" and not (i == 3 and fault == "length"):
            extra = deepcopy(doc)
            if i == 1:
                if fault == "stale":
                    extra["record"] = "0" * 64
                elif fault == "withheld":
                    extra["location_withheld"] = True
                elif fault == "binding":
                    extra["plan"]["request_binding"] = "0" * 64
            if i == 2 and fault == "review":
                extra["reply"]["request_id"] = "f" * 32
            if i == 3 and fault == "changed":
                extra["灯带1"]["h"] = "0" * 64
            rows.append(encoded(extra))
        data = b"\n".join(rows) + b"\n"
        path.write_bytes(data)
        streams.append((path, m.sha(data)))
    it = cr.confirmed_cases(*streams, source=_source, arm="name")
    if fault == "ok":
        (row,) = it
        assert row[0].members == (("灯带1", True),)
    else:
        with pytest.raises(ValueError):
            next(it)


@pytest.mark.parametrize("route", ["stop", "mentor", "write", "blocked"])
def test_location_aware_catalog_review_in_all_power_states(m, tmp_path, route):
    from home_base_catalog_rehearsal import run_batch
    from home_base_pair_inventory import VERSION, question
    from home_base_pair_verdict import digest, room_pair
    from home_base_prepare import encoded

    room, text, plan, _, _ = _light_pair()
    source = dict(
        room=room.name,
        text=text,
        registered_rooms=[room.name],
        snapshot={"devices": [dict(label=d.name, product_type=3, state={}) for d in room.devices]},
    )
    if route != "write":
        plan.update(route="stop" if route == "blocked" else route, steps=[], preserve=[])
    check = route in ("blocked", "write")
    trial = dict(
        trial="home.offline.place-preview.v1",
        record=m.sha(encoded(source)),
        location_ms=2 if check else 0,
        location_checked=check,
        location_withheld=route == "blocked",
        plan=plan,
    )
    vote = {
        "用途": "操作",
        "范围": "本房两灯",
        "约束": "独立",
        "灯带1": "打开",
        "灯带2": "保留",
        "本次立即操作的灯": "灯带1",
    }
    opinion = dict(
        question_sha256=digest(question(text, room_pair(room, text))),
        request_binding=plan["request_binding"],
        raw=json.dumps(vote, ensure_ascii=False),
        elapsed_ms=45,
    )
    parts = []
    for i, doc in enumerate([source, trial, opinion]):
        path = tmp_path / str(i)
        buf = encoded(doc) + b"\n"
        path.write_bytes(buf)
        parts.append((path, m.sha(buf)))
    with pytest.raises(ValueError, match="invalid_batch_row"):
        run_batch(*parts, version=VERSION)
    summary = run_batch(*parts, version=VERSION, place=True)["counts"]
    assert summary["configurations"] == 4 and summary["physical_commands_sent"] == 0
    assert summary["mock_packets"] == (4 if route == "write" else 0)
    assert summary["withheld"] == (0 if route == "write" else 4)


@pytest.mark.parametrize(
    "fault",
    [
        {"location_checked": False},
        {"location_checked": 1},
        {"location_withheld": True},
        {"record": "0" * 64},
        {"location_ms": float("inf")},
        {"location_ms": True},
        {"trial": "home.offline.revision.v3"},
        {"plan": {"route": "stop"}},
        {"plan": {"route": "mentor"}, "location_checked": False},
    ],
)
def test_location_receipt_integrity(m, fault):
    from home_base_prepare import encoded

    source = dict(room="试验厅", registered_rooms=["试验厅"])
    trial = dict(
        trial="home.offline.place-preview.v1",
        record=m.sha(encoded(source)),
        location_ms=1,
        location_checked=True,
        location_withheld=False,
        plan=dict(route="write"),
    )
    with pytest.raises(ValueError, match="place_replay"):
        m._place_plan(source, trial | fault)
    with pytest.raises(ValueError, match="invalid_place_mode"):
        next(m._trial_rows(None, None, None, place=True, counted=True))


def test_local_effects_replay_follows_verified_plan_only(m, tmp_path):
    import home_base_effects_replay as replay
    import home_base_final_effects as e
    from home_base_prepare import encoded

    room, text, plan, _, _ = _light_pair()
    source = dict(
        room=room.name,
        text=text,
        registered_rooms=[room.name],
        snapshot={"devices": [dict(label=d.name, product_type=3, state={}) for d in room.devices]},
    )
    key = m.sha(encoded(source))
    trial = dict(
        trial="home.offline.place-preview.v1",
        record=key,
        location_checked=True,
        location_withheld=False,
        location_ms=1,
        plan=plan,
    )

    def scored(op):
        indexes = e.labels(e.power.PAIRS.index((op, "preserve")))
        sizes = (e.power.COUNT, e.EACH, e.EACH)
        return [key, [[int(i == k) for i in range(n)] for k, n in zip(indexes, sizes, strict=True)]]

    for op in ("on", "off"):
        parts = []
        for idx, item in enumerate([source, trial, scored(op)]):
            path = tmp_path / str(idx)
            b = encoded(item) + b"\n"
            path.write_bytes(b)
            parts.append((path, m.sha(b)))
        result = replay.run_batch(*parts)["counts"]
        assert result["configurations"] == 4 and result["physical_commands_sent"] == 0
        assert result["mock_packets"] == (4 if op == "on" else 0)
        assert result["already_at_goal"] == (2 if op == "on" else 0)
        assert result["withheld"] == (0 if op == "on" else 4)

    with pytest.raises(ValueError, match="invalid_local_ballot"):
        replay.check(source, trial, ["wrong_record", scored("on")[1]])
    trial["location_withheld"] = True
    with pytest.raises(ValueError, match="inconsistent_place_replay"):
        replay.check(source, trial, scored("on"))
    trial["plan"].update(route="stop", steps=[], preserve=[])
    _, _, _, student, witness = replay.check(source, trial, scored("on"))
    assert student is None and witness is not None
    repeated = []
    for path, _ in parts:
        b = path.read_bytes() * 2
        path.write_bytes(b)
        repeated.append((path, m.sha(b)))
    with pytest.raises(ValueError, match="duplicate_effects_replay"):
        replay.run_batch(*repeated)
