"""Explicit compatibility check of paired brightness and power in a mock-only room."""

import hashlib
import json
from collections import Counter
from copy import deepcopy

import pytest
from office_power_native import _local_service, _read
from office_power_native import web_client as web_client

pytest_plugins = ["test_absolute_lamp_field"]
counts = Counter()


def pytest_generate_tests(metafunc):
    import os

    # The release loader first validates both roots and extends ldm.__path__.
    from home_base_lamp_rehearsal import paired_rows
    from home_base_mixed import mixed_case

    def source(key):
        return (os.environ["LDM_REPLAY_" + key], os.environ["LDM_REPLAY_" + key + "_SHA256"])

    samples = []
    version = os.environ.get("LDM_COUNTED_REVIEW")
    for room, text, plan, req, reply, names in paired_rows(
        *(source(k) for k in ("INPUTS", "PROPOSALS", "REVIEWS")), counted_review=version
    ):
        record = mixed_case(room, text, plan, req, reply, registered_rooms=names, counted_review=version)
        counts[record.status] += 1
        if record.changes:
            samples.append((text, req["request_id"], plan["inference_ms"], record.changes))
    if not samples:
        raise ValueError("no_supported_mixed_cases")
    scenarios = [(s, None) for s in samples] + [
        (s, fault)
        for s in samples
        if len(s[-1]) == 2
        for fault in ("before_second", "changed_enrollment", "lost_first", "lost_second")
    ]
    counts["expected"] = len(scenarios)
    metafunc.parametrize("experiment", scenarios, ids=[str(i) for i in range(len(scenarios))])


@pytest.fixture(scope="module", autouse=True)
def aggregate():
    yield
    if counts["verified"] == counts["expected"]:
        print(
            json.dumps(
                dict(evidence="offline_two_service_rehearsal", physical_commands_sent=0, counts=dict(counts))
            )
        )


def enroll(config, tmp_path, monkeypatch, ids, changes):
    """Temporary fixture only. Never read any existing field registrations."""
    import site_property_turn as prop

    from ldm.mentor.nine_wire import LAMPS

    assert config["environment"] == "fixture"
    monkeypatch.setenv("PROGRAMDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    levels = {}
    for change in changes:
        if change.wire == "l":
            allowed = levels.setdefault(change.name, [])
            for value in (change.old, change.goal):
                if value not in allowed:
                    allowed.append(value)
    assert levels
    properties = [
        dict(
            label=LAMPS[name],
            name=name,
            room_id=201,
            node_id=ids[name],
            product_type=3,
            property="brightness_percent",
            values=values,
            physical_target_confirmed=True,
            manual_control="app",
        )
        for name, values in levels.items()
    ]
    registration = dict(
        actor=config["actor"],
        thread=config["thread"],
        expires_at=config["expires_at"],
        gateway_identity="synthetic",
        properties=properties,
    )
    for name, key, prefix in (
        ("web_key", b"fixture-service-key" * 3, "web_key"),
        ("web_score_key", b"test-only-property-key" * 3, "property_web_score_key"),
    ):
        f = tmp_path / (name + ".key")
        f.write_bytes(key)
        config[prefix + "_file"] = str(f)
        registration[name + "_sha256"] = hashlib.sha256(key).hexdigest()
    path = prop.property_policy_path(config)
    assert path.resolve().is_relative_to(tmp_path.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registration), encoding="utf8")
    config["property_policy_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert prop.property_policy(config) == registration


def test_mixed(experiment, lamp_group, monkeypatch, tmp_path, web_client):
    exercise_mixed(experiment, lamp_group, monkeypatch, tmp_path, web_client, counts)


def exercise_mixed(experiment, lamp_group, monkeypatch, tmp_path, web_client, counts, *, initial=None):
    from home_base_mixed import Sequence
    from home_base_office_power import baseline, frame

    from ldm.mentor.nine_wire import LAMPS

    (text, root, elapsed, changes), fault = experiment
    gateway, lamps, payload, _, legacy, _ = lamp_group
    assert gateway.address[0] == "127.0.0.1"
    initial = baseline() if initial is None else initial
    assert changes[0].before == initial
    for node, (name, p, level, k) in zip(lamps, initial, strict=True):
        node.update(n=name, params=dict(p=p, l=level, ct=k))
    ids = {n["n"]: n["id"] for n in lamps}
    handles = {m["name"]: m["handle"] for m in payload("fixture-map", False)["advice"]["members"]}
    enroll(legacy.config, tmp_path, monkeypatch, ids, changes)
    packets = []
    failures = []
    from site_lamp_turn import Handler

    send_error = Handler.send_error

    def log_error(self, code, *args, **kwargs):
        failures.append(code)
        return send_error(self, code, *args, **kwargs)

    monkeypatch.setattr(Handler, "send_error", log_error)
    original = gateway.respond

    def capture(query):
        if query["method"] == "gateway_set.prop":
            packets.append(deepcopy(query["nodes"]))
        return original(query)

    monkeypatch.setattr(gateway, "respond", capture)

    def sample():
        return _read(gateway, ids)

    def run(port, sequence, steps, restore=False):
        applied = []
        for i, step in enumerate(steps):
            message = f"{root}-{'restore' if restore else 'change'}-{i}"
            before = sample()
            assert sequence.begin(before, message) == step
            if fault == "before_second" and i == 1 and not restore:
                # Interrupt before dispatch. This must halt the sequence.
                with pytest.raises(ValueError, match="missing_execution_evidence"):
                    sequence.finish(None, sample(), label=LAMPS[step.name], handle=handles[step.name])
                with pytest.raises(ValueError, match="cannot_start_stage"):
                    sequence.begin(sample(), message)
                assert sequence.state == "requires_review" and frame(sample()) == step.before
                counts["stopped"] += 1
                return applied
            data = dict(
                port=port,
                message=message,
                text=text,
                elapsed=elapsed,
                observed=before,
                handles=handles,
                goals=[],
            )
            if restore:
                data.update(
                    text=f"把{step.name}亮度调回{step.goal}%" if step.wire == "l" else "恢复模拟房间电源",
                    elapsed=0,
                )
            if step.wire == "l":
                data.update(
                    level=(step.name, step.goal),
                    labels=LAMPS,
                    enrollment=legacy.config["property_policy_sha256"],
                )
            else:
                data.update(goals=[(step.name, step.goal)])
            index = len(packets)
            if not restore and i == 1 and fault == "changed_enrollment":
                # The actual HTTP handler must reject the stale second submission.
                path = tmp_path / "handler.json"
                raw = path.read_bytes()
                path.write_text(json.dumps(dict(json.loads(raw), thread="other-fixture")), encoding="utf8")
                try:
                    (refused,) = web_client(dict(data, once=True))
                    assert not refused and failures == [403] and len(packets) == index
                    with pytest.raises(ValueError, match="missing_execution_evidence"):
                        sequence.finish(refused, sample(), label=LAMPS[step.name], handle=handles[step.name])
                    assert sequence.state == "requires_review" and frame(sample()) == step.before
                    counts["refused"] += 1
                finally:
                    path.write_bytes(raw)
                return applied
            lost = not restore and (i, fault) in ((0, "lost_first"), (1, "lost_second"))
            (receipt,) = web_client(dict(data, once=lost))
            if lost:
                # Simulate disappearance between the web client and the coordinator.
                # The simulator observer, not the coordinator, owns test cleanup.
                assert len(packets) == index + 1 and frame(sample()) == step.after
                with pytest.raises(ValueError, match="missing_execution_evidence"):
                    sequence.finish(None, sample(), label=LAMPS[step.name], handle=handles[step.name])
                with pytest.raises(ValueError, match="cannot_start_stage"):
                    sequence.begin(sample(), message)
                assert sequence.state == "requires_review"
                counts["lost"] += 1
                return applied + [step]
            sequence.finish(receipt, sample(), label=LAMPS[step.name], handle=handles[step.name])
            assert len(packets) == index + 1
            (node,) = packets[-1]
            assert node["id"] == ids[step.name] and node["nt"] == 2 and node["set"] == {step.wire: step.goal}
            applied.append(step)
        assert sequence.state == "done"
        return applied

    with _local_service(gateway, legacy, tmp_path / "handler.json") as port:
        applied = run(port, Sequence(changes), changes)
        assert applied and frame(sample()) == applied[-1].after
        inverse = [c.inverse() for c in reversed(applied)]
        assert len(run(port, Sequence(inverse), inverse, True)) == len(applied)
    assert failures == ([403] if fault == "changed_enrollment" else [])
    assert frame(sample()) == initial
    assert gateway.mock_commands_sent == len(packets) == 2 * len(applied)
    counts["packets"] += len(packets)
    counts["verified"] += 1
    counts["restored"] += 1
