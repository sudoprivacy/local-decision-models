"""Adversarial transfer and end-to-end local replay using only synthetic weights."""

import json
from dataclasses import replace

import pytest
from test_home_base_contact_kit import contact as contact_fixture
from test_home_base_contact_kit import planner as planner_fixture
from test_home_base_edit_kit import make
from test_home_base_purpose_panel import panel as panel_fixture

# Use the upstream synthetic package builders unchanged.
contact, planner, panel = contact_fixture, planner_fixture, panel_fixture


@pytest.fixture
def prepared(planner, panel, tmp_path):  # noqa: F811
    import home_base_request_kit as kit

    _, args = planner
    model = args[0]
    root = tmp_path / "kit"
    root.mkdir()
    pin = kit.edits.core.build(*args[:-1], root / "planner")["digest"]
    rev = kit.edits.pack(root / "edits", pin, make(kit.edits, tmp_path))
    members = tuple(panel[1](i, target) for i, target in enumerate((0, 2, 2)))
    return kit, model, root, pin, rev, members


def record():
    return dict(
        room="样板房",
        registered_rooms=["样板房"],
        snapshot=dict(devices=[dict(label="甲灯", product_type=3, state=dict(power=False))]),
        text="打开甲灯",
    )


@pytest.mark.parametrize("count", [True, False])
def test_one_offline_identity_and_one_scorer(prepared, tmp_path, monkeypatch, count):
    kit, model, root, pin, rev, members = prepared
    digest = kit.seal(model, root, pin, rev, members, check_count=count)
    details = kit.verify(model, root, digest)
    assert details["check_count"] is count and details["purpose_reviewers"] == 3
    assert details["planner"] == pin and details["edits"] == rev
    assert details["device_commands"] == 0 and details["mode"] == "advice"
    assert str(tmp_path) not in str(details) and b"private" not in (root / "request.json").read_bytes()
    init, calls, checks = [], [], []
    real = kit.edits.core.contact.preview.build

    def watch(score, **options):
        # The inner weight decoder validates its own options before the kit binds count.
        checks.append((score is not None, options["models"].get("check_count")))
        return real(score, **options)

    def runtime(base, adapter, receipt):
        init.append((base, adapter))

        def score(xs):
            rec = record()
            coverage = kit.panel.purpose.coverage
            questions = coverage.turn.questions(coverage._input(rec), rec["text"])
            assert xs == [(q["state"], q["question"]) for q in questions]
            calls.append(len(xs))
            return [
                [float(k == code) for k in q["codes"]]
                for q, code in zip(questions, ("stop", "stop", "hold"), strict=True)
            ], 1

        return score

    monkeypatch.setattr(kit.edits.core.contact.base.replay, "runtime", runtime)
    monkeypatch.setattr(kit.edits.core.contact.preview, "build", watch)
    src, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    src.write_bytes((kit.encoded(record()) + b"\n") * 2)
    report = kit.replay(model, root, digest, src, out)
    assert report["proposals"] == 2 and report["output_digest"] == kit.sha(out.read_bytes())
    assert report["digest"] == digest and report["input_digest"] == kit.sha(kit.encoded([record()] * 2))
    assert init == [(model, root / "planner" / "core" / "adapter")]
    assert calls == [3, 3]
    assert checks == [(False, None), (False, count), (True, count)]
    for row in map(json.loads, out.read_bytes().splitlines()):
        assert row["plan"]["route"] == "stop" and row["plan"]["executed"] is False
        assert row["plan"]["steps"] == [] and row["review_ms"] >= 0
    with pytest.raises(ValueError, match="new_private_result"):
        kit.replay(model, root, digest, src, out)


def test_verified_objection_clears_whole_proposal(prepared, monkeypatch):
    kit, model, root, pin, rev, members = prepared
    digest = kit.seal(model, root, pin, rev, members, check_count=True)
    coverage = kit.panel.purpose.coverage
    rec = record()
    plan = dict(
        mode="advice",
        executed=False,
        schema=coverage.turn.VERSION,
        request_binding=coverage.turn.binding(coverage._input(rec), rec["text"]),
        route="write",
        steps=[dict(device="甲灯", operation="on")],
        preserve=[],
        inference_ms=3,
    )
    original = dict(
        trial=coverage.PREVIEW_VERSION,
        record=kit.sha(kit.encoded(rec)),
        plan=plan,
        explicit_preserve=[],
        withdrawn=[],
        review_ms=2,
    )
    monkeypatch.setattr(kit.edits.core.contact.base.replay, "runtime", lambda *a: None)
    monkeypatch.setattr(kit.edits, "_wrap", lambda *a: lambda _: original)
    out = kit.load(model, root, digest)(rec)
    assert out["plan"]["route"] == "stop" and out["plan"]["steps"] == []
    assert out["plan"]["abstained"] == "outstanding_request"
    assert out["review_ms"] >= 2 and plan["route"] == "write"
    assert original["plan"]["steps"] and out["plan"]["executed"] is False


@pytest.mark.parametrize("issue", ["option", "count", "planner", "edits", "weights", "repeated"])
def test_failed_seal_never_publishes(prepared, issue):
    kit, model, root, pin, rev, members = prepared
    if issue == "count":
        members = members[:2]
    if issue == "planner":
        pin = "a" * 64
    if issue == "edits":
        rev = "a" * 64
    if issue == "weights":
        members = (replace(members[0], digest="0" * 64), *members[1:])
    if issue == "repeated":
        members = (members[1], *members[1:])
    with pytest.raises(ValueError):
        kit.seal(model, root, pin, rev, members, check_count=1 if issue == "option" else True)
    assert not (root / "request.json").exists()


@pytest.mark.parametrize(
    "issue", ["runtime", "flipped", "purpose", "planner", "edits", "base", "extra", "missing", "pin"]
)
def test_changed_kit_rejected_before_scorer(prepared, issue, monkeypatch):
    kit, model, root, pin, rev, members = prepared
    digest = kit.seal(model, root, pin, rev, members, check_count=True)
    monkeypatch.setattr(kit.edits.core.contact.base.replay, "runtime", lambda *a: pytest.fail("loaded"))
    path = root / "request.json"
    if issue in ("runtime", "flipped"):
        fields = json.loads(path.read_bytes())
        if issue == "runtime":
            fields["runtime"].clear()
        else:
            fields["check_count"] = False
        path.write_bytes(kit.encoded(fields))
        if issue == "runtime":
            digest = kit.sha(path.read_bytes())
    elif issue == "pin":
        digest = "0" * 64
    elif issue == "missing":
        (root / "purpose1.safetensors").unlink()
    else:
        target = {
            "purpose": root / "purpose2.safetensors",
            "planner": root / "planner" / "review.safetensors",
            "edits": root / "edits" / "order0.safetensors",
            "base": model / "part.safetensors",
            "extra": root / "other",
        }[issue]
        target.write_bytes(b"bad")
    with pytest.raises(ValueError):
        kit.load(model, root, digest)


@pytest.mark.parametrize("issue", ["untrusted", "duplicate", "in_kit", "in_model", "empty", "incomplete"])
def test_invalid_batch_creates_no_output(prepared, issue, monkeypatch, tmp_path):
    kit, model, root, pin, rev, members = prepared
    digest = kit.seal(model, root, pin, rev, members, check_count=True)
    src, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    rec = kit.encoded(record())
    src.write_bytes(
        rec + b"\n" + {"empty": b"\n", "untrusted": b"{}", "duplicate": b'{"a":1,"a":2}'}.get(issue, rec)
    )
    if issue in ("in_kit", "in_model"):
        out = (root if issue == "in_kit" else model) / "out.jsonl"
    calls = []

    def fail_late(item):
        calls.append(item)
        if len(calls) == 2:
            raise ValueError("failed")
        return {}

    monkeypatch.setattr(kit, "_load", lambda *a: ({}, fail_late))
    with pytest.raises(ValueError):
        kit.replay(model, root, digest, src, out)
    assert len(calls) == (2 if issue == "incomplete" else 0)
    assert not out.exists()
