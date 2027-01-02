import home_base_registered_lamp as check
import pytest
import torch
from test_home_base_shadow import KEYS, Head, inputs, scoring

from ldm.home_base import Device, Room

ROOM = Room("小厅", (Device("天台灯", "lamp"), Device("乙灯", "lamp"), Device("帘", "curtain")))
TEXT = "请把天台灯调亮到58%"


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    import test_home_base_shadow as fixture

    monkeypatch.setattr(fixture, "WINNERS", ("one", "on", "direct", "now", "one", "on", "combined"))
    root = tmp_path / "private"
    digest = check.shadow.export(root, KEYS, inputs(tmp_path))
    return check.shadow.load(root, digest=digest, base_digest=KEYS.base)


@pytest.mark.parametrize("arm", check.ARMS)
def test_unmodified_text_and_options(arm):
    original = check.questions(ROOM, TEXT, arm="original")
    new = check.questions(ROOM, TEXT, arm=arm)
    assert len(new) == 3 and new[1] == original[1]
    assert all(s["用户原话"] == TEXT for s, q in new)
    assert [q["options"] for s, q in original] == [q["options"] for s, q in new]
    assert (new == original) == (arm == "original")
    if arm == "segments":
        pieces = new[0][0]["本房间设备名在原话中的位置"]
        assert "".join(pieces.values()) == TEXT and pieces["登记名"] == "天台灯"


def test_each_arm_has_an_independent_binding_and_one_forward(candidate):
    calls, head, rows = [], Head(), []
    for arm in check.ARMS:
        ask = check.bind(candidate, base_digest=KEYS.base, head=head, score=scoring(head, calls), arm=arm)
        rec = ask(ROOM, "打开天台灯")
        assert (
            rec.decision == rec.proposed == rec.reviewed == check.home.Decision("write", (("天台灯", "on"),))
        )
        assert rec.inference_ms == 7 and not head._forward_pre_hooks
        assert rec.prompt == check.sha(check.encoded(check.questions(ROOM, "打开天台灯", arm=arm)))
        rows.append(rec)
    assert calls == [3] * len(check.ARMS)
    assert len(set(r.binding for r in rows)) == len(set(r.prompt for r in rows)) == len(check.ARMS)
    assert rows[0].prompt == check.frames.identify(ROOM, "打开天台灯").binding


@pytest.mark.parametrize("text", ["灯", "帘", "乙灯和天台灯", "天台灯和天台灯"])
def test_reject_out_of_scope_before_scoring(text):
    with pytest.raises(ValueError):
        check.questions(ROOM, text, arm="context")


@pytest.mark.parametrize("fault", ["missing", "extra", "change", "reorder", "wrong_base", "unknown_arm"])
def test_supervised_or_invalid_inputs_not_accepted(candidate, fault):
    head = Head()

    def score(batch):
        n = len(batch)
        ids = list(range(n))
        if fault == "reorder":
            ids.reverse()
        for _ in range({"extra": 2, "missing": 0}.get(fault, 1)):
            head(
                torch.ones(n, 2, 3),
                torch.zeros(n, 2, 7),
                dict(n_options=[len(q["options"]) for s, q in batch], record_index=ids),
            )
        if fault == "change":
            batch[0][0]["用户原话"] = "其他"
        return [[1 / len(q["options"])] * len(q["options"]) for s, q in batch], 8

    with pytest.raises(ValueError):
        check.bind(
            candidate,
            base_digest=KEYS.plan if fault == "wrong_base" else KEYS.base,
            head=head,
            score=score,
            arm="bogus" if fault == "unknown_arm" else "segments",
        )(ROOM, TEXT)
    assert not head._forward_pre_hooks


@pytest.mark.parametrize("bank", ["scope", "purpose", "speaker"])
def test_reject_foreign_judgments_before_projection(candidate, monkeypatch, bank):
    from dataclasses import replace

    model, method = {
        "scope": (check.shadow.routes, "predict"),
        "purpose": (check.plans, "purposes"),
        "speaker": (check.shadow.speaker, "predict"),
    }[bank]
    saved = getattr(model, method)

    def score_other_input(*args, **kwargs):
        (item,) = saved(*args, **kwargs)
        return (replace(item, binding="f" * 64),)

    monkeypatch.setattr(model, method, score_other_input)
    head = Head()
    ask = check.bind(candidate, base_digest=KEYS.base, head=head, score=scoring(head, []), arm="context")
    with pytest.raises(ValueError, match="wrong_registered_judgment"):
        ask(ROOM, TEXT)
    assert not head._forward_pre_hooks


@pytest.mark.parametrize("arm", check.ARMS)
def test_no_promotion_after_a_speaker_veto(tmp_path, monkeypatch, arm):
    import test_home_base_shadow as fixture

    monkeypatch.setattr(fixture, "WINNERS", ("one", "on", "direct", "now", "one", "on", "combined"))
    root = tmp_path / "negative"
    digest = check.shadow.export(root, KEYS, inputs(tmp_path, negative=True))
    candidate = check.shadow.load(root, digest=digest, base_digest=KEYS.base)
    head = Head()
    ask = check.bind(candidate, base_digest=KEYS.base, head=head, score=scoring(head, []), arm=arm)
    result = ask(ROOM, "亮起天台灯")
    assert result.proposed == result.reviewed == check.home.Decision("write", (("天台灯", "on"),))
    assert result.decision == check.home.Decision("stop")


def test_unchanged_visible_inputs_still_bind_the_entire_catalog(candidate):
    head = Head()
    ask = check.bind(candidate, base_digest=KEYS.base, head=head, score=scoring(head, []), arm="segments")
    a = ask(ROOM, TEXT)
    # Dropping the curtain is invisible to this request. Dropping the other
    # lamp also changes the set of legal scope choices for the first question.
    b = ask(Room(ROOM.name, ROOM.devices[:2]), TEXT)
    c = ask(Room(ROOM.name, ROOM.devices[:1]), TEXT)
    assert a.prompt == b.prompt and a.binding != b.binding
    assert a.prompt != c.prompt and a.binding != c.binding


@pytest.mark.parametrize(
    "text",
    [
        "天台灯打开",
        "给天台灯调成3200K",
        "查看天台灯",
        "关闭别的房间的天台灯",
        "帘拉开",
        "打开乙灯关天台灯",
        "拉开帘并开乙灯",
    ],
)
def test_room_calls_one_fixed_prompt_and_never_returns_features(candidate, text):
    head = Head()
    calls = []
    captured = []

    def score(rows):
        captured.append(rows)
        return scoring(head, calls)(rows)

    run = check.bind_room(candidate, base_digest=KEYS.base, head=head, score=score)
    reply = run(ROOM, text)
    assert len(captured) == len(calls) == 1
    frame = check.frames.identify(ROOM, text)
    if frame.kinds == ("lamp",):
        assert captured[0] == check.questions(ROOM, text, arm="context")
        trial = check.bind(
            candidate, base_digest=KEYS.base, head=head, score=scoring(head, []), arm="context"
        )(ROOM, text)
        assert reply["binding"] == trial.binding
        assert (reply["route"], reply["steps"], reply["preserve"]) == (
            trial.decision.route,
            trial.decision.steps,
            trial.decision.preserve,
        )
    else:
        assert reply == candidate.bind(base_digest=KEYS.base, head=head, score=scoring(head, []))(ROOM, text)
        assert check.sha(check.encoded(captured[0])) == frame.binding
    assert set(reply) == {
        "schema",
        "mode",
        "executed",
        "scheduled",
        "cloud",
        "binding",
        "route",
        "steps",
        "preserve",
        "inference_ms",
    }
    assert reply["mode"] == "advice" and not any(reply[k] for k in ("executed", "scheduled", "cloud"))


def test_room_no_second_attempt_on_failure_or_unknown_object(candidate):
    head = Head()
    calls = []

    def broken(rows):
        calls.append(rows)
        raise RuntimeError("engine error")

    run = check.bind_room(candidate, base_digest=KEYS.base, head=head, score=broken)
    with pytest.raises(ValueError):
        run(ROOM, "打开没有登记的设备")
    assert not calls
    with pytest.raises(RuntimeError, match="engine error"):
        run(ROOM, TEXT)
    assert len(calls) == 1 and not head._forward_pre_hooks


def sample():
    return {
        "devices": [
            {
                "label": "LOCAL_1",
                "display_name": "天台灯",
                "product_type": 3,
                "state": {"power": False, "note": "LOCAL_2"},
            },
            {"label": "LOCAL_3", "display_name": "壁灯", "product_type": 3, "state": {}},
        ],
        "request_id": "LOCAL_4",
    }


def test_snapshot_frozen_private_and_checked_against_other_rooms(candidate):
    observed = []

    def score(batch):
        observed.append(batch)
        return scoring(head, [])(batch)

    head = Head()
    snapshot = sample()
    run = check.bind_snapshot(
        candidate,
        base_digest=KEYS.base,
        head=head,
        score=score,
        name="小厅",
        snapshot=snapshot,
        registered_rooms=("小厅", "阁楼", "LOCAL_5"),
    )
    snapshot["devices"].clear()
    a = run("打开天台灯")
    assert a["steps"] == [{"device": "天台灯", "operation": "on"}] and a["route"] == "write"
    assert a["mode"] == "advice" and not any(a[k] for k in ("executed", "cloud", "scheduled"))
    assert a["schema"] == check.VERSION and "LOCAL_" not in str((observed, a))
    b = run("打开阁楼的天台灯")
    assert b["route"] == "stop" and b["steps"] == [] and b["abstained"] == "room_conflict"
    other = check.bind_snapshot(
        candidate,
        base_digest=KEYS.base,
        head=head,
        score=score,
        name="小厅",
        snapshot=sample(),
        registered_rooms=("小厅",),
    )
    c = other("打开天台灯")
    assert c["request_binding"] != a["request_binding"] and observed[0] == observed[2]
    assert len(observed) == 3
    assert "LOCAL_" not in str((a, b, c, observed))


@pytest.mark.parametrize("registry", [(), ("阁楼",), ["小厅"], ("小厅", "小厅")])
def test_snapshot_checks_catalog_before_inference(candidate, registry):
    with pytest.raises(ValueError):
        check.bind_snapshot(
            candidate,
            base_digest=KEYS.base,
            head=Head(),
            score=lambda rows: pytest.fail(),
            name="小厅",
            snapshot=sample(),
            registered_rooms=registry,
        )


def omission_files(folder, *, veto=True, reverse=False):
    import home_base_address_review as address
    import home_base_span_replay as archive

    folder.mkdir()
    items = []
    design = "1" * 64
    vocabularies = ((), (address.rooms.MARKER,))
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for i, chars in enumerate(reversed(vocabularies) if reverse else vocabularies):
            model = address.spans.Tagger(chars).eval()
            for parameter in model.parameters():
                parameter.zero_()
            model.project.bias[address.spans.EXTRA] = 20 if veto else -20
            raw = archive.serialize(model, design=design, chars=chars)
            (folder / f"{i}.safetensors").write_bytes(raw)
            items.append([check.sha(raw), design, chars])
    manifest = check.encoded(items)
    (folder / "manifest.json").write_bytes(manifest)
    return dict(review_directory=folder, review_digest=check.sha(manifest))


def snapshot_runner(candidate, calls, rooms=("小厅", "阁楼"), **options):
    head = Head()
    return check.bind_snapshot(
        candidate,
        base_digest=KEYS.base,
        head=head,
        score=scoring(head, calls),
        name="小厅",
        snapshot=sample(),
        registered_rooms=rooms,
        **options,
    )


def test_omission_check_can_only_withhold_and_never_rescores(candidate, tmp_path):
    calls = []
    plain = snapshot_runner(candidate, calls)
    approved = snapshot_runner(candidate, calls, **omission_files(tmp_path / "quiet", veto=False))
    options = omission_files(tmp_path / "alert")
    reviewed = snapshot_runner(candidate, calls, **options)
    other_registry = snapshot_runner(candidate, calls, ("小厅",), **options)
    a, b, c, d = (ask("打开天台灯") for ask in (plain, approved, reviewed, other_registry))
    assert a["route"] == b["route"] == "write" and a["steps"] == b["steps"]
    assert len({x["request_binding"] for x in (a, b, c, d)}) == 4
    for x in (c, d):
        assert x["route"] == "stop" and x["steps"] == x["preserve"] == []
        assert x["abstained"] == "possible_unregistered_target"
        assert not any(x[k] for k in ("executed", "cloud", "scheduled"))
    assert reviewed("打开阁楼的天台灯")["abstained"] == "room_conflict"
    assert calls == [3] * 5


@pytest.mark.parametrize("fault", ["directory", "digest", "mismatch", "changed", "reverse", "missing", "bad"])
def test_untrusted_review_fails_before_scoring(candidate, tmp_path, fault):
    root = tmp_path / "review"
    args = omission_files(root, reverse=fault == "reverse")
    if fault in {"directory", "digest"}:
        del args["review_" + fault]
    if fault == "mismatch":
        args["review_digest"] = "2" * 64
    if fault == "changed":
        (root / "0.safetensors").write_bytes(b"unknown")
    if fault in {"missing", "bad"}:
        raw = check.encoded([] if fault == "missing" else [0, 1])
        (root / "manifest.json").write_bytes(raw)
        args["review_digest"] = check.sha(raw)
    calls = []
    with pytest.raises(ValueError):
        snapshot_runner(candidate, calls, **args)
    assert not calls


def test_omission_removes_preservation_too_and_never_changes_reads(tmp_path):
    heads = check._load_review(tmp_path / "review", omission_files(tmp_path / "review")["review_digest"])
    write = check.home.Decision("write", (("天台灯", "on"),), ("乙灯",))
    assert check._review(ROOM, "请打开天台灯，乙灯不动", ("小厅",), write, heads) == check.home.Decision(
        "stop"
    )
    read = check.home.Decision("read", (("天台灯", "status"),))
    assert check._review(ROOM, "看看天台灯", ("小厅",), read, heads) is read
