"""Acceptance checks for the offline parallel turn question. No model or transport."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from ldm import home_base as h


@pytest.fixture
def turn(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_turn

    return home_base_turn


@pytest.fixture
def space():
    return h.Room("合成房间", tuple(h.Device(name, "lamp") for name in ("甲灯", "乙灯", "丙灯")))


def probs(rows, votes):
    return [[int(k == v) for k in row["codes"]] for row, v in zip(rows, votes, strict=True)]


@pytest.mark.parametrize(
    "text, labels, review",
    [
        ("开甲灯，乙灯不动", ["one", "on", "preserve"], "named_now"),
        ("开甲灯和乙灯", ["pair", "on", "on"], "named_now"),
        ("除甲灯之外都打开", ["others/on", "preserve"], "except_now"),
        ("灯全部关掉", ["all_off"], "room_now"),
        ("有哪些灯", ["inventory"], "observe"),
        ("甲灯开着吗", ["read", "status"], "observe"),
        ("一会儿打开甲灯", ["mentor", "stop"], "defer"),
        ("甲灯也别开", ["stop", "stop"], "hold"),
    ],
)
def test_same_batch_separate_intent_and_unchanged_targets(turn, space, text, labels, review):
    batch = turn.questions(space, text)
    original = turn.groups.questions(space, text)
    assert batch[:-1] == original
    assert batch[-1]["state"] == original[0]["state"]
    assert turn.binding(space, text) != turn.groups.binding(space, text)
    assert turn.category(labels[0]) == review
    (row,) = turn.training_rows(space, text, labels)
    assert json.loads(row["state"]) == batch[0]["state"]
    assert row["questions"] == [batch[-1]["question"] | {"gold": batch[-1]["codes"].index(review)}]
    called = []

    def score(queries):
        called.append(queries)
        assert len(queries) <= 4 and all("gold" not in q and s["用户原话"] == text for s, q in queries)
        assert queries == [(r["state"], r["question"]) for r in batch]
        return probs(batch, labels + [review]), 10

    assert turn.infer(space, text, score) == (turn.groups.resolve(space, text, labels), 10)
    assert len(called) == 1


def test_review_cannot_add_a_write_or_choose_new_endpoints(turn, space):
    text = "甲灯和乙灯"
    for draft in [
        ["stop", "stop", "stop"],
        ["one", "off", "preserve"],
        ["pair", "off", "on"],
        ["others/on", "preserve", "on"],
        ["others/on", "preserve", "off"],
        [None, "on", "off"],
    ]:
        original = turn.groups.resolve(space, text, draft)
        for v in [None, *turn.questions(space, text)[-1]["codes"]]:
            out = turn.resolve(space, text, draft + [v])
            if v == "defer":
                assert out == h.Decision("mentor")
            elif v is None or draft[0] is None or v != turn.category(draft[0]):
                assert out == h.Decision("stop")
            else:
                assert out == original
    with pytest.raises(ValueError):
        turn.resolve(space, text, ["one", "on", "preserve", "unknown"])
    with pytest.raises(ValueError):
        turn.training_rows(space, text, ["pair", "on", "preserve"])
    with pytest.raises(ValueError):
        turn.category("unknown")


def test_review_tie_and_integrity(turn, space):
    text = "甲灯开，乙灯不变"
    batch = turn.questions(space, text)
    p = probs(batch, ["one", "on", "preserve", "named_now"])
    p[-1] = [0.5, 0.5, 0, 0, 0, 0]
    assert turn.infer(space, text, lambda _: (p, 12))[0] == h.Decision("stop")

    def never(_):
        pytest.fail("invalid input reached the scoring engine")

    with pytest.raises(ValueError):
        turn.score_batch(batch, never)
    for bad in (batch[-1:], batch + [batch[-1]], batch[:-1], list(reversed(batch))):
        with pytest.raises(ValueError):
            turn.score_batch(bad, never, turn_review=True)
    for key in ("state", "codes", "question"):
        changed = deepcopy(batch)
        changed[-1][key] = batch[1][key]
        with pytest.raises(ValueError):
            turn.score_batch(changed, never, turn_review=True)


def test_trainer_and_grade_require_exact_schema(turn, tmp_path):
    import home_base_grade as g
    import home_base_prepare as prep
    import home_base_review as review
    import home_base_train as training

    def sample(room, op):
        lamp = room + "灯"
        if op == "on":
            return dict(room=room, text="打开" + lamp, labels=["one", "on"])
        if op == "stop":
            return dict(room=room, text="先别打开" + lamp, labels=["stop", "stop"])
        return dict(room=room, text="十秒后打开" + lamp, labels=["mentor", "stop"])

    data = dict(
        rooms=[dict(name=n, devices=[dict(name=n + "灯", kind="lamp")]) for n in ("甲", "乙", "丙", "丁")],
        train=[sample("甲", "on"), sample("甲", "stop"), sample("乙", "on"), sample("乙", "later")],
        held=[
            sample("丙", "on"),
            sample("丁", "on"),
            sample("丁", "stop"),
            sample("丁", "on") | {"text": "丁灯点亮"},
            sample("丁", "later"),
        ],
    )
    flags = dict(lamp_groups=True, turn_review=True)
    for opts in [
        dict(turn_review=True),
        dict(turn_review=1, lamp_groups=True),
        dict(**flags, deferred_supervision="route-only"),
    ]:
        with pytest.raises(ValueError):
            prep.prepare(data, 1, **opts)
    dest = tmp_path / "eval"
    signature = prep.write_bundle(data, dest, 1, **flags)["digest"]
    raw = (dest / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    train = (dest / "train.jsonl").read_bytes()
    assert training.training_data(raw, signature, train, **flags) == 1
    with pytest.raises(ValueError):
        training.training_data(raw, signature, train, lamp_groups=True)
    for name in ("source", "lamp_groups_source", "turn_review_source"):
        with pytest.raises(ValueError):
            prep.verify_interface(manifest | {name: "bad"}, **flags)
    lines = list(map(json.loads, train.splitlines()))
    lines[0]["questions"][0]["question"] = "wrong question"
    data2 = b"".join(prep.encoded(row) + b"\n" for row in lines)
    forged = deepcopy(manifest)
    forged["files"]["train.jsonl"] = prep.sha(data2)
    raw2 = prep.encoded(forged)
    with pytest.raises(ValueError, match="incorrect_review"):
        training.training_data(raw2, prep.sha(raw2), data2, **flags)
    batches = json.loads((dest / "held.private.json").read_bytes())

    def vote(batch, codes):
        return turn.score_batch(batch, lambda _: (probs(batch, codes), 9), turn_review=True)

    scores = [
        vote(b, c["labels"] + [turn.category(c["labels"][0])])
        for b, c in zip(batches, data["held"], strict=True)
    ]
    assert g.evaluate(dest, signature, scores, **flags)["plans"] == {"n": 5, "exact": 5}
    bad = scores.copy()
    bad[0] = vote(batches[0], ["one", "on", "hold"])
    bad[1] = vote(batches[1], ["one", "off", "hold"])
    bad[3] = vote(batches[3], ["one", "off", "named_now"])
    measured = g.evaluate(dest, signature, bad, reference=scores, **flags)
    assert measured["lost_write_plans"] == dict(review_only=1, review_and_original=1, devices_only=1)
    effect = measured["review_effect"]["exact"]
    assert effect["n"] == 5 and effect["intent_correct"] == 3
    assert effect["removed_write_errors"] == effect["lost_correct_writes"] == 1
    assert effect["persistent_write_errors"] == 1 and effect["new_write_errors"] == 0
    delayed = scores.copy()
    delayed[2] = vote(batches[2], ["stop", "stop", "defer"])
    delayed[4] = vote(batches[4], ["one", "on", "defer"])
    effect = g.evaluate(dest, signature, delayed, **flags)["review_effect"]["exact"]
    assert effect["recovered_deferrals"] == effect["new_false_deferrals"] == 1
    assert effect["removed_write_errors"] == 1 and effect["lost_correct_writes"] == 0
    spec = prep.encoded(dict(bundle=signature, history=1, pairs=[["cancel", 1, 2], ["timer", 3, 4]]))
    report = review.review(dest, spec, prep.sha(spec), reference=bad, candidate=scores, **flags)
    assert report["by_pair"]["all"]["candidate_both"] == 2
    assert report["by_pair"]["all"]["reference_both"] == 0
    assert report["offline_holds"] == []


@pytest.fixture
def joint_data():
    return dict(
        rooms=[
            dict(name="甲室", devices=[dict(name=n, kind="lamp") for n in ("甲灯", "乙灯", "丙灯")]),
            dict(name="丁室", devices=[dict(name="丁灯", kind="lamp")]),
        ],
        train=[
            dict(room="甲室", text="甲灯打开，乙灯保持", labels=["one", "on", "preserve"]),
            dict(room="甲室", text="先别开乙灯", labels=["stop", "stop"]),
            dict(room="甲室", text="等一会再开甲灯", labels=["mentor", "stop"]),
            dict(room="甲室", text="丙灯开了吗", labels=["read", "status"]),
            dict(room="甲室", text="关掉丙灯", labels=["one", "off"]),
            dict(room="甲室", text="全部灯都关上", labels=["all_off"]),
        ],
        held=[dict(room="丁室", text="打开丁灯", labels=["one", "on"])],
    )


def test_joint_keeps_only_applicable_targets(turn, joint_data, tmp_path):
    import home_base_prepare as prep
    import home_base_train as training

    flags = dict(lamp_groups=True, turn_review=True)
    opts = dict(**flags, joint_supervision=True)
    original, base = prep.prepare(joint_data, 21, **flags)
    dest = tmp_path / "joint"
    signature = prep.write_bundle(joint_data, dest, 21, **opts)["digest"]
    raw = (dest / "manifest.json").read_bytes()
    data = (dest / "train.jsonl").read_bytes()
    manifest = json.loads(raw)
    assert "joint_supervision" not in base and manifest["joint_supervision"] is True
    for filename in ("held.private.json", "answers.private.json"):
        assert (dest / filename).read_bytes() == original[filename]
    assert manifest["rows"] == 16 and manifest["distinct"] == 6
    room = prep.catalog(joint_data["rooms"])["甲室"]
    expected = []
    for case in joint_data["train"]:
        text, labels = case["text"], case["labels"]
        expected.extend(turn.training_rows(room, text, labels))
        roles = turn.groups.training_rows(room, text, labels)
        expected.extend(roles[:1] if labels[0] in ("stop", "mentor") else roles)
    assert sorted(data.splitlines()) == sorted(prep.encoded(r) for r in expected)
    assert training.training_data(raw, signature, data, **opts) == 4
    with pytest.raises(ValueError, match="invalid_joint_supervision"):
        training.training_data(raw, signature, data, **flags)
    with pytest.raises(ValueError, match="invalid_joint_supervision"):
        training.training_data(
            prep.encoded(base), prep.sha(prep.encoded(base)), original["train.jsonl"], **opts
        )
    for bad in (
        dict(joint_supervision=True),
        dict(**flags, joint_supervision=1),
        dict(**opts, deferred_supervision="route-only"),
    ):
        with pytest.raises(ValueError):
            prep.prepare(joint_data, 21, **bad)


def test_joint_checks_roles_even_with_matching_hashes(turn, joint_data):
    import home_base_prepare as prep
    import home_base_train as training

    flags = dict(lamp_groups=True, turn_review=True, joint_supervision=True)
    files, manifest = prep.prepare(joint_data, 44, **flags)
    rows = list(map(json.loads, files["train.jsonl"].splitlines()))

    def invalid(changed, reason, **updates):
        m = deepcopy(manifest) | updates
        data = b"".join(prep.encoded(r) + b"\n" for r in changed)
        m["files"]["train.jsonl"] = prep.sha(data)
        raw = prep.encoded(m)
        with pytest.raises(ValueError, match=reason):
            training.training_data(raw, prep.sha(raw), data, **flags)

    invalid(rows, "incorrect_joint_count", distinct=7)
    target = next(r for r in rows if "指定对象" in json.loads(r["state"]))
    changed = deepcopy(target)
    changed["state"] = json.dumps(json.loads(changed["state"]) | {"指定对象": "陌生灯"})
    invalid([changed if row is target else row for row in rows], "unknown_joint_device")
    duplicate = rows.copy()
    duplicate[duplicate.index(target) - 1] = target
    invalid(duplicate, "duplicate_joint_role")
    review = next(
        r
        for r in rows
        if r["questions"][0]["question"] == turn.review_question({})["question"]["question"]
        and set(json.loads(r["state"])["点名对象"]) == {"甲灯", "乙灯"}
    )
    bad = deepcopy(review)
    bad["questions"][0]["options"].reverse()
    invalid([bad if r is review else r for r in rows], "incorrect_review_training_row")
    bad = deepcopy(review)
    bad["questions"][0]["gold"] = turn.review_question({})["codes"].index("hold")
    invalid([bad if r is review else r for r in rows], "incorrect_joint_roles")
    rest = [r for r in rows if r is not review and json.loads(r["state"])["用户原话"] != "关掉丙灯"]
    invalid(rest, "missing_joint_review", distinct=5, rows=12)
