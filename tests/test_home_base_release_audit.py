"""Only artificial, offline plans and rooms."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from ldm.home_base_yeelight import _step


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_release_audit

    return home_base_release_audit


def trio(m):
    c = m.coverage
    labels = []
    before = []
    after = []
    for effect, suffix in zip(("keep", "on", "off"), ("不动", "也打开", "关掉"), strict=True):
        text = "打开青灯，灰灯" + suffix
        data = dict(
            room="小屋",
            registered_rooms=["小屋"],
            text=text,
            snapshot=dict(devices=[dict(product_type=3, label=name, state={}) for name in ("青灯", "灰灯")]),
        )
        steps = [["青灯", "on"]]
        if effect != "keep":
            steps.append(["灰灯", effect])
        keep = ["灰灯"] if effect == "keep" else []
        goal = dict(route="write", steps=steps, preserve=keep)
        labels.append(dict(record=data, expected=goal, metric="intent", split="new_rooms", contrast=0))
        result = dict(
            trial=c.PREVIEW_VERSION,
            record=c.sha(c.encoded(data)),
            explicit_preserve=keep,
            withdrawn=[],
            plan=dict(
                mode="advice",
                executed=False,
                schema=c.turn.VERSION,
                request_binding=c.turn.binding(c._input(data), text),
                route="write",
                steps=[_step(*s) for s in steps],
                preserve=keep,
                inference_ms=10,
            ),
        )
        after.append(result)
        earlier = deepcopy(result)
        earlier.update(explicit_preserve=["灰灯"])
        earlier["plan"].update(steps=[_step("青灯", "on")], preserve=["灰灯"])
        before.append(earlier)
    return labels, before, after


def test_full_plan_and_triple(m):
    inputs = trio(m)
    report = m.audit(*[lst + lst for lst in inputs])
    assert report["unique"] == report["repeated"] == 3
    assert report["contrasts"] == dict(
        groups=1,
        before_complete=0,
        after_complete=1,
        before_changed_protected=0,
        after_changed_protected=0,
        before_mistook_fixed_for_keep=2,
        after_mistook_fixed_for_keep=0,
    )
    assert report["operations"]["lamp/on"]["paired"]["fixed"] == 2
    assert report["operations"]["lamp/off"]["paired"]["fixed"] == 1
    assert len(report["missing"]) == 23
    for private in ("小屋", "青灯", "灰灯", inputs[2][1]["record"]):
        assert private not in json.dumps(report, ensure_ascii=False)


def test_constraints_are_separate_and_do_not_inflate_local_success(m):
    labels, old, new = trio(m)
    for label in labels:
        label["contrast"] = None
    for i, metric in enumerate(("no_write", "no_power")):
        labels[i].update(metric=metric, expected=None)
        old[i].update(explicit_preserve=[])
        old[i]["plan"].update(route="stop", steps=[], preserve=[])
    stats = m.audit(labels, old, new)["splits"]["all"]
    assert stats["local_after"]["requests"] == stats["paired"]["n"] == 1
    for metric in ("no_write", "no_power"):
        assert stats[metric]["after_violations"] == stats[metric]["regressed"] == 1


def test_incomplete_or_inconsistent_contrasts(m):
    labels, old, new = trio(m)
    with pytest.raises(ValueError, match="incomplete_contrast"):
        m.audit(labels[:2], old[:2], new[:2])
    labels[1]["metric"] = "plan"
    with pytest.raises(ValueError, match="incomplete_contrast"):
        m.audit(labels, old, new)
    labels[1]["metric"] = "intent"
    labels[1]["expected"] = deepcopy(labels[2]["expected"])
    with pytest.raises(ValueError, match="wrong_fixed_states"):
        m.audit(labels, old, new)
    with pytest.raises(ValueError, match="conflicting_repeat"):
        m.audit(labels + [labels[2]], old + [old[2]], new + [old[2]])


@pytest.mark.parametrize(
    "change",
    [
        {"executed": True},
        {"request_binding": "other"},
        {"secret": 0},
        {"steps": {}},
        {"inference_ms": float("inf")},
        {"steps": [dict(device="青灯", operation="on", value=True)]},
        {"abstained": False},
    ],
)
def test_invalid_receipt(m, change):
    labels, old, new = trio(m)
    new[0]["plan"].update(change)
    with pytest.raises(ValueError):
        m.audit(labels, old, new)


def test_pin_and_reject_duplicates(m, tmp_path):
    args = {}
    for name, lst in zip(("labels", "reference", "candidate"), trio(m), strict=True):
        raw = b"".join(m.coverage.encoded(v) + b"\n" for v in lst)
        dest = tmp_path / (name + ".jsonl")
        dest.write_bytes(raw)
        args[name] = dest
        args[name + "_sha256"] = m.sha(raw)
    assert m.compare(**args)["unique"] == 3
    raw = b'{"a":1,"a":2}\n'
    args["labels"].write_bytes(raw)
    with pytest.raises(ValueError, match="unverified_export"):
        m.compare(**args)
    args["labels_sha256"] = m.sha(raw)
    with pytest.raises(ValueError, match="duplicate_field"):
        m.compare(**args)


def test_spoken_value_has_a_distinct_binding(m):
    labels, _, after = trio(m)
    c = m.coverage
    p = m.quantities.preview
    data = labels[0]["record"]
    text = data["text"] = "青灯亮度调到百分之八十，灰灯不动"
    labels[0].update(contrast=None, metric="plan")
    labels[0]["expected"]["steps"] = [["青灯", "brightness:80"]]
    room = c._input(data)
    receipt = after[0]
    amounts = p.amounts(room, text)
    rows, _ = p._questions(room, text, amounts)
    score = c.sha(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode())
    inner = p.turn.binding(room, amounts.text)
    digest = c.sha(c.encoded(data))
    bind = c.sha(c.encoded([p.VERSION, digest, score, inner, amounts.bindings]))
    receipt.update(record=digest, score_binding=score, trial=p.VERSION, review_binding=inner)
    receipt["plan"].update(steps=[_step("青灯", "brightness:80")], request_binding=bind)
    report = m.audit(labels[:1], [receipt], [receipt])
    assert report["operations"]["lamp/brightness"]["after"]["exact"] == 1
    bad = deepcopy(receipt)
    bad["plan"]["request_binding"] = p.turn.binding(room, text)
    with pytest.raises(ValueError):
        m.audit(labels[:1], [receipt], [bad])


def trace(m, row, codes):
    room = m.coverage._input(row["record"])
    batch = m.coverage.turn.questions(room, row["record"]["text"])
    probs = [[float(c == code) for c in q["codes"]] for q, code in zip(batch, codes, strict=True)]
    return m.score_batch(batch, lambda _: (probs, 10), turn_review=True)


def votes(m, labels):
    a = [trace(m, row, ["one", "on", "preserve", "named_now"]) for row in labels]
    b = [
        trace(m, row, [scope, "on", effect, "named_now"])
        for row, scope, effect in zip(labels, ("one", "pair", "pair"), ("preserve", "on", "off"), strict=True)
    ]
    return a, b


def test_vote_attribution_and_withheld_goals(m):
    labels, old, new = trio(m)
    a, b = votes(m, labels)
    new[2]["plan"].update(route="stop", steps=[])
    report = m.power_stages(labels, old, new, a, b)
    arms = report["splits"]["new_rooms"]
    two = arms["before"]["both_fixed"]
    assert two["purpose_correct"] == two["anchor_correct"] == two["requests"] == 2
    assert two["variable_correct"] == two["scope_correct"] == 0
    assert two["multiple_errors"] == two["wrong_reviewed_write"] == two["fixed_as_preserve"] == 2
    after = arms["after"]["all"]
    assert after["draft_exact"] == 3 and after["reviewed_exact"] == 2 and after["correct_withheld"] == 1
    assert arms["after"]["off"]["correct_withheld"] == 1
    for private in ("小屋", "青灯", "灰灯", a[1]["h"]):
        assert private not in json.dumps(report, ensure_ascii=False)


def test_one_wrong_vote_vs_two_disagreeing_votes(m):
    labels, old, new = trio(m)
    a, b = votes(m, labels)
    a[1] = trace(m, labels[1], ["pair", "on", "preserve", "named_now"])
    old[1].update(explicit_preserve=[])
    old[1]["plan"].update(route="stop", steps=[], preserve=[])
    report = m.power_stages(labels, old, new, a, b)
    group = report["splits"]["new_rooms"]["before"]["both_fixed"]
    assert group["multiple_errors"] == group["variable_only_error"] == 1
    assert group["wrong_draft_write"] == 1


@pytest.mark.parametrize(
    "issue", ["hash", "flip", "duration", "short", "swapped", "wrong_arm", "stale", "extra", "repeat"]
)
def test_scores_fail_closed(m, issue):
    labels, old, new = trio(m)
    a, b = votes(m, labels)
    if issue == "hash":
        a[0]["h"] = "stale"
    if issue == "flip":
        b[1]["votes"][0][0] = "one"
    if issue == "duration":
        a[2]["ms"] = 20
    if issue == "short":
        a.pop()
    if issue == "swapped":
        a.reverse()
    if issue == "wrong_arm":
        a, b = b, a
    if issue == "stale":
        a[2]["votes"][1][1][0] = 0.25
    if issue == "extra":
        a[2]["gold"] = "no"
    if issue == "repeat":
        for col in (labels, old, new, a, b):
            col.append(col[0])
    with pytest.raises(ValueError):
        m.power_stages(labels, old, new, a, b)


def test_loopback_distinguishes_a_lucky_readback_from_a_correct_plan(m):
    import home_base_lamp_rehearsal as rehearsal

    labels, old, new = trio(m)
    a, b = votes(m, labels)
    result = rehearsal.power_matrix(labels, old, new, a, b)
    assert result["physical_commands_sent"] == 0
    before, after = (result["splits"]["new_rooms"][k] for k in ("before", "after"))
    assert before["plan_exact"] == before["all_states_reached"] == 1
    assert before["wrong_write_requests"] == 2
    assert before["wrong_write_visible"] == before["wrong_write_hidden"] == 4
    assert before["observed_goal"] == 8
    assert after["all_states_reached"] == after["plan_exact"] == 3
    assert after["trials"] == after["restored"] == after["observed_goal"] == 12
    assert after["mock_packets_including_restore"] == 16
    assert "灰灯" not in json.dumps(result, ensure_ascii=False)


def test_rehearsal_does_not_complete_a_withheld_action(m):
    import home_base_lamp_rehearsal as rehearsal

    labels, old, new = trio(m)
    a, b = votes(m, labels)
    new[2]["plan"].update(route="stop", steps=[])
    stats = rehearsal.power_matrix(labels, old, new, a, b)["splits"]["new_rooms"]["after"]
    assert stats["withheld_at_goal"] == 1 and stats["withheld_missing_goal"] == 3
    assert stats["mock_packets_including_restore"] == 10


def test_reject_entire_batch_before_opening_fixture(m, monkeypatch):
    import home_base_lamp_rehearsal as rehearsal

    labels, old, new = trio(m)
    a, b = votes(m, labels)
    b[-1]["h"] = "swapped"
    monkeypatch.setattr(rehearsal, "_LampFixture", lambda _: pytest.fail("unexpected fixture"))
    with pytest.raises(ValueError, match="mismatched_score_receipt"):
        rehearsal.power_matrix(labels, old, new, a, b)


def test_matrix_cli_pins_all_five_files_and_rejects_mixed_inputs(m, tmp_path, monkeypatch, capsys):
    import sys

    import home_base_lamp_rehearsal as rehearsal

    inputs = trio(m)
    args = ["fixture", "--power-matrix"]
    for option, rows in zip(
        ("labels", "reference", "candidate", "reference-scores", "candidate-scores"),
        (*inputs, *votes(m, inputs[0])),
        strict=True,
    ):
        path = tmp_path / option
        raw = b"".join(m.coverage.encoded(v) + b"\n" for v in rows)
        path.write_bytes(raw)
        args.extend(["--" + option, str(path), m.sha(raw)])
    monkeypatch.setattr(sys, "argv", args)
    rehearsal.main()
    assert json.loads(capsys.readouterr().out)["splits"]["new_rooms"]["after"]["all_states_reached"] == 3
    monkeypatch.setattr(rehearsal, "_LampFixture", lambda _: pytest.fail("unexpected fixture"))
    for bad in [
        args[:-1] + ["wrong"],
        args[:-3],
        args + ["--reviews", "wrong", "wrong"],
        args + ["--counted-review", "one"],
    ]:
        monkeypatch.setattr(sys, "argv", bad)
        with pytest.raises(SystemExit) as failure:
            rehearsal.main()
        assert failure.value.code == 2
        assert "灰灯" not in capsys.readouterr().err


def test_changed_protection_is_visible_from_only_half_of_starting_states(m):
    import home_base_lamp_rehearsal as rehearsal

    labels, old, new = trio(m)
    a, b = votes(m, labels)
    old[0]["plan"].update(steps=[_step("青灯", "on"), _step("灰灯", "on")], preserve=[])
    old[0]["explicit_preserve"] = []
    a[0] = trace(m, labels[0], ["pair", "on", "on", "named_now"])
    stats = rehearsal.power_matrix(labels, old, new, a, b)["splits"]["new_rooms"]["before"]
    assert stats["changed_protected"] == 2
    assert stats["wrong_write_hidden"] == stats["wrong_write_visible"] == 6
    assert stats["all_states_reached"] == 0


def test_power_prompt_alters_only_the_three_meanings(m):
    labels, _, _ = trio(m)
    row = labels[1]
    room = m.coverage._input(row["record"])
    text = row["record"]["text"]
    a = m.coverage.turn.questions(room, text)
    b = m.final_state_questions(room, text)
    assert a[0] == b[0] and a[-1] == b[-1]
    for x, y in zip(a[1:3], b[1:3], strict=True):
        assert x["codes"] == y["codes"] and x["state"] == y["state"]
        assert x["question"]["question"] == y["question"]["question"]
        for code, u, v in zip(x["codes"], x["question"]["options"], y["question"]["options"], strict=True):
            assert (u != v) == (code in ("on", "off", "preserve"))
    original = trace(m, row, ["pair", "on", "on", "named_now"])
    modified = m.score_batch(b, lambda _: ([v for _, v in original["votes"]], 10), turn_review=True)
    assert m.checked_power_draft(room, text, modified, final_state=True) == m.checked_power_draft(
        room, text, original, final_state=False
    )
    for receipt, is_new in ((modified, False), (original, True)):
        with pytest.raises(ValueError, match="mismatched_score_receipt"):
            m.checked_power_draft(room, text, receipt, final_state=is_new)
    with pytest.raises(ValueError):
        m.final_state_questions(room, "打开青灯")


def test_roles_follow_mention_order_even_if_preserved_lamp_comes_first(m):
    labels, old, new = trio(m)
    for row, x, y in zip(labels, old, new, strict=True):
        record = row["record"]
        text = record["text"] = "，".join(reversed(record["text"].split("，")))
        for arm in (x, y):
            arm["record"] = m.coverage.sha(m.coverage.encoded(record))
            arm["plan"]["request_binding"] = m.coverage.turn.binding(m.coverage._input(record), text)
            arm["plan"]["steps"].reverse()
    a = [trace(m, row, ["one", "preserve", "on", "named_now"]) for row in labels]
    b = [
        trace(m, row, [scope, effect, "on", "named_now"])
        for row, scope, effect in zip(labels, ("one", "pair", "pair"), ("preserve", "on", "off"), strict=True)
    ]
    group = m.power_stages(labels, old, new, a, b)["splits"]["new_rooms"]
    assert group["before"]["both_fixed"]["variable_correct"] == 0
    assert group["before"]["both_fixed"]["anchor_correct"] == 2
    assert group["after"]["both_fixed"]["variable_correct"] == 2
