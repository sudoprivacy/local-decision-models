"""Contract checks for the bounded, synthetic contact decision trial."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from check_home_contact_request import cases, wide_cases, wide_room
from check_home_contact_request import test_room as small_room
from home_contact_request import contact_decision, contact_request_questions
from prepare_home_contact_request_trial import prepare


def test_choices_cover_each_registered_contact_in_both_directions():
    raw = "  前门第一路合上，后门不要动。 "
    rows = wide_room() + [{"label": "顶灯", "product_type": 3, "state": {"power": False}}]
    (state, _, choices), (direction_state, _, directions) = contact_request_questions(raw, rows)
    assert direction_state == state and set(directions) == {True, False, "undecided"}
    assert state["员工原话"] == raw
    assert len(state["登记触点"]) == 6
    assert {key for key in choices if isinstance(key, tuple)} == {
        (row["label"], int(channel)) for row in rows for channel in row["state"].get("channel_power", {})
    }
    assert {key for key in choices if isinstance(key, str)} == {"clarify", "multiple", "other"}
    assert len(set(choices.values())) == len(choices) == 13


def test_review_uses_complete_request_in_both_orders_and_checks_the_full_scope():
    from home_contact_request import score_contact_request

    raw = "  只动二路，其余原样。 "
    rows = [{**row, "online": True} for row in small_room()]
    label = rows[0]["label"]
    calls = []
    factor_answers = [label, 2, True, "single", label, 2, True, "clarify"]

    def batch(questions):
        calls.append(len(questions))
        half = len(questions) // 2
        for (state, q, forward), (again, q2, reverse) in zip(questions[:half], questions[half:], strict=True):
            assert state == again and state["员工原话"] == raw and q == q2
            assert list(forward) == list(reversed(reverse))
        answers = [(label, 2), True] * 2 if half == 2 else factor_answers
        return iter(answers), 20

    result = score_contact_request(raw, rows, batch)
    assert calls == [4, 8]
    assert result["target"] == label and result["inference_ms"] == 40
    assert result["room_contact"] == {"channel": 2, "goal": True, "before": False}
    rows[0]["state"]["channel_power"]["2"] = True
    assert score_contact_request(raw, rows, batch)["action"] == "keep"
    factor_answers[-1] = "multiple"
    assert score_contact_request(raw, rows, batch)["action"] == "clarify"
    rows[0]["online"] = False
    calls.clear()
    assert score_contact_request(raw, rows, batch)["action"] == "clarify"
    assert calls == [4]
    rows[0]["state"]["channel_power"] = None
    calls.clear()
    assert score_contact_request(raw, rows, batch)["action"] == "clarify" and calls == []


def test_specialist_checks_factor_agreement_and_an_independent_address():
    from home_contact_request import score_contact_request

    rows = [{**row, "online": True} for row in small_room()]
    label = rows[0]["label"]
    raw = "  现在只合上墙面面板第二路。  "
    forward = [label, 2, True, "single"]
    reverse = forward.copy()

    def batch(questions):
        assert len(questions) == 8
        for (state, prompt, options), (other, repeated, reversed_options) in zip(
                questions[:4], questions[4:], strict=True):
            assert state == other and state["员工原话"] == raw and prompt == repeated
            assert list(options) == list(reversed(reversed_options))
        return forward + reverse, 19

    address = (label, 2)

    def address_review(questions):
        assert len(questions) == 4
        assert all(state["员工原话"] == raw for state, _, _ in questions)
        return [address, True] * 2, 7

    def score():
        return score_contact_request(raw, rows, batch, address_review=address_review)

    assert score()["room_contact"] == {"channel": 2, "before": False, "goal": True}
    address = (label, 1)
    assert score() == {"target": "clarify", "action": "clarify", "inference_ms": 26}
    for index, alternative in enumerate((rows[1]["label"], 1, False, "clarify")):
        reverse[index] = alternative
        assert score() == {"target": "clarify", "action": "clarify", "inference_ms": 19}
        reverse[:] = forward
    forward[3] = reverse[3] = "multiple"
    assert score()["action"] == "clarify"


def test_duplicate_and_oversized_choice_spaces_are_rejected():
    first, second = small_room()
    with pytest.raises(ValueError, match="duplicate"):
        contact_request_questions("二路", [first, first])
    large = [{**second, "label": f"双路继电器{i}"} for i in range(7)]
    with pytest.raises(ValueError, match="16"):
        contact_request_questions("二路", large)


def test_held_intents_and_gold_addresses_match_each_layout():
    seen = set()
    for suite, devices in ((cases(), small_room()), (wide_cases(), wide_room())):
        for _, raw, expected in suite:
            assert raw not in seen
            seen.add(raw)
            (state, _, options), (_, _, dirs) = contact_request_questions(raw, devices)
            addr, goal = (
                (expected[:2], expected[2]) if isinstance(expected, tuple) else (expected, "undecided")
            )
            assert addr in options and goal in dirs and state["员工原话"] == raw
            assert contact_decision(addr, goal) == expected
    assert len(seen) == 42


def test_synthetic_labels_are_reproducible_and_held_texts_stay_out(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    design = prepare(first)
    assert prepare(second) == design
    assert design["rows"] == 320 and design["steps"] == 80
    held = {raw for _, raw, _ in json.loads((first / "held.private.json").read_bytes())}
    sizes = set()
    for line in (first / "data/train.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        state = json.loads(row["state"])
        (question,) = row["questions"]
        options = question["options"]
        assert state["员工原话"] not in held
        assert 0 <= question["gold"] < len(options) <= 16
        assert len(options) == len(set(options))
        sizes.add(len(state["登记触点"]))
    assert sizes == {2, 3, 6}


def test_factor_training_keeps_all_four_questions_and_separate_test_utterances(tmp_path):
    from check_home_contact_factors import factor_questions

    design = prepare(tmp_path, factors=True)
    assert (design["rows"], design["steps"]) == (512, 128)
    held = {text for _, text, _ in json.loads((tmp_path / "held.private.json").read_bytes())}
    assert len(held) == 54
    rows = [json.loads(line) for line in (tmp_path / "data/train.jsonl").read_bytes().splitlines()]
    counts = {}
    for row in rows:
        assert json.loads(row["state"])["员工原话"] not in held
        question, = row["questions"]
        assert 0 <= question["gold"] < len(question["options"]) <= 16
        counts[question["question"]] = counts.get(question["question"], 0) + 1
    assert counts == {question: 128 for _, question, _ in factor_questions("test", small_room())}


def test_comparison_keeps_incomplete_scope_and_order_flips_out_of_writes(tmp_path):
    from compare_home_contact_factors import read_purposes, read_run, summarize

    rows = []
    action = ["panel", 1, True]
    for case, expected, scopes in (("clear", action, ("clarify", "single")),
                                   ("compound", "multiple", ("multiple", "single"))):
        for rev, scope in zip((False, True), scopes, strict=True):
            for method in ("joint_address", "factors"):
                result = action if method == "joint_address" or scope == "single" else scope
                rows.append(dict(split="field", case=case, expected=expected, reverse=rev, method=method,
                                 choices=[*action, scope], actual=result, ms=100))
    path = tmp_path / "replay.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    stats = summarize(read_run([path]))
    assert stats["field/joint_address"]["wrong_writes"] == 1
    assert stats["field/factors"]["correct_writes"] == 0
    assert stats["field/cross_checked"]["correct_writes"] == 1
    assert stats["field/cross_checked"]["wrong_writes"] == 0
    assert stats["field/cross_checked"]["median_summed_scoring_ms"] == 400
    purposes_path = tmp_path / "purpose.jsonl"
    purpose_rows = [dict(split="field", case="clear", purpose="operate", operation="channel_write"),
                    dict(split="field", case="compound", purpose="hold", operation="hold")]
    purposes_path.write_text("\n".join(map(json.dumps, purpose_rows)))
    run = read_run([path])
    gated = summarize(run, read_purposes(purposes_path, run))["field/joint_address"]
    assert (gated["purpose_then_correct_writes"], gated["purpose_then_wrong_writes"]) == (1, 0)
    purposes_path.write_text(json.dumps(purpose_rows[0]))
    with pytest.raises(ValueError, match="does not match"):
        read_purposes(purposes_path, run)
    with pytest.raises(ValueError, match="duplicated"):
        read_run([path, path])
    path.write_text("\n".join(map(json.dumps, rows[:-1])))
    with pytest.raises(ValueError, match="incomplete"):
        read_run([path])
