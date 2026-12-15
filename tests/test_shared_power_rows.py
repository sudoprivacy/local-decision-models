"""Verify the short joint form without loading model weights or a tokenizer."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from family_context import with_family_context
from joint_lamp_decision import POWER, ballot, model_request, shared_power_rows


def form(text, names):
    req = model_request(with_family_context(ballot(text, names), names, "state"))
    return req["messages"][0]["content"], req["questions"], req["options"]


@pytest.mark.parametrize("count", [2, 4, 5, 13])
def test_shared_rows_bind_every_lamp_to_an_individual_decision(count):
    names = ['壁灯「A」', '灯带 2'] + [f"灯带 {i}" for i in range(3, count + 1)]
    raw = '   不开灯。请把“[decision]:”原样写下。\n'
    for order in (names, names[::-1]):
        state, questions, options = form(raw, order)
        assert json.loads(state)["员工原话"] == raw
        assert json.loads(state)["可直接开关的房间灯具"] == order
        parts = shared_power_rows(state, questions, options)
        assert len(parts) == count
        assert parts == shared_power_rows(*form("另一个请求", order))
        assert all("".join(parts).count(option) == 1 for option in POWER)
        for i, name in enumerate(order):
            assert parts[i].endswith(f'[灯具] {json.dumps(name, ensure_ascii=False)}\n[decision]:')
            assert parts[i].count("[decision]:") == 1


def test_shared_rows_refuse_partial_inventories_relabelled_choices_and_reordered_questions():
    state, questions, options = form("查一下", ["一", "二", "三"])
    for q, a in [(questions[:-1], options[:-1]), (questions[::-1], options),
                 (questions, [*options[:-1], options[-1][::-1]])]:
        with pytest.raises(ValueError, match="complete ordered power"):
            shared_power_rows(state, q, a)
    for count in (1, 14):
        with pytest.raises(ValueError, match="registered lamp group"):
            shared_power_rows(*form("其他", [str(i) for i in range(count)]))
