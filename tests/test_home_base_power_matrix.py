"""No live device or supplied action is used to construct the observations."""

from copy import deepcopy

import home_base_power_matrix as grid
import pytest

TEXT = "打开筒灯，关掉射灯"


def captured(cell):
    room = grid.synthetic_room(TEXT, cell)
    states = grid.lamp_states(room)
    query = dict(
        schema=grid.native_power.SCHEMA,
        request_id=f"{cell:032x}",
        text=TEXT,
        lamps=states,
        observed_at=room["observed_at"],
        pair_only=True,
    )
    pair = dict(
        schema=query["schema"],
        request_id=query["request_id"],
        binding=grid.native_power._binding(query),
        observed_at=query["observed_at"],
        executed=False,
        review=None,
    )
    base = dict(mode="advice", model="home-decision-9b", inference_ms=10, executed=False)
    scores = dict(pair=pair, scene=base.copy(), room=dict(base, observed_at=query["observed_at"]))
    for name in grid.pair(TEXT):
        scores[name] = dict(base, lamp_name=name, power_before=states[name][0], model_action="unsupported")
        scores["excerpt:" + name] = scores[name].copy()
    return cell, query, scores


def test_all_starting_states_without_order_or_answer_leakage():
    rows = [captured(i) for i in (2, 0, 3, 1)]
    prior = deepcopy(rows)
    result = grid.check_matrix(TEXT, rows)
    assert rows == prior
    assert set(result) == {0, 1, 2, 3}
    assert {tuple(q["lamps"][n][0] for n in grid.pair(TEXT)) for _, q, _ in rows} == {
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    }
    for cell, q, _ in rows:
        assert grid.lamp_states(grid.synthetic_room("开射灯，关筒灯", cell)) == q["lamps"]
        assert all(q["lamps"][n] == [False, 85, 4000] for n in ("灯带1", "灯带2"))
        scores, quotes = result[cell]
        assert all(not k.startswith("excerpt:") for k in scores)
        assert len(quotes) == 2


@pytest.mark.parametrize(
    "fault", ["bits", "unrelated", "type", "binding", "time", "excerpt", "whole", "executed"]
)
def test_changed_cell_rejected(fault):
    cell, q, scores = captured(0)
    if fault == "bits":
        cell = 1
    if fault == "unrelated":
        q["lamps"]["灯带2"][0] = True
    if fault == "type":
        q["lamps"]["灯带2"][0] = 0
    if fault == "binding":
        scores["pair"]["binding"] = "0" * 64
    if fault == "time":
        scores["room"]["observed_at"] = "stale"
    if fault == "excerpt":
        scores["excerpt:筒灯"]["power_before"] = True
    if fault == "whole":
        scores["射灯"]["lamp_name"] = "筒灯"
    if fault == "executed":
        scores["scene"]["executed"] = True
    with pytest.raises(ValueError):
        grid.check_cell(TEXT, cell, q, scores)


def test_all_four_cells_have_independent_recordings():
    rows = [captured(i) for i in range(4)]
    with pytest.raises(ValueError, match="incomplete"):
        grid.check_matrix(TEXT, rows[:3])
    with pytest.raises(ValueError, match="reused"):
        grid.check_matrix(TEXT, [*rows, rows[0]])
    _, q, scores = rows[1]
    q["request_id"] = scores["pair"]["request_id"] = rows[0][1]["request_id"]
    scores["pair"]["binding"] = grid.native_power._binding(q)
    with pytest.raises(ValueError, match="reused"):
        grid.check_matrix(TEXT, rows)


@pytest.mark.parametrize("fault", ["model", "observed_at", "request_id"])
def test_identity_and_model_are_checked_even_if_correlated(fault):
    cell, q, scores = captured(1)
    if fault == "model":
        scores["room"]["model"] = "other"
    if fault == "observed_at":
        q[fault] = scores["room"][fault] = scores["pair"][fault] = "2026-12-26T08:29:00"
    if fault == "request_id":
        q[fault] = scores["pair"][fault] = ""
    scores["pair"]["binding"] = grid.native_power._binding(q)
    with pytest.raises(ValueError):
        grid.check_cell(TEXT, cell, q, scores)


@pytest.mark.parametrize("cell", [None, -1, True, 4, 1.0])
def test_bits_must_be_in_range(cell):
    with pytest.raises(ValueError):
        grid.synthetic_room(TEXT, cell)


@pytest.mark.parametrize("text", ["开筒灯", "筒灯和筒灯", "筒灯、射灯和灯带1", 0])
def test_scope_is_exactly_two_mentions(text):
    with pytest.raises(ValueError):
        grid.synthetic_room(text, 0)
