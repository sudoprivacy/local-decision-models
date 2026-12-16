"""A shared roster and individually referenced sets use distinct pinned scoring heads."""

from types import SimpleNamespace

import pytest

from home_joint_choice_readout import select_joint_head
from home_partition_vote import ROLE, SHARED, ballot_role, reviewing
from lamp_reference_partitions import paired_questions


@pytest.mark.parametrize("text,expected", [
    ("工作间照明全开", SHARED),
    ("所有照明暂时不要开", SHARED),
    ("帮我写一句说明", SHARED),
    ("阅读灯全部打开", ROLE),
    ("所有灯里除了壁光，别的不要开", ROLE),
    ("阅读灯1开，阅读灯2保持原状", ROLE),
])
def test_selection_depends_on_inventory_shape_not_imperative(text, expected):
    names = ["壁光", "阅读灯1", "吊灯", "阅读灯2"]
    for order in [names, names[::-1]]:
        tasks = paired_questions(text, order)
        assert ballot_role(tasks, True) == expected
        assert ballot_role(tasks, False) == ROLE


def test_different_ballot_sizes_do_not_fall_back():
    rows = paired_questions("阅读灯开一下", ["壁光", "阅读灯"])
    with pytest.raises(ValueError):
        ballot_role(rows[:1], True)
    rows[0]["questions"].pop()
    with pytest.raises(ValueError):
        ballot_role(rows, True)


def test_readout_routes_by_exact_role_and_restores_after_error():
    heads = {ROLE: object(), SHARED: object()}
    model = SimpleNamespace(active_adapters=["scene"])
    model.set_adapter = lambda role: setattr(model, "active_adapters", [role])
    adapters = SimpleNamespace(active="scene", model=model)

    def select(role):
        adapters.active = role
        model.set_adapter(role)

    adapters.select = select
    joint = {"readout_positions": [4, 13]}
    for role in (SHARED, ROLE, SHARED):
        with pytest.raises(RuntimeError):
            with reviewing(adapters, role):
                assert select_joint_head(heads, model.active_adapters, joint) is heads[role]
                with pytest.raises(ValueError):
                    select_joint_head(heads, model.active_adapters, {})
                raise RuntimeError("incomplete")
        assert adapters.active == "scene" and model.active_adapters == ["scene"]
        assert select_joint_head(heads, model.active_adapters, {}) is None
        with pytest.raises(ValueError):
            select_joint_head(heads, model.active_adapters, joint)
    for active in ([], [ROLE, SHARED]):
        with pytest.raises(ValueError):
            select_joint_head(heads, active, joint)
    with pytest.raises(ValueError):
        with reviewing(adapters, "unregistered"):
            pytest.fail("must validate before switch")
