import pytest

from audit_lamp_group_changes import compare_group, transitions


def test_changes_are_compared_to_request_not_incumbent():
    old = dict(observed_at="t1", executed=False, mode="advice", action="turn_off", target="group", members=["a", "b"])
    new = dict(observed_at="t1", executed=False, mode="advice", action="clarify", target="clarify")
    valid = dict(observed_at="t1", power_goals={"b": False, "a": False}, other_required=False)
    mixed = dict(observed_at="t1", power_goals={"b": False}, other_required=True)
    assert transitions({1: valid, 2: mixed}, {1: old, 2: old}, {2: new, 1: new}) == {
        ("exact", "unresolved"): 1, ("incomplete_or_wrong", "unresolved"): 1}
    assert compare_group(valid, dict(old, members=["b", "a"])) == "exact"
    assert compare_group(valid, dict(old, members=["b", "c"])) == "wrong"
    assert compare_group(valid, dict(old, action="turn_on")) == "wrong"
    assert compare_group(mixed, dict(old, action="brighten", target="b")) == "other_path"
    with pytest.raises(ValueError):
        transitions({1: valid}, {1: old}, {2: new})
    for changes in (dict(observed_at="t2"), dict(executed=True), dict(members=["a", "a"]), dict(members=[])):
        with pytest.raises(ValueError):
            compare_group(valid, dict(old, **changes))
    for changes in (dict(power_goals={"a": False}), dict(power_goals={"a": 1, "b": True}), dict(other_required=0)):
        with pytest.raises(ValueError):
            compare_group(dict(valid, **changes), old)
