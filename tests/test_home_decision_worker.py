"""Inspect the launch contract in a temporary directory. Never run a container."""
import json
from itertools import product
from types import SimpleNamespace

import pytest
from home_decision_worker import main, review_flags

HISTORY = "room-v4-" + "0" * 64
SWITCHES = ("batch_group_direction", "defer_lamp_reference", "batch_kelvin_roles")


@pytest.mark.parametrize("values", list(product((False, True), repeat=3)))
def test_review_switches_are_independent(values):
    config = dict(zip(SWITCHES, values, strict=True), room_history_package=HISTORY)
    expected = [flag for flag, enabled in zip(
        ["--batch-group-direction", "--defer-lamp-reference", "--batch-kelvin-roles"], values, strict=True
    ) if enabled]
    assert review_flags(config) == expected


def test_no_profile_changes_for_existing_installations():
    assert review_flags({}) == []
    assert review_flags({"defer_group_reference": False}) == []
    assert review_flags({"defer_group_reference": True}) == ["--batch-group-direction", "--defer-lamp-reference"]


def test_launch_diff_only_changes_the_selected_arguments(tmp_path, monkeypatch):
    calls = []
    env = SimpleNamespace(getuid=lambda: 123, getgid=lambda: 456, execvp=lambda name, args: calls.append((name, args)))
    monkeypatch.setitem(main.__globals__, "os", env)
    monkeypatch.setitem(main.__globals__, "__file__", str(tmp_path / "worker.py"))
    profile = dict(fixture="fixture", inference="inference", image="image-digest", row_id="row",
                   room_history_package=HISTORY, curtain_adapter="intent", member_adapter="member",
                   score_room_reads_together=True, scene_intent_adapter="scenes", room_selection=True)
    for options in [dict(defer_group_reference=True),
                    dict(batch_group_direction=True, defer_lamp_reference=False, batch_kelvin_roles=True)]:
        (tmp_path / "worker.json").write_text(json.dumps({**profile, **options}), encoding="utf-8")
        main()
    (name, old), (other, new) = calls
    assert name == other == "docker"
    assert old.count("--defer-lamp-reference") == 1
    assert new == ["--batch-kelvin-roles" if flag == "--defer-lamp-reference" else flag for flag in old]
    assert all(flag in new for flag in (
        "--network=none", "--score-request-purpose", "--relation-members", "--review-room-adjustments",
        "--batch-group-direction", "--score-room-reads-together", "--scene-intent-adapter"
    ))


@pytest.mark.parametrize("bad", [
    {"defer_group_reference": True, "batch_kelvin_roles": False, "room_history_package": HISTORY},
    {"batch_kelvin_roles": True}, {"room_history_package": HISTORY, "defer_lamp_reference": "no"},
    {"room_history_package": HISTORY, "batch_group_direction": 1},
])
def test_reject_ambiguous_or_incompatible_options(bad):
    with pytest.raises(ValueError):
        review_flags(bad)
