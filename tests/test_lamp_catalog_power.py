from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_lamp_catalog_power import directional_sets, power_catalog


def test_catalog_tracks_members_of_a_numbered_family_and_its_complement():
    names = ["廊灯1", "桌灯", "廊灯2", "吊灯"]
    catalog = power_catalog(names, "桌灯")
    assert set(catalog) == set(power_catalog(names[::-1], "桌灯"))
    assert "全部廊灯" in catalog[("廊灯1", "廊灯2")]
    assert "吊灯" not in catalog[("廊灯1", "廊灯2")]
    assert tuple(sorted(set(names) - {"桌灯"})) in catalog
    assert "演示灯" in catalog[("桌灯",)]
    assert len(catalog) + 1 <= 16


@pytest.mark.parametrize("votes,expected", [
    ([("廊灯1", "廊灯2"), ()], ["turn_on", "preserve", "turn_on", "preserve"]),
    ([(), ("廊灯1", "廊灯2")], ["turn_off", "preserve", "turn_off", "preserve"]),
    ([("廊灯1",), ("桌灯",)], ["turn_on", "turn_off", "preserve", "preserve"]),
    ([("桌灯",), ("桌灯",)], ["unclear"] * 4),
    ([(), ()], ["unclear"] * 4),
    ([None, ()], ["unclear"] * 4),
])
def test_batch_uses_the_same_raw_request_for_both_directions(votes, expected):
    names = ["廊灯1", "桌灯", "廊灯2", "吊灯"]
    raw = "保留用户标点，也保留名字！"
    def batch(specs):
        assert len(specs) == 2
        for state, _, options in specs:
            assert state == {"员工原话": raw, "本房间登记的灯具": names}
            assert set(options) == {(), *power_catalog(names)}
        return iter(votes), 31
    assert directional_sets(raw, names, batch) == (expected, 31)


def test_oversize_and_ambiguous_catalogs_delegate():
    assert power_catalog([f"房间{chr(65+i)}灯" for i in range(12)]) is None
    assert directional_sets("开", ["台灯", "台灯"], None) is None
    assert power_catalog([f"地灯{i}" for i in range(1, 10)]) is None


def test_recovery_resolves_registered_labels_only_for_uniform_group():
    from home_lamp_catalog_power import recover_power_group

    names = ["陈列灯1", "厅灯", "陈列灯2", "壁灯"]
    room = {"devices": [
        {"display_name": name, "label": f"色温灯{i}", "product_type": 3}
        for i, name in enumerate(names, 1)
    ]}
    raw = "请只点亮陈列灯"
    grp = ("陈列灯1", "陈列灯2")
    def check(votes):
        def choose(specs):
            assert all(state["员工原话"] == raw and grp in opts for state, _, opts in specs)
            return iter(votes), 31
        return recover_power_group(raw, room, choose)

    plan, elapsed = check((grp, ()))
    assert elapsed == 31
    assert plan == {"action": "turn_on", "target": "group", "group": "全部陈列灯",
                    "members": ["色温灯1", "色温灯3"]}
    assert check((("陈列灯1",), ()))[0] is None
    assert check((grp, ("壁灯",)))[0] is None


@pytest.mark.parametrize("purpose,original,enabled,expected_calls", [
    ("operate", "clarify", True, 1), ("operate", "clarify", False, 0),
    ("operate", "turn_off", True, 0), ("read", "clarify", True, 0),
    ("hold", "clarify", True, 0), ("rule", "clarify", True, 0),
])
def test_only_unresolved_immediate_operations_use_the_extra_model_vote(monkeypatch, purpose, original, enabled, expected_calls):
    import home_room_request_purpose as pipeline
    names = ["墙灯1", "墙灯2"]
    room = {"devices": [dict(product_type=3, display_name=n, label=f"色温灯{i}", online=True,
                            state={"power": False}) for i, n in enumerate(names, 1)],
            "observed_at": "2026-12-15T09:00:00+00:00"}
    monkeypatch.setattr(pipeline, "select_room_action", lambda *a, **kw: {"action": original, "target": "clarify", "inference_ms": 3})
    calls = []
    def batch(specs):
        calls.append(specs)
        return iter((tuple(names), ())), 7
    result = pipeline.select_purpose_action("原文", room, [], None, lambda *_: (purpose, 2),
                                             catalog_power_batch=batch if enabled else None)
    assert len(calls) == expected_calls
    if expected_calls:
        assert result["action"] == "turn_on" and result["inference_ms"] == 12
