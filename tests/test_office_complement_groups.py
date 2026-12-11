"""Field-side reconstruction of inventory-derived lamp sets."""
from pathlib import Path
import runpy

import pytest

members = runpy.run_path(str(Path(__file__).resolve().parents[1] / "plugins/office-lamp/room_batch.py"))["members"]


def test_preserved_family_is_reconstructed_at_confirmation():
    def lamp(label, name):
        return {"label": label, "display_name": name, "online": True, "product_type": 3, "state": {"power": True}}
    rows = [lamp("甲", "展台灯1"), lamp("乙", "展台灯2"), lamp("丙", "柜灯"), lamp("丁", "吊灯")]
    decision = {"action": "turn_off", "group": "灯具保留：展台灯", "members": ["丙", "丁"]}
    policy = {"room_named_lamp_control": True}
    assert members(decision, {"devices": rows}, policy) == [
        {"label": "丙", "name": "柜灯"}, {"label": "丁", "name": "吊灯"}]
    for changed in (rows + [lamp("戊", "壁灯")], rows[2:], [*rows[:3], dict(rows[3], online=False)]):
        with pytest.raises(ValueError):
            members(decision, {"devices": changed}, policy)
    for labels in (["甲", "丙", "丁"], ["丙"], []):
        with pytest.raises(ValueError):
            members({**decision, "members": labels}, {"devices": rows}, policy)
    with pytest.raises(ValueError):
        members(decision, {"devices": rows}, {})


def test_exact_subset_is_rebuilt_from_current_inventory_before_acting():
    lamps = [dict(label=k, display_name=v, online=True, product_type=3, state={"power": True})
             for k, v in dict(A="灯带1", B="灯带2", C="门灯", D="桌灯").items()]
    key = "选定灯具/4c3afdc27f366e9cd14e48b4/a"
    grant = {"room_named_lamp_control": True}
    decision = {"group": key, "action": "turn_off", "members": ["D", "B"]}
    assert members(decision, {"devices": list(reversed(lamps))}, grant) == [
        {"label": "D", "name": "桌灯"}, {"label": "B", "name": "灯带2"}]
    for rows in (lamps[:3], [*lamps, dict(lamps[0], label="E", display_name="壁灯")],
                 [dict(lamps[0], display_name="换名"), *lamps[1:]],
                 [lamps[0], dict(lamps[1], online=False), *lamps[2:]]):
        with pytest.raises(ValueError):
            members(decision, {"devices": rows}, grant)
    for change in ({"group": key[:-1] + "f"}, {"group": key[:-1] + "10"}, {"group": key[:-1] + "0a"},
                   {"members": ["A", "D"]}, {"action": "close_contact"}):
        with pytest.raises(ValueError):
            members({**decision, **change}, {"devices": lamps}, grant)
    with pytest.raises(ValueError):
        members(decision, {"devices": lamps}, {})
