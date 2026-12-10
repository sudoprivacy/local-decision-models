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
