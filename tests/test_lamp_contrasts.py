import json
from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_lamp_contrasts import contrast_rows, freeze_contrast
from prepare_power_polarity import direction


def test_synthetic_split_polarities_and_room_separation(tmp_path):
    stats = freeze_contrast(tmp_path, [], [], contrast_rows)
    assert stats["extra_intents"] == {"on": 48, "off": 48, "mixed": 80, "hold": 80}
    trained, held = [json.loads((tmp_path / f"{part}.private.json").read_bytes()) for part in ("fit", "held")]
    assert len(trained) == 256 and len(held) == 96
    assert Counter(direction(x["want"]) for x in held) == {"on": 12, "off": 12, "mixed": 32, "hold": 40}
    assert {n for x in trained for n in x["names"]}.isdisjoint(n for x in held for n in x["names"])
    assert all(len({x["text"] for x in rows}) == len(rows) for rows in (trained, held))
    with pytest.raises(ValueError, match="overlap"):
        freeze_contrast(tmp_path, [], [{**trained[0], "names": trained[0]["names"][::-1]}], contrast_rows)


def test_conflicting_power_goals_stay_attached_to_names_after_shuffle():
    examples = {x["text"]: x for x in contrast_rows(held=False)}
    def goals(text):
        row = examples[text]
        return dict(zip(row["names"], row["want"], strict=True))

    assert goals("开吊环灯，关檐角灯，另外的保持。") == {
        "柜脚灯1": ".", "柜脚灯2": ".", "吊环灯": "+", "檐角灯": "-",
    }
    assert goals("除了檐角灯保持不动，其他照明都关闭！") == {
        "柜脚灯1": "-", "柜脚灯2": "-", "吊环灯": "-", "檐角灯": ".",
    }
    for pos, neg in (("开", "关"), ("关", "开")):
        request = f"柜脚灯1{pos}、柜脚灯2{neg}"
        assert direction(examples[request]["want"]) == "mixed"
        assert examples[f"记下这句口令「{request}」"]["want"] is None
