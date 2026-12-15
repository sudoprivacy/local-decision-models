import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_numbered_families import family_rows, freeze
from fit_numbered_families import fit_readouts, model_rows, swapped_readouts
from prepare_power_polarity import direction


def test_numbered_lamp_targets_follow_the_named_members():
    requests = list(family_rows(held=False))
    assert len(requests) == 192
    assert len({(r["text"], tuple(sorted(r["names"]))) for r in requests}) == len(requests)
    # Test identical whole-room wording across all six distinct inventories.
    repeats = Counter(r["text"] for r in requests)
    assert len(repeats) == 182
    assert {k: v for k, v in repeats.items() if v > 1} == {
        "请将此处整屋的照明都打开。": 6, "请将此处整屋的照明都关闭。": 6,
    }
    assert Counter(direction(r["want"]) for r in requests) == {"hold": 72, "on": 54, "off": 54, "mixed": 12}
    assert len(list(family_rows(held=True))) == 54
    for r in requests:
        if r["text"] == "只打开两盏展柜灯":
            break
    else:
        pytest.fail("expected a counted lamp request")
    assert dict(zip(r["names"], r["want"], strict=True)) == {
        "展柜灯1": "+", "展柜灯2": "+", "长明灯": ".", "射光灯": "."
    }
    pair = model_rows([r, {**r, "names": r["names"][::-1]}])
    for index, item in enumerate(pair):
        state = json.loads(item["messages"][0]["content"])
        assert state["员工原话"] == r["text"]
        assert state["可直接开关的房间灯具"] == (r["names"][::-1] if index else r["names"])
        assert state["同类灯具及完整成员"] == {"展柜灯": ["展柜灯1", "展柜灯2"]}
        assert "gold" not in json.dumps(item)


def test_freeze_rejects_overlap_by_utterance_or_whole_room(tmp_path):
    item = next(family_rows(held=False))
    for bad in [{**item, "text": " " + item["text"], "names": list("abcd")},
                {**item, "text": "独立指令", "names": item["names"][::-1]}]:
        with pytest.raises(ValueError, match="overlap"):
            freeze(tmp_path, [], [bad])
    with pytest.raises(ValueError, match="Incomplete"):
        freeze(tmp_path, [], [{**item, "want": "++"}])
    spec = freeze(tmp_path, [], [])
    for key in ("fit", "held"):
        assert spec[key] == hashlib.sha256((tmp_path / f"{key}.private.json").read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        freeze(tmp_path, [], [])


def test_crossed_readouts_move_each_weight_with_its_bias():
    earlier = {key: torch.zeros(2) for key in ("room_weight", "room_bias", "lamp_weight", "lamp_bias")}
    later = {key: torch.ones(2) for key in earlier}
    crossed = swapped_readouts(earlier, later)
    for key in earlier:
        room = key.startswith("room_")
        assert crossed["prior_room"][key] is (earlier if room else later)[key]
        assert crossed["prior_members"][key] is (later if room else earlier)[key]
    with pytest.raises(ValueError, match="Incomplete"):
        swapped_readouts(earlier, {"room_weight": later["room_weight"]})
    with pytest.raises(ValueError, match="dimensions"):
        swapped_readouts(earlier, {**later, "lamp_bias": torch.zeros(3)})


def test_fit_uses_room_and_all_members_and_rejects_missing_lamp():
    generator = torch.Generator().manual_seed(49)
    items = [({"want": target, "names": list("abc")}, torch.randn((4, 9), generator=generator))
             for target in (None, "+.+", ".--", "+-.")]
    result = fit_readouts(items, 2.0)
    assert result["room_weight"].shape == (9, 4)
    assert result["lamp_weight"].shape == (9, 3)
    assert all(torch.isfinite(value).all() for value in result.values())
    with pytest.raises(ValueError, match="Incomplete"):
        fit_readouts([({"want": "..+"}, torch.ones((3, 9)))], 2.0)
