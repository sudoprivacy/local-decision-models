"""One client protocol for old and new registered-room previews, with distinct identities."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from test_home_base_room_update import (
    contact as contact_fixture,
)
from test_home_base_room_update import (
    example as example_fixture,
)
from test_home_base_room_update import (
    pair as pair_fixture,
)
from test_home_base_room_update import (
    panel as panel_fixture,
)
from test_home_base_room_update import (
    planner as planner_fixture,
)
from test_home_base_room_update import (
    prepared as prepared_fixture,
)
from test_home_base_room_update import (
    record,
)

from ldm import home_base as home

contact, panel, planner, prepared, pair, example = (
    contact_fixture,
    panel_fixture,
    planner_fixture,
    prepared_fixture,
    pair_fixture,
    example_fixture,
)


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_named_room

    return home_base_named_room


def make(m, root, parent):
    marker = m.address.rooms.MARKER
    chars = ("区", marker)
    design = "d" * 64
    with torch.random.fork_rng(devices=[]):
        model = m.address.spans.Tagger(chars).eval()
    weights = root / "tagger.safetensors"
    recipe = root / "recipe.json"
    weights.write_bytes(m.spans.serialize(model, design=design, chars=chars))
    recipe.write_bytes(m.manifest(parent, ckpt=m.sha(weights.read_bytes()), design=design, chars=chars))
    return m.sha(recipe.read_bytes()), recipe, weights


def test_recipe_binds_every_component(m, tmp_path):
    parent = "f" * 64
    pin, recipe, weights = make(m, tmp_path, parent)
    before = recipe.read_bytes()
    revision, head = m._restore(recipe, pin, weights)
    assert revision == parent and not head.training
    assert m.service.session_key(pin, parent, **m._FLAGS) != m.service.session_key(parent, parent, **m._FLAGS)
    doc = json.loads(before)
    for key in m._SOURCES:
        bad = deepcopy(doc)
        bad["sources"][key] = "a" * 64
        raw = m.encoded(bad)
        recipe.write_bytes(raw)
        with pytest.raises(ValueError, match="digest_mismatch"):
            m._restore(recipe, pin, weights)
        with pytest.raises(ValueError, match="wrong_named_room_runtime"):
            m._restore(recipe, m.sha(raw), weights)
    recipe.write_bytes(before)
    weights.write_bytes(weights.read_bytes() + b"x")
    with pytest.raises(ValueError, match="checkpoint_mismatch"):
        m._restore(recipe, pin, weights)
    with pytest.raises(ValueError, match="missing_room_vocabulary"):
        m.manifest(parent, ckpt=parent, design=parent, chars=["区"])


def test_first_batch_cannot_be_swapped_and_timing_is_untouched(m):
    calls = []
    room = home.Room("客厅", (home.Device("门口灯", "lamp"),))
    text = "等一会儿开门口灯"
    score = m._bind(calls.append, room, text)
    rows = m.names.questions(room, text, arm="original")
    before = deepcopy(rows)
    with pytest.raises(ValueError, match="unexpected_lamp_questions"):
        score(rows[::-1])
    assert not calls
    score(rows)
    timing = [("duration", "same")]
    score(timing)
    assert rows == before and calls == [m.names.questions(room, text, arm="context"), timing]


def test_real_session_binds_inputs_and_no_second_model_load(m, example, tmp_path, monkeypatch):
    u, model, root, parent, original, parts = example
    revision = tmp_path / "update"
    revision.write_bytes(u.pack(parent, original, parts))
    old = u.sha(revision.read_bytes())
    pin, recipe, weights = make(m, tmp_path, old)
    info = record()
    del info["text"]
    info["snapshot"]["devices"] = [dict(label=n, product_type=3, state={}) for n in ("甲灯", "乙灯")]
    path = tmp_path / "catalog.json"
    path.write_bytes(u.encoded(info))
    catalog = u.sha(path.read_bytes())
    loads, calls = [], []

    def runtime(*args):
        loads.append(args)

        def score(rows):
            calls.append(deepcopy(rows))
            txt = rows[0][0]["用户原话"]
            qs = u.kit.room.replay.questions(dict(info, text=txt), final_state=True)
            assert len(qs) == len(rows)
            return [
                [float(c == ("hold" if i == len(qs) - 1 else "stop")) for c in q["codes"]]
                for i, q in enumerate(qs)
            ], 7

        return score

    monkeypatch.setattr(u.contact.base.replay, "runtime", runtime)
    submit = m.load(model, root, pin, recipe, weights, revision)
    key = m.service.session_key(pin, catalog, **m._FLAGS)
    handle = m.service.responder(key, path, catalog, submit, registered_names=True, lamp_sets=True)
    with pytest.raises(ValueError):
        handle(m.service.packet(old, catalog, "打开甲灯", **m._FLAGS))
    assert not calls
    for text, expect in [
        ("打开样板房的甲灯", True),
        ("开甲灯，别动乙灯", False),
        ("甲灯亮度调到六成", False),
        ("查一下甲灯", True),
    ]:
        req = m.service.packet(pin, catalog, text, **m._FLAGS)
        out = m.service.unpack(req, handle(req))
        assert out["batches"] == 1 and not out["scope_batches"]
        assert out["plan"]["executed"] is out["scheduled"] is out["cloud"] is False
        assert all(
            state["用户原话"] == text and ("本房间已登记的完整设备名" in state) == expect
            for state, _ in calls[-1]
        )
    assert len(loads) == 1 and len(calls) == 4
