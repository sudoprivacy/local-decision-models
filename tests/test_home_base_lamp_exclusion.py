"""Check split integrity and the offline, non-executing lamp-role readout."""

import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ldm.home_base import Device, Room


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_lamp_exclusion as ex

    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield ex
    finally:
        torch.set_num_threads(before)


ROOM = Room(
    "测试间",
    (Device("甲灯", "lamp"), Device("乙灯", "lamp"), Device("丙灯", "lamp"), Device("帘子", "curtain")),
)


@pytest.fixture
def data(study, tmp_path):
    examples = []
    labels = []
    features = []
    for i in range(8):
        r = study.identify(ROOM, f"模拟{i}，甲灯和乙灯")
        examples.append(r)
        flag = 1 if i < 4 else -1
        index = i % 2
        op = "on" if i % 4 < 2 else "off"
        label = (
            study.roles.Label(r.binding, r.names[index], op, (r.names[1 - index],))
            if i < 4
            else study.roles.Label(r.binding, "", "decline")
        )
        labels.append(label)
        power = 1 if op == "on" else -1
        left = 1 if index == 0 else -1
        v = torch.zeros(4, study.WIDTH)
        v[0, :3] = torch.tensor([flag, power, left])
        v[3, :3] = torch.tensor([flag, power, left])
        v[1, 0] = left
        v[2, 0] = -left
        features.append((r.binding, v))
    reserved = [study.identify(ROOM, "另一个问题，丙灯和乙灯")]
    m = dict(parent="a" * 64, catalog="b" * 64, examples=examples, labels=labels, reserved=reserved)
    return dict(**m, split=study.freeze(**m), features=features, output=tmp_path / "private")


def test_conditional_readout_requires_the_exact_request_and_three_faces(data, study):
    import home_base_conditional_role as role

    digest = study.train(**data)
    sets = study.restore(data["output"], digest, data["split"])
    for i, (item, vector) in enumerate(zip(data["examples"], data["features"], strict=True)):
        opinion = role.analyze(sets, item, vector)
        expected = (i % 2, "on" if i < 2 else "off") if i < 4 else None
        assert role._agreement(opinion, item.binding) == expected
    with pytest.raises(ValueError, match="wrong_exclusion_capture"):
        role.analyze(sets, item, data["features"][0])
    with pytest.raises(ValueError, match="mixed_role_models"):
        role.analyze(dict(sets, review=sets["intent"]), item, vector)
    with pytest.raises(ValueError, match="missing_role_models"):
        role.analyze({}, item, vector)


def test_bound_roles_do_not_contain_a_dispatch(data, study):
    digest = study.train(**data)
    models = study.restore(data["output"], digest, data["split"])
    results = study.compare(models, data["examples"], data["features"])
    swapped = dict(models, review=models["intent"])
    with pytest.raises(ValueError, match="mixed_exclusion"):
        study.compare(swapped, data["examples"], data["features"])
    assert len(results) == 12
    assert all(v == [(0, "on"), (1, "on"), (0, "off"), (1, "off")] + [None] * 4 for v in results.values())
    with pytest.raises(ValueError, match="fresh_exclusion"):
        study.train(**data)
    with pytest.raises(ValueError, match="wrong_exclusion_manifest"):
        study.restore(data["output"], digest, "0" * 64)
    # Windows keeps the original tensors memory-mapped while the model is live.
    copy = shutil.copytree(data["output"], data["output"].with_name("altered"))
    head = next(copy.glob("*.safetensors"))
    head.write_bytes(head.read_bytes() + b"x")
    with pytest.raises(ValueError, match="wrong_readout_digest"):
        study.restore(copy, digest, data["split"])


@pytest.mark.parametrize("text", ["打开甲灯", "甲灯甲灯乙灯", "帘子和甲灯", "甲灯、乙灯和丙灯"])
def test_only_two_named_lamps(study, text):
    with pytest.raises(ValueError, match="two_lamps_required"):
        study.identify(ROOM, text)


@pytest.mark.parametrize(
    "fault",
    [
        "swap",
        "duplicate",
        "nonfinite",
        "wrong_width",
        "wrong_order",
        "missing",
        "mislabel",
        "overlap",
        "wrong_target",
        "wrong_preserve",
        "wrong_pin",
        "unexpected_reserved",
    ],
)
def test_split_contract(data, study, fault):
    rows, y, x = data["examples"], data["labels"], data["features"]
    if fault == "swap":
        data["reserved"] = [study.identify(ROOM, "模拟0！丙灯和甲灯")]
    if fault == "duplicate":
        data["reserved"] = [rows[1]]
    if fault == "nonfinite":
        x[1][1][0, 0] = float("inf")
    if fault == "wrong_width":
        x[1] = (x[1][0], x[1][1][:, :-1])
    if fault == "wrong_order":
        x[1], x[2] = x[2], x[1]
    if fault == "missing":
        x.pop()
    if fault == "mislabel":
        y.reverse()
    if fault == "overlap":
        data["reserved"] = [replace(rows[1], binding="2" * 64)]
    if fault == "wrong_target":
        y[0] = replace(y[0], target="丙灯")
    if fault == "wrong_preserve":
        y[0] = replace(y[0], preserve=(y[0].target,))
    if fault == "wrong_pin":
        data["parent"] = "c" * 64
    if fault == "unexpected_reserved":
        data["reserved"] = [study.identify(ROOM, "另选乙灯和丙灯")]
    with pytest.raises(ValueError):
        study.train(**data)
    assert not data["output"].exists()


def test_roles_use_mention_order(study):
    first = study.identify(ROOM, "甲灯留着，别关乙灯")
    second = study.identify(ROOM, "乙灯留着，别关甲灯")
    assert first.names == second.names[::-1] == ("甲灯", "乙灯")
    assert first.binding != second.binding and first.family == second.family


def test_per_error_counts_are_exclusive(study, data):
    guesses = [(0, "on"), (0, "off"), (0, "on"), None, (1, "on"), None, None, None]
    assert study.evaluate(data["examples"], data["labels"], guesses) == {
        "correct": 1,
        "wrong_lamp": 1,
        "wrong_power": 1,
        "withheld": 1,
        "false_offer": 1,
        "declined": 3,
    }
    with pytest.raises(ValueError, match="misbound_exclusion"):
        study.evaluate(data["examples"], data["labels"][::-1], guesses)
    guesses[0] = (True, "off")
    with pytest.raises(ValueError, match="invalid_exclusion_prediction"):
        study.evaluate(data["examples"], data["labels"], guesses)
    with pytest.raises(ValueError, match="incomplete_exclusion_evaluation"):
        study.evaluate(data["examples"], data["labels"], guesses[:-1])
