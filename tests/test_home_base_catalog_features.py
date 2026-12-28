"""Private-feature and name-boundary invariants for the offline catalog audit."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from ldm import home_base as home


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_catalog_features as features
    import home_base_turn as turn

    yield features, turn


def lamp(name):
    return home.Device(name, "lamp")


def row(turn, names, text):
    room = home.Room("测试", tuple(lamp(n) for n in names))
    return turn.questions(room, text)[-1]


def test_repeats_numbered_names_and_nested_mentions(api):
    features, turn = api
    items = [lamp(n) for n in ("灯带1", "灯带10", "镜前灯带1")]
    room = home.Room("本地", tuple(items))
    text = "灯带10、镜前灯带1和灯带10，灯带12"
    spans = home._reference_spans(items, text)
    assert [text[i:j] for i, j, _ in spans] == ["灯带10", "镜前灯带1", "灯带10"]
    assert home._references(room, text) == (items[1], items[2])
    values = features.tokens(turn.questions(room, text)[-1])
    assert values.count("D0/灯") == 2 and values.count("D1/灯") == 1
    assert values[-5:] == ("C灯", "C带", "N", "N", "E")


def test_different_catalog_same_raw_request(api):
    features, turn = api
    text = "左光打开，右光不改"
    catalog = [row(turn, names, text) for names in (["左光"], ["右光"], ["左光", "右光"])]
    before = deepcopy(catalog)
    vectors = features.project(catalog)
    assert catalog == before
    assert list(vectors.shape) == [3, features.WIDTH]
    assert len(torch.unique(vectors, dim=0)) == 3
    assert "C右" in features.tokens(catalog[0])
    assert "C左" in features.tokens(catalog[1])
    assert {"C左", "C右"}.isdisjoint(features.tokens(catalog[2]))


def test_change_names_or_punctuation_without_reordering_bound_roles(api):
    features, turn = api
    a = row(turn, ["阅读灯", "壁灯"], "阅读灯关，壁灯别动。")
    b = row(turn, ["甲灯", "乙灯"], "甲灯关 乙灯别动")
    c = row(turn, ["阅读灯", "壁灯"], "阅读灯关，阅读灯别动。")
    assert features.tokens(a) == features.tokens(b)
    assert features.tokens(a) != features.tokens(c)
    assert torch.equal(features.project([a]), features.project([b]))


def test_joint_no_batch_leakage_and_no_mutation(api):
    features, turn = api
    a = row(turn, ["顶灯"], "顶灯关闭")
    b = row(turn, ["架灯"], "别开架灯")
    source = torch.arange(2 * features.WIDTH, dtype=torch.float32).reshape(2, -1).requires_grad_()
    before = source.detach().clone()
    x = features.joint(source, [a, b])
    assert not x.requires_grad and x.shape == (2, 8192)
    assert torch.equal(source, before)
    assert torch.equal(features.joint(source[:1], [a]), x[:1])
    assert torch.equal(features.joint(source.flip(0), [b, a]), x.flip(0))
    for part in x.chunk(2, dim=1):
        torch.testing.assert_close(part.norm(dim=1), torch.ones(2, dtype=torch.float64))


@pytest.mark.parametrize(
    "fault", ["missing", "other", "wrong_kind", "order", "extra", "injected", "question"]
)
def test_cannot_manufacture_coverage_by_injecting_metadata(api, fault):
    features, turn = api
    q = row(turn, ["甲", "乙"], "甲开乙关")
    state = q["state"]
    if fault == "missing":
        state["点名对象"] = None
    elif fault == "other":
        state["点名对象"]["丙"] = "灯"
    elif fault == "wrong_kind":
        state["点名对象"]["甲"] = "灯X"
    elif fault == "order":
        state["点名对象"] = {"乙": "灯", "甲": "灯"}
    elif fault == "extra":
        state["gold"] = 1
    elif fault == "injected":
        state["用户原话"] = "甲\0乙"
    elif fault == "question":
        q["question"]["question"] = "退化"
    with pytest.raises(ValueError):
        features.tokens(q)


@pytest.mark.parametrize("shape", [(1, 4), (2, 4096), (1, 4096)])
def test_joint_rejects_wrong_width_misalignment_or_zero_norm(api, shape):
    features, turn = api
    with pytest.raises(ValueError):
        features.joint(torch.zeros(*shape), [row(turn, ["甲"], "甲开")])


def test_center_each_modality_only_on_training_rows(api):
    features, turn = api
    requests = [row(turn, ["乙"], text) for text in ("乙开", "乙关", "乙怎么开")]
    x = torch.arange(3 * 4096, dtype=torch.float32).reshape(3, -1)
    centers = features.training_centers(x[:2], requests[:2])
    save = centers.clone()
    assert torch.equal(centers[0], x[:2].double().mean(dim=0))
    assert torch.equal(centers[1], features.project(requests[:2]).double().mean(dim=0))
    all3 = features.centered(x, requests, centers)
    only = features.centered(x[-1:], requests[-1:], centers)
    assert torch.equal(only, all3[-1:])
    assert torch.equal(centers, save)
    torch.testing.assert_close(all3[0], -all3[1])
    with pytest.raises(ValueError):
        features.training_centers(x[:1], requests[:1])
    with pytest.raises(ValueError):
        features.centered(x, requests, centers[:1])
    with pytest.raises(ValueError):
        features.centered(x, requests[:2], centers)
    with pytest.raises(ValueError):
        features.centered(x, requests, centers * float("inf"))
