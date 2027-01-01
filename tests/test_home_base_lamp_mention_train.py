import home_base_lamp_mention_train as training
import pytest
import torch
from home_base_lamp_mentions import ROLES, questions

NAMES = ("壁灯", "台灯", "吊灯", "地灯")


def test_questions_show_an_unchanged_utterance_and_all_candidates():
    text = "  举例而已，壁灯开，台灯不用调。"
    batch = questions(text, NAMES)
    assert len(batch) == 4
    for name, (state, q) in zip(NAMES, batch, strict=True):
        assert state == {"用户原话": text, "候选灯具": list(NAMES), "指定对象": name}
        assert q["kind"] == "choice"
        assert len(q["options"]) == len(ROLES) == 6
    batch[0][0]["候选灯具"].clear()
    batch[0][1]["options"].clear()
    assert batch[1:] == questions(text, NAMES)[1:]


@pytest.mark.parametrize(
    "text,names",
    [
        (" ", NAMES),
        ("甲" * 301, NAMES),
        ("问", NAMES[:2]),
        ("问", ("灯",) * 4),
        ("问", NAMES[:3] + (None,)),
        ("问", NAMES[:3] + ("  ",)),
        ("问", list(NAMES)),
    ],
)
def test_bad_prompts(text, names):
    with pytest.raises(ValueError):
        questions(text, names)


@pytest.fixture
def fixture(monkeypatch):
    monkeypatch.setattr(training.torch, "get_num_threads", lambda: 1)
    labels = torch.tensor(
        [[0, 1, 2, 0], [3, 4, 0, 0], [5, 0, 0, 5], [2, 3, 0, 0], [0, 5, 5, 0], [0, 0, 1, 4]]
    )
    values = torch.nn.functional.one_hot(labels, len(ROLES)).double()
    keys = dict(training_groups=tuple("abcdef"), test_groups=("z",))
    return values, labels, keys


def test_separate_roles_and_membership_reorder_without_leaking_a_label(fixture):
    values, labels, keys = fixture
    before = values.clone()
    model = training.fit(values, labels, **keys)
    assert torch.equal(before, values)
    perm = [3, 1, 2, 0]
    result = model.predict(values[:, perm])
    target = labels[:, perm]
    assert torch.equal(result["named"], (target != 0).long())
    assert torch.equal(result["purpose"][target != 0], target[target != 0])
    for k in ("joint", "split"):
        assert torch.equal(result[k], target)
        assert torch.equal(model.predict(values[:1, perm])[k], result[k][:1])
    assert not any(t.requires_grad for t in model.purpose)


@pytest.mark.parametrize("change", ["empty", "overlap", "length", "blank"])
def test_group_boundaries(fixture, change):
    values, labels, keys = fixture
    if change == "empty":
        keys["test_groups"] = ()
    if change == "overlap":
        keys["test_groups"] = ("a",)
    if change == "length":
        keys["training_groups"] = ("q",)
    if change == "blank":
        keys["test_groups"] = ("  ",)
    with pytest.raises(ValueError, match="overlap|groups"):
        training.fit(values, labels, **keys)


@pytest.mark.parametrize("change", ["float", "range", "missing", "dim"])
def test_bad_targets(fixture, change):
    values, labels, keys = fixture
    if change == "float":
        labels = labels.float()
    if change == "range":
        labels[0, 0] = 10
    if change == "missing":
        labels[labels == 5] = 0
    if change == "dim":
        labels = labels.flatten()
    with pytest.raises(ValueError, match="invalid_role"):
        training.fit(values, labels, **keys)


def test_bad_features_and_training_threads(fixture, monkeypatch):
    values, labels, keys = fixture
    model = training.fit(values, labels, **keys)
    for x in (
        values[:0],
        values[:, :2],
        values[0],
        values[:, :, :2],
        values.long(),
        values * float("nan"),
        torch.zeros_like(values),
    ):
        with pytest.raises(ValueError):
            model.predict(x)
    monkeypatch.setattr(training.torch, "get_num_threads", lambda: 2)
    with pytest.raises(ValueError, match="single_thread"):
        training.fit(values, labels, **keys)
