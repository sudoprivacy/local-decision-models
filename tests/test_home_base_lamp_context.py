import home_base_lamp_context as context
import pytest
import torch


@pytest.fixture
def cases(monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    a = torch.tensor([0, 1, 2, 3] * 2)
    b = torch.tensor([0, 4, 1, 2] * 2 + [0, 4, 5, 1] * 2 + [0, 4, 5, 2] * 2)
    c = torch.arange(6)

    def data(labels):
        return torch.nn.functional.one_hot(labels, 6).double()[:, None, :].repeat(1, 4, 1)

    meta = dict(
        families=tuple(key for key in "abcd" for _ in range(8)),
        older_groups=tuple("efghij"),
        test_groups=("t",),
    )
    return [data(a), a, data(b), b, data(c), c.eq(0).long()], meta


def test_contrast_predicts_one_decision_per_turn(cases):
    args, meta = cases
    model = context.fit(*args, **meta)
    labels, immediate, both = model.predict(args[4])
    assert labels.tolist() == list(range(6))
    assert immediate.tolist() == [1, 0, 0, 0, 0, 0]
    assert both.tolist() == [True, False, False, False, False, False]
    assert context.CONTEXTS[4:] == ("relative", "order")
    assert model.predict(args[4][4:])[0].tolist() == [4, 5]


@pytest.mark.parametrize(
    "failure", ["order", "missing", "leak", "old", "empty", "shape", "dtype", "width", "threads"]
)
def test_requires_two_orders_and_no_split_leakage(cases, monkeypatch, failure):
    args, meta = cases
    if failure == "order":
        args[3][4:8] = args[3][4:8].flip(0)
    if failure == "missing":
        args[3][:8] = 0
    if failure == "leak":
        meta["test_groups"] = ("c",)
    if failure == "old":
        meta["older_groups"] = tuple("c12345")
    if failure == "empty":
        meta["families"] = ()
    if failure == "shape":
        args[3] = args[3][:8]
    if failure == "dtype":
        args[3] = args[3].float()
    if failure == "width":
        args[2] = args[2][:, :, :2]
    if failure == "threads":
        monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    with pytest.raises(ValueError):
        context.fit(*args, **meta)


def framing_data():
    labels = torch.tensor([0, 0, 2, 3] * 2)
    rows = torch.nn.functional.one_hot(labels, 6).double()[:, None, :].repeat(1, 4, 1)
    return rows, labels, ("frame",) * 8


def test_same_literal_with_local_room_and_two_negative_contexts(cases):
    args, meta = cases
    framing = framing_data()
    extra = context.fit(*args, **meta, framing=framing)
    decision, _, yes = extra.predict(framing[0])
    assert torch.equal(decision, framing[1])
    assert yes.tolist() == [True, True, False, False] * 2


@pytest.mark.parametrize(
    "fault", ["split", "test", "original", "older", "incomplete", "target", "shape", "type"]
)
def test_reject_unpaired_or_cross_partition_frames(cases, fault):
    args, meta = cases
    rows, y, groups = framing_data()
    if fault == "split":
        groups = groups[:4] + ("other",) * 4
    if fault == "test":
        groups = ("t",) * 8
    if fault == "original":
        groups = ("b",) * 8
    if fault == "older":
        groups = ("e",) * 8
    if fault == "incomplete":
        y[1] = 2
    if fault == "target":
        y = y.float()
    if fault == "shape":
        rows = rows[:, :, :3]
    batch = (rows, y, groups)
    with pytest.raises(ValueError):
        context.fit(*args, **meta, framing=list(batch) if fault == "type" else batch)
