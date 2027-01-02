import home_base_lamp_exclusion as old
import home_base_plan_frames as frames
import pytest

from ldm.home_base import Device, Room

torch = pytest.importorskip("torch")
ROOM = Room(
    "测试间",
    (
        Device("甲灯", "lamp"),
        Device("乙灯", "lamp"),
        Device("卷帘", "curtain"),
        Device("旋钮", "panel", (1, 2)),
        Device("探头", "sensor"),
        Device("阅读", "scene"),
    ),
)


class Head(torch.nn.Module):
    def forward(self, hidden, logits, meta):
        return hidden

    def _readout_positions(self, index, meta, length, device):
        return torch.as_tensor(index), torch.ones(len(index), dtype=torch.long)


def run(text, head, fault=None):
    def score(batch):
        n = len(batch)
        data = torch.arange(n * 6).reshape(n, 2, 3).float()
        sizes = [len(q["options"]) for _, q in batch]
        idx = list(range(n))
        if fault == "reorder":
            idx.reverse()
        if fault == "hidden":
            data[0, 1, 0] = float("inf")
        if fault == "change":
            batch[0][0]["房间"] += "X"
        for _ in range({"skip": 0, "repeat": 2}.get(fault, 1)):
            head(data, torch.zeros(n, 2, 7), dict(n_options=sizes, record_index=idx))
        data.zero_()
        return [[1 / k] * k for k in sizes], 7

    return frames.capture(ROOM, text, head, score)


@pytest.mark.parametrize(
    "text", ["甲灯开乙灯关", "乙灯保留，甲灯开", "甲灯和卷帘", "卷帘到43%", "旋钮第1路", "探头状态", "阅读"]
)
def test_capture_copies_exactly_one_existing_forward_and_removes_hook(text):
    head = Head()
    frame, rec, x = run(text, head)
    n = len(frame.names) + 2
    assert rec["ms"] == 7 and len(rec["votes"]) == n and all(r[0] is None for r in rec["votes"])
    assert torch.equal(x, torch.arange(n * 6).reshape(n, 2, 3)[:, 1, :].float())
    assert not head._forward_pre_hooks
    if frame.kinds == ("lamp", "lamp"):
        prior = old.identify(ROOM, text)
        assert (frame.binding, frame.family, frame.names) == (prior.binding, prior.family, prior.names)


@pytest.mark.parametrize("fault", ["skip", "repeat", "reorder", "change", "hidden"])
@pytest.mark.parametrize("text", ["甲灯开乙灯关", "卷帘停止"])
def test_invalid_forward_leaves_no_observer(text, fault):
    head = Head()
    with pytest.raises(ValueError):
        run(text, head, fault)
    assert not head._forward_pre_hooks


@pytest.mark.parametrize("text", ["开灯", "甲灯甲灯", "乙灯、卷帘、甲灯"])
def test_no_guessing_unrepresented_targets(text):
    with pytest.raises(ValueError, match="references"):
        frames.identify(ROOM, text)


def test_reserved_family_masks_names_and_punctuation():
    a = frames.identify(ROOM, "甲灯关，乙灯开")
    b = frames.identify(ROOM, "乙灯关 甲灯开！")
    assert a.family == b.family and a.binding != b.binding
