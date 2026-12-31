"""Synthetic role labels and CPU-only question vectors. No external runtime."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ldm import home_base as home
from ldm.mentor.privacy import Plan, Step

ROOM = home.Room("书房", tuple(home.Device(n, "lamp") for n in ("窗灯", "灯带2", "圆灯", "方灯")))
SITE = ("书房", "厨房")
TEXT = "等十五秒关窗灯，灯带2不动"


@pytest.fixture
def roles(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_delay_roles as roles

    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield roles
    finally:
        torch.set_num_threads(old)


class Head(torch.nn.Module):
    def _readout_positions(self, index, meta, length, device):
        return torch.as_tensor(index), torch.as_tensor(meta["column"])

    def forward(self, hidden, logits, meta):
        return logits


def capture(roles, text, *, repeat=1, mutate=False):
    head = Head()
    log = []

    def emit(rows):
        n = len(rows)
        x = torch.arange(n * 12, dtype=torch.float).reshape(n, 3, 4).requires_grad_()
        widths = [len(q["options"]) for _, q in rows]
        meta = dict(record_index=list(range(n)), column=[1] * n, n_options=widths)
        for _ in range(repeat):
            log.append(n)
            head(x, torch.ones(n, 3, 48), meta)
        if mutate:
            rows[0][0]["用户原话"] = "别的请求"
        return [[1.0] + [0.0] * (w - 1) for w in widths], 2

    try:
        f, result = roles.collect(ROOM, text, head, emit)
    finally:
        assert not head._forward_pre_hooks
    assert log == [len(f.names) + 2] and result["ms"] == 2
    assert not f.hidden.requires_grad
    assert f.hidden[:, 0].tolist() == [4 + 12 * i for i in range(log[0])]
    return f


@pytest.mark.parametrize("repeat", [0, 2])
def test_exactly_one_readout(roles, repeat):
    with pytest.raises(ValueError):
        capture(roles, TEXT, repeat=repeat)
    with pytest.raises(ValueError):
        capture(roles, TEXT, mutate=True)


def test_plan_retains_target_order_and_value(roles):
    f = capture(roles, TEXT)
    v = roles.Votes(f.binding, 1.0, -1.0, 1.0, (1.0, -1.0))
    assert roles.advice(ROOM, TEXT, v, registered_rooms=SITE) == Plan(
        (Step("窗灯", "delay_off", 15),), frozenset({"灯带2"})
    )
    opposite = replace(v, power=1.0, position=-1.0, members=(-1.0, 1.0))
    assert roles.advice(ROOM, TEXT, opposite, registered_rooms=SITE) == Plan(
        (Step("灯带2", "delay_on", 15),), frozenset({"窗灯"})
    )
    for room, text in [
        (ROOM, TEXT + "呀"),
        (replace(ROOM, name="厨房"), TEXT),
        (replace(ROOM, devices=ROOM.devices[::-1]), TEXT),
    ]:
        with pytest.raises(ValueError, match="wrong_delay_binding"):
            roles.advice(room, text, v, registered_rooms=SITE)
    with pytest.raises(ValueError):
        roles.advice(ROOM, TEXT, replace(v, position=None, members=()), registered_rooms=SITE)
    # Explicit disagreement never chooses an endpoint by default.
    conflict = replace(v, members=(-1.0, 1.0))
    assert roles.pick(conflict) is None
    assert roles.pick(conflict, target_rule="position") == (0, "off")
    assert roles.pick(conflict, target_rule="member") == (1, "off")


@pytest.mark.parametrize(
    "change",
    [
        {"eligible": 0.0},
        {"power": 0.0},
        {"position": 0.0},
        {"members": (1.0, 1.0)},
        {"members": (-1.0, -1.0)},
        {"members": (0.0, -1.0)},
    ],
)
def test_no_tie_or_missing_target(roles, change):
    v = roles.Votes("f" * 64, 1.0, 1.0, 1.0, (1.0, -1.0))
    assert roles.pick(replace(v, **change)) is None


@pytest.mark.parametrize(
    "bad",
    [
        {"members": (0.0,)},
        {"power": True},
        {"position": None},
        {"eligible": float("nan")},
        {"members": (float("inf"), 1.0)},
    ],
)
def test_invalid_votes(roles, bad):
    with pytest.raises(ValueError):
        roles.pick(replace(roles.Votes("f" * 64, 1.0, 1.0, 1.0, (1.0, -1.0)), **bad))


@pytest.mark.parametrize(
    "duration,value", [("半分钟", 30), ("两分钟", 120), ("3分钟", 180), ("86400秒", 86400), ("一秒", 1)]
)
def test_bind_one_duration(roles, duration, value):
    text = "灯带2等" + duration + "后开"
    v = roles.Votes(capture(roles, text).binding, 1.0, 1.0, None, ())
    assert roles.advice(ROOM, text, v, registered_rooms=SITE) == Plan((Step("灯带2", "delay_on", value),))
    assert roles.advice(ROOM, text, replace(v, eligible=-1.0), registered_rooms=SITE) is None


@pytest.mark.parametrize(
    "duration",
    [
        "0秒",
        "01分钟",
        "3秒再等四秒",
        "3.5秒",
        "-4秒",
        "第2秒",
        "2分钟半",
        "两秒多",
        "2小时",
        "约三秒",
        "几秒",
        "5%",
        "86401秒",
        "三分钟30秒",
        "2秒再调到60%",
        "15秒后再过1小时",
        "两分钟后8点",
        "",
    ],
)
def test_never_truncate_unbound_duration(roles, duration):
    assert roles.seconds(ROOM, "等" + duration + "开灯带2") is None


@pytest.mark.parametrize("prefix", ["计时", "倒计时", "开始计时 ", "定时", "延时"])
def test_timer_introducer_is_not_a_compound_clock(roles, prefix):
    assert roles.seconds(ROOM, "帮我" + prefix + "九分钟然后打开窗灯") == 540
    assert roles.seconds(ROOM, "帮我" + prefix + "9分钟然后打开窗灯") == 540
    assert roles.seconds(ROOM, "帮我" + prefix + "九分钟半然后打开窗灯") is None
    assert roles.seconds(ROOM, "八时三分钟后打开窗灯") is None


def test_do_not_confuse_registered_digits_with_duration(roles):
    more = replace(ROOM, devices=ROOM.devices + (home.Device("灯带20", "lamp"),))
    assert roles.seconds(more, "等5秒再开灯带20") == 5
    assert roles.seconds(more, "灯带2过八秒开，灯带20保持") == 8
    assert roles.seconds(more, "灯带220秒开，窗灯保持") is None


@pytest.mark.parametrize("extra", ["从晚上八点开始", "两分半钟后", "一分", "半天后", "五天后"])
def test_no_second_implicit_time(roles, extra):
    assert roles.seconds(ROOM, extra + "30秒开窗灯") is None


def test_namespace_and_room_boundaries(roles):
    for text in ("等十二秒开厨房窗灯", "等12秒开窗灯第2路"):
        f = capture(roles, text)
        assert (
            roles.advice(ROOM, text, roles.Votes(f.binding, 1.0, 1.0, None, ()), registered_rooms=SITE)
            is None
        )
    for text in ("等五秒打开窗灯和方灯还有圆灯", "等五秒开所有灯"):
        with pytest.raises(ValueError):
            capture(roles, text)
    assert roles.seconds(ROOM, "灯带220秒开，窗灯保持") is None


def test_paired_device_answers_cannot_enable_a_rejected_delay(roles):
    text = "等十五秒开窗灯"
    f = capture(roles, text)
    choice = roles.Votes(f.binding, 1.0, -1.0, None, ())

    def compare(vote, actions):
        return roles.advice(ROOM, text, vote, registered_rooms=SITE, member_actions=actions)

    assert compare(choice, ("on",)).steps == (Step("窗灯", "delay_on", 15),)
    assert compare(replace(choice, eligible=-1.0), ("on",)) is None
    assert compare(choice, (None,)) is None
    with pytest.raises(ValueError, match="wrong_member_count"):
        compare(choice, ("on", "preserve"))


def examples(roles):
    rows = []
    labels = []
    for i in range(8):
        target = i % 2
        on = (i // 2) % 2
        valid = i < 4
        names = ("窗灯", "圆灯")
        key = str(i) * 64
        x = torch.tensor(
            [1 if valid else -1, 1 if on else -1, 1 if target == 0 else -1, 1], dtype=torch.float
        )
        a, b = torch.ones(4), -torch.ones(4)
        rows.append(
            roles.Frame(key, names, torch.stack([x, *((a, b) if target == 0 else (b, a)), x.clone()]))
        )
        labels.append(
            roles.Label(key, names[target], "on" if on else "off", (names[1 - target],))
            if valid
            else roles.Label(key, "", "decline")
        )
    return rows, labels


@pytest.mark.parametrize("face", ["intent", "review", "joint"])
def test_freeze_reload_and_refuse_changed_contract(roles, face, tmp_path):
    import home_base_readout_pack as pack

    rows, labels = examples(roles)
    conf = dict(parent="a" * 64, training=roles.training_digest(rows, labels), face=face)
    models = roles.train(rows, labels, **conf)
    loaded = {}
    for key, model in models.items():
        data = pack.serialize(model)
        path = tmp_path / key
        path.write_bytes(data)
        loaded[key] = pack.restore(path, roles.sha(data), model.contract)
    votes = roles.predict(loaded, rows, **conf)
    assert votes == roles.predict(models, rows, **conf)
    assert [roles.pick(v) for v in votes] == [(0, "off"), (1, "off"), (0, "on"), (1, "on")] + [None] * 4
    for changed in [
        {"parent": "c" * 64},
        {"training": "b" * 64},
        {"face": "intent" if face != "intent" else "joint"},
    ]:
        with pytest.raises(ValueError):
            roles.predict(loaded, rows, **(conf | changed))
    with pytest.raises(ValueError):
        roles.predict(loaded | {"member": loaded["power"]}, rows, **conf)


def test_training_rejects_unbound_target_and_hidden_leakage(roles):
    rows, labels = examples(roles)
    conf = dict(parent="a" * 64, training=roles.training_digest(rows, labels), face="joint")
    for change in (
        {"binding": "b" * 64},
        {"target": "方灯"},
        {"action": "cancel"},
        {"preserve": ()},
        {"action": "on"},
    ):
        with pytest.raises(ValueError):
            roles.train(rows, [replace(labels[0], **change), *labels[1:]], **conf)
    with pytest.raises(ValueError):
        roles.train([rows[0], *rows[:-1]], labels, **conf)
    for data in (torch.zeros(3, 4), torch.full((4, 4), float("nan")), torch.ones(4, 4, dtype=torch.long)):
        with pytest.raises(ValueError):
            roles.train([replace(rows[0], hidden=data), *rows[1:]], labels, **conf)
