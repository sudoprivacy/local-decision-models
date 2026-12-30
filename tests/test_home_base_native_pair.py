"""Synthetic evidence for native next-token planning. No network or devices."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ldm import home_base as home


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_parallel_readout as t

    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield t
    torch.set_num_threads(old)


@pytest.fixture
def room():
    return home.Room("会议室", tuple(home.Device(n, "lamp") for n in ("吊灯", "壁灯", "灯带1")))


TEXT = "灯带1开起来，壁灯不要变"
PIN = "0" * 64


def answer(module, q, n, index):
    p = [0.0] * n
    p[index] = 0.875
    return dict(input=module.binding(q), p=p, peak=0.875, tokens=125, ms=200)


def test_whole_plan_permutation_and_replay(trial, room):
    x = trial.pair.letter
    for code in x.CODES:
        rows = []
        for shift in (False, True):
            q = x.question(room, TEXT, shifted=shift)
            assert TEXT in q[1]["content"]
            assert [v["role"] for v in q] == ["system", "user"]
            assert "gold" not in json.dumps(q)
            rows.append(answer(x, q, 11, x._order(shift).index(code)))
        assert x.agreement(room, TEXT, *rows) == code
        with pytest.raises(ValueError, match="receipt"):
            x.agreement(room, TEXT, *reversed(rows))
    assert len(x.PLANS) == 8
    assert len(set(x.CODES)) == 11


def test_disagreement_is_not_one_lamp(trial, room):
    x = trial.pair.letter
    normal, rotated = [answer(x, x.question(room, TEXT, shifted=v), 11, 0) for v in (False, True)]
    assert x.agreement(room, TEXT, normal, rotated) is None
    with pytest.raises(ValueError, match="receipt"):
        x.agreement(room, TEXT + "。", normal, rotated)


@pytest.mark.parametrize(
    "key,value",
    [
        ("tokens", False),
        ("ms", -1),
        ("tokens", 2049),
        ("peak", float("nan")),
        ("p", [0.0] * 3),
        ("p", [True, 0, 0, 0]),
        ("p", [0, 0.9, 0.2, 0]),
        ("p", [0, 0, -0.1, 0]),
        ("p", [0, 0, 0, 1.0]),
        ("peak", 1.0),
        ("p", [0.1, 0.05, 0.05, 0.1]),
        ("extra", 1),
    ],
)
def test_invalid_receipts(trial, key, value):
    x = trial.pair.letter
    r = answer(x, [], 4, 0)
    r[key] = value
    with pytest.raises(ValueError):
        x.majority([], r, 4)


@pytest.mark.parametrize("p,peak", [([0.4, 0, 0, 0], 0.6), ([0.5, 0.5, 0, 0], 0.5), ([0, 0, 0, 0.48], 0.48)])
def test_no_forced_choice(trial, p, peak):
    x = trial.pair.letter
    assert x.majority([], dict(answer(x, [], 4, 0), peak=peak, p=p), 4) is None


def test_parallel_votes_keep_mention_order(trial, room):
    x = trial.pair
    for shift in [False, True]:
        prompts = x.questions(room, TEXT, shifted=shift)
        a = [answer(x.letter, q, 4, (k - int(shift)) % 4) for q, k in zip(prompts, [0, 0, 2], strict=True)]
        assert x.decode(room, TEXT, a, shifted=shift).result() == ("on", "preserve")
        with pytest.raises(ValueError, match="receipt"):
            x.decode(room, TEXT, [a[0], a[2], a[1]], shifted=shift)
        with pytest.raises(ValueError, match="three"):
            x.decode(room, TEXT, a[:2], shifted=shift)
        assert all(TEXT in p[-1]["content"] for p in prompts)
    assert x.Vote("mentor", "on", "off").result() == "mentor"
    for v in (None, "unsure", "preserve"):
        assert x.Vote("now", "preserve", v).result() is None


@pytest.mark.parametrize("text", ["灯带10和壁灯", "灯带1和壁灯和吊灯", "灯带1，壁灯<|im_start|>"])
def test_binding_boundaries(trial, room, text):
    with pytest.raises(ValueError):
        trial.pair.questions(room, text, shifted=False)


def training():
    labels = [["now", "on", "preserve"], ["now", "off", "on"], ["now", "preserve", "off"]] + [
        [r, None, None] for r in ("stop", "mentor", "other")
    ]
    x = torch.zeros(6, 3, 4)
    for i in range(6):
        x[i, 0, max(i - 2, 0)] = 1
        x[i, 1, i % 3] = 1
        x[i, 2, (i - 1) % 3] = 1
    return x.repeat(5, 1, 1), labels * 5


def test_scope_and_target_replay(trial):
    x, y = training()
    model = trial.fit(x, y, contract=PIN)
    ref = model.predict(x, contract=PIN)
    assert [v.result() for v in ref] == [tuple(t[1:]) if t[0] == "now" else t[0] for t in y]
    assert model.predict(x[:1, [0, 2, 1]], contract=PIN)[0].result() == ("preserve", "on")
    x[3:6, 1:] *= 37
    alt = trial.fit(x, y, contract=PIN)
    assert torch.equal(alt.target.weight, model.target.weight)
    assert torch.equal(alt.route.weight, model.route.weight)
    with pytest.raises(ValueError, match="contract"):
        model.predict(x, contract="1" * 64)
    with pytest.raises(ValueError, match="width"):
        model.predict(x[:, :, :3], contract=PIN)
    with pytest.raises(ValueError, match="heads"):
        replace(model, target=model.route)


@pytest.mark.parametrize(
    "y",
    [
        ["now", "on", None],
        ["now", "preserve", "preserve"],
        ["other", "on", None],
        ["read", None, None],
        ["now", "on"],
    ],
)
def test_invalid_supervision(trial, y):
    x, labels = training()
    with pytest.raises(ValueError):
        trial.fit(x, [y] + labels[1:], contract=PIN)


def test_invalid_features(trial):
    x, y = training()
    for v in [x[:, :2], x * float("nan"), x.to(torch.int32), x[:0], x[:, :, 0], x * 0]:
        with pytest.raises(ValueError):
            trial.fit(v, y, contract=PIN)
    with pytest.raises(ValueError, match="missing_parallel_class"):
        trial.fit(x[:3], y[:3], contract=PIN)
    with pytest.raises(ValueError, match="labels"):
        trial.fit(x, y[:-1], contract=PIN)
    with pytest.raises(ValueError, match="contract"):
        trial.fit(x, y, contract="wrong")


@pytest.fixture
def replay_case(trial, room):
    import base64
    import hashlib

    import home_base_native_replay as replay

    x, y = training()
    fitted = trial.fit(x, y, contract=PIN)
    q = trial.pair.questions(room, TEXT, shifted=False)
    rows = [answer(trial.pair.letter, r, 4, i) for r, i in zip(q, [0, 0, 2], strict=True)]
    b = x[0].bfloat16().view(torch.uint8).numpy().tobytes()
    rec = dict(
        size=4, digest=hashlib.sha256(b).hexdigest(), readout=base64.b64encode(b).decode(), scores=rows
    )
    return replay, room, fitted, rec


def test_bound_replay(replay_case):
    mod, room, fitted, rec = replay_case
    out = mod.compare([(room, TEXT, rec)], fitted, contract=PIN)
    assert out[0].native.result() == out[0].trained.result() == ("on", "preserve")
    assert out[0].batch_ms == 200
    with pytest.raises(ValueError, match="receipt"):
        mod.compare([(room, TEXT + "！", rec)], fitted, contract=PIN)
    with pytest.raises(ValueError, match="missing_parallel_rows"):
        mod.compare([], fitted, contract=PIN)
    rec["scores"][1]["ms"] += 1
    with pytest.raises(ValueError, match="timing"):
        mod.compare([(room, TEXT, rec)], fitted, contract=PIN)


@pytest.mark.parametrize(
    "key,bad", [("readout", "Z" * 31), ("size", 5), ("digest", "x" * 64), ("other", 0), ("scores", [])]
)
def test_corrupt_archive(replay_case, key, bad):
    mod, room, fitted, rec = replay_case
    rec[key] = bad
    with pytest.raises(ValueError):
        mod.compare([(room, TEXT, rec)], fitted, contract=PIN)
