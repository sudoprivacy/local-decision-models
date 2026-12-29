from pathlib import Path

import pytest
import torch

from ldm import home_base as h

ROOM = h.Room("书房", (h.Device("甲灯", "lamp"), h.Device("乙灯", "lamp")))


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_request_scope as scope
    import home_base_request_windows as windows

    return scope, windows


def rows(scope):
    return [
        (scope.encode(ROOM, text), i)
        for i, text in enumerate(("甲灯乙灯都别动", "开甲灯，保留乙灯", "甲灯别动，开乙灯", "甲灯和乙灯都开"))
    ]


def test_support_is_per_request_and_names_are_marked(api):
    scope, w = api
    row = scope.encode(ROOM, "开甲灯开甲灯开甲灯开甲灯")
    data = [(row, 1)] + [(scope.encode(ROOM, "关乙灯"), 1)] * 2
    terms = w._vocabulary(data, float("inf"))
    assert ("#5",) in terms and ("开",) not in terms and ("关",) not in terms
    assert all("甲" not in x and "乙" not in x for x in terms)
    with pytest.raises(TimeoutError):
        w._vocabulary(data, 0)


def test_fixed_head_reloads_and_compares_per_request(api):
    scope, w = api
    a, b = [row for row, _ in rows(scope)][:2]
    terms = (("开", "#5"), ("都", "别"))
    head = w.Classifier(terms)
    with pytest.raises(ValueError, match="evaluation_mode"):
        head.predict([a])
    with torch.no_grad():
        head.projection.weight[0, 1] = 10
        head.projection.weight[1, 0] = 10
    restored = w.Classifier([list(term) for term in terms])
    restored.load_state_dict(head.state_dict(), strict=True)
    logits = restored.eval().predict([b, a])
    assert logits == head.eval().predict([b]) + head.predict([a])
    assert [w.roles.choice(x) for x in logits] == [1, 0]
    for data in ([], [a] * 129):
        with pytest.raises(ValueError, match="invalid_batch"):
            restored.predict(data)
    with torch.no_grad():
        restored.bias[0] = float("inf")
    with pytest.raises(ValueError, match="invalid_role_scores"):
        restored.predict([b])


@pytest.mark.parametrize("terms", [[], ["abc"], [()], [["a"], ("a",)], [("a",) * 6], [(1,)]])
def test_reject_bad_vocabulary(api, terms):
    with pytest.raises(ValueError, match="scope_"):
        api[1].Classifier(terms)


def test_fit_bounds_and_reproducibility(api, monkeypatch):
    scope, w = api
    samples = rows(scope)
    opts = dict(seed=123, steps=2, size=4, seconds=30)
    with monkeypatch.context() as local:
        local.setattr(torch, "get_num_threads", lambda: 2)
        with pytest.raises(ValueError, match="single_cpu"):
            w.fit(samples, **opts)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for k, v in (("steps", 1201), ("seconds", 301), ("size", 0), ("seed", True)):
            with pytest.raises(ValueError, match="invalid_limits"):
                w.fit(samples, **(opts | {k: v}))
        with pytest.raises(ValueError, match="invalid_role_supervision"):
            w.fit(samples[:-1], **opts)
        before = torch.get_rng_state()
        a, vocab = w.fit(samples * 3, **opts)
        b, again = w.fit(samples * 3, **opts)
        assert torch.equal(before, torch.get_rng_state())
        assert vocab == again
        assert a.predict([samples[1][0]]) == b.predict([samples[1][0]])
    finally:
        torch.set_num_threads(previous)
