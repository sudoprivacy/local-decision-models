"""CPU-only two-lamp contrast tests. No device or private example files."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def pair(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_pair_speech as capture
    import home_base_pair_speech_audit as audit

    from ldm.home_base import Device, Room

    room = Room("测试", tuple(Device(name, "lamp") for name in ("壁灯", "台灯", "夜灯")))
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield capture, audit, room
    finally:
        torch.set_num_threads(original)


class Head(torch.nn.Module):
    def _readout_positions(self, row, meta, length, device):
        return row, [1, 2, 0, 1]

    def forward(self, hidden, logits, meta):
        return logits


@pytest.mark.parametrize("mode", ["ok", "missing", "twice", "shape", "wrong_order", "error"])
def test_counted_feature_tap_is_one_forward_and_removes_hook(pair, mode):
    capture, _, room = pair
    text = "把台灯开到45%，关掉壁灯"
    head = Head()
    hidden = torch.arange(60.0, requires_grad=True).view(4, 3, 5)
    logits = torch.zeros(4, 3, 9)
    calls = []

    def score(queries):
        calls.append(queries)
        sizes = [len(q["options"]) for _, q in queries]
        rows = list(range(4))
        if mode == "wrong_order":
            rows.reverse()
        meta = {"record_index": rows, "n_options": sizes}
        if mode == "error":
            raise RuntimeError("engine failed")
        for _ in range({"twice": 2, "missing": 0}.get(mode, 1)):
            out = head(hidden[:2] if mode == "shape" else hidden, logits, meta)
            assert out is logits
        return [[1.0] + [0.0] * (n - 1) for n in sizes], 20

    if mode == "ok":
        trace, copied = capture.observe_pair(head, room, text, score)
        assert not copied.requires_grad
        torch.testing.assert_close(copied, hidden[[0, 3], 1])
        copied.zero_()
        assert hidden[0, 1, 0] == 5
        assert set(trace) == {"arm", "binding", "route", "review", "version"}
        assert trace["arm"] == "level_counts"
    else:
        with pytest.raises(RuntimeError if mode == "error" else ValueError):
            capture.observe_pair(head, room, text, score)
    assert len(calls) == 1 and len(calls[0]) == 4
    assert not head._forward_pre_hooks


def test_invalid_device_count_stops_before_scoring(pair):
    capture, _, room = pair
    head = Head()
    with pytest.raises(ValueError, match="expected_two_lamps"):
        capture.observe_pair(head, room, "打开壁灯", lambda _: pytest.fail("unexpected call"))
    assert not head._forward_pre_hooks


def test_contract_binds_view_and_training_method(pair):
    _, audit, _ = pair
    import home_base_readout_pack as pack

    digest = "1" * 64
    x = torch.randn(20, 2, 8, generator=torch.Generator().manual_seed(123))
    models = audit.fit(x, [1, 0] * 10, digest)
    assert len({m.contract for m in models.values()}) == 4
    assert audit.PRIMARY == "review_paired"
    for label, model in models.items():
        channel, method = label.split("_")
        assert model.contract == audit.contract(digest, channel, method)
        assert pack.serialize(model)
        with pytest.raises(ValueError, match="wrong_feature_contract"):
            model.margins(x[:, 0], audit.contract("2" * 64, channel, method))
    with pytest.raises(ValueError, match="expected_opposite_pairs"):
        audit.fit(x, [1, 1] * 10, digest)
    with pytest.raises(ValueError, match="invalid_pair_speech_features"):
        audit.channel(x[:, 0], "review")
    with pytest.raises(ValueError, match="invalid_pair_speech_contract"):
        audit.contract(digest, "other", "paired")


def test_score_only_vetoes_and_ties_stop(pair):
    _, audit, _ = pair
    report = audit.audit(
        [True, True, True, False, False],
        [False, True, True, True, False],
        [1.0, 0.0, 0.4, -0.1, 0.5],
        exact=[False, True, False, False, False],
    )
    assert report["head"] == {"identified": 2, "overreach": 1}
    assert report["before"] == {"identified": 2, "overreach": 1, "exact": 1, "wrong_pair": 2}
    assert report["after"] == {"identified": 1, "overreach": 0, "exact": 0, "wrong_pair": 1}
    with pytest.raises(ValueError, match="invalid_pair_speech_match"):
        audit.audit([True], [False], [0.0], exact=[True])
    for margin in (float("nan"), float("inf"), True, "1"):
        with pytest.raises(ValueError, match="invalid_pair_speech_audit"):
            audit.audit([True], [True], [margin])


def test_joint_roles_bind_mention_order_and_do_not_turn_ties_into_neither(pair):
    import home_base_requested_lamps as roles

    key = "9" * 64
    # All four synthetic classes are separable in the second view.
    labels = [3, 0, 1, 2] * 3
    values = torch.eye(4)[labels]
    features = torch.stack((values.flip(1), values), dim=1)
    heads = roles.fit(features, labels, name="review", digest=key)
    assert roles.predict(features, heads, name="review", digest=key) == labels
    assert roles.choose([1, 0, 1, 0]) is None
    assert roles.choose([1, 0, 0, 0]) == 0
    with pytest.raises(ValueError, match="invalid_role_scores"):
        roles.choose([1, 0, float("nan"), 0])
    with pytest.raises(ValueError, match="invalid_role_targets"):
        roles.fit(features, [0, 1] * 6, name="review", digest=key)
    with pytest.raises(ValueError, match="wrong_feature_contract"):
        roles.predict(features, heads[::-1], name="review", digest=key)
    with pytest.raises(ValueError, match="wrong_feature_contract"):
        roles.predict(features, heads, name="intent", digest=key)
    with pytest.raises(ValueError, match="missing_role_head"):
        roles.predict(features, heads[:3], name="review", digest=key)
    with pytest.raises(ValueError, match="invalid_role_contract"):
        roles.contract(key, "review", True)


def test_role_diagnostic_reports_scope_separately_from_actions_and_never_returns_a_plan(pair):
    capture, _, room = pair
    import home_base_requested_lamps as roles

    text = "台灯调到55%，再把壁灯关掉"
    batch = capture.counted.questions(room, text, arm=capture.ARM)
    codes = ["pair", "brightness:55", "off", "named_now"]
    answers = [[float(c == code) for c in q["codes"]] for q, code in zip(batch, codes, strict=True)]
    trace = capture.replay.probe(room, text, capture.ARM, lambda _: (answers, 50))
    goals = {"壁灯": "off", "台灯": "brightness:55"}
    assert roles.diagnose(room, text, trace, 3, goals) == {"scope_match": True, "changes": "exact"}
    assert roles.diagnose(room, text, trace, 1, goals)["changes"] == "partial"
    assert roles.diagnose(room, text, trace, 2, {"台灯": "brightness:55"})["changes"] == "wrong"
    assert roles.diagnose(room, text, trace, 0, {}) == {"scope_match": True, "changes": "exact"}
    assert roles.diagnose(room, text, trace, 0, goals)["changes"] == "missed"
    assert roles.diagnose(room, text, trace, None, {})["changes"] == "undecided"
    with pytest.raises(ValueError, match="invalid_role_expectation"):
        roles.diagnose(room, text, trace, 3, {"夜灯": "off"})
    with pytest.raises(ValueError, match="invalid_role_mask"):
        roles.diagnose(room, text, trace, True, goals)
    with pytest.raises(ValueError, match="inconsistent_scope_experiment"):
        roles.diagnose(room, text + "。", trace, 3, goals)
    answers[1] = [0.5, 0.5] + [0.0] * (len(answers[1]) - 2)
    tied = capture.replay.probe(room, text, capture.ARM, lambda _: (answers, 50))
    assert roles.diagnose(room, text, tied, 3, goals) == {"scope_match": True, "changes": "missed"}
