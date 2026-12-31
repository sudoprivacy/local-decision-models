"""Synthetic checks of ordinal corrections and bounded spatial contrast training."""

from dataclasses import replace
from pathlib import Path

import pytest

from ldm.home_base import Decision, Device, Room

ROOM = Room("画室", (Device("蓝灯", "lamp"), Device("红灯", "lamp")))


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_correction_audit as m

    return m


def _side(m, idx, before, after):
    from home_base_score import score_batch

    text = "开蓝灯，关红灯。最后只要第" + str(idx + 1) + "项"
    names = ("蓝灯", "红灯")
    wanted = Decision("write", ((names[idx], ("on", "off")[idx]),), (names[1 - idx],))
    batch = m.turn.questions(ROOM, text)

    def response(labels):
        votes = [[float(code == tag) for code in q["codes"]] for q, tag in zip(batch, labels, strict=True)]
        return score_batch(batch, lambda _: (votes, 1), turn_review=True)

    return m.Correction(ROOM, text, wanted, response(before), response(after))


FIRST = ["one", "on", "preserve", "named_now"]
SECOND = ["one", "preserve", "off", "named_now"]
BOTH = ["pair", "on", "off", "named_now"]


def test_audit_requires_both_sides_and_validates_role_conflicts(audit):
    a = _side(audit, 0, ["one", "on", "off", "named_now"], FIRST)
    b = _side(audit, 1, BOTH, SECOND)
    result = audit.audit([(a, b)])
    assert result["reference"]["one_but_wrong_roles"] == 1
    assert result["reference"]["wrote_preserved"] == 1
    assert result["reference"]["exact"] == 0
    assert result["candidate"]["both_exact"] == result["changes"]["new_complete_pairs"] == 1
    assert result["changes"]["removed_write_errors"] == 1
    assert result["changes"]["fixed"] == result["candidate"]["preserve_exact"] == 2
    assert "蓝灯" not in repr(result) and "蓝灯" not in repr(a)


def test_audit_exposes_fresh_wrong_write_and_rejects_mismatched_evidence(audit):
    a = _side(audit, 0, FIRST, FIRST)
    b = _side(audit, 1, SECOND, FIRST)
    result = audit.audit([(a, b)])
    assert result["candidate"]["exact"] == 1
    assert result["candidate"]["both_exact"] == 0
    assert result["changes"]["lost_complete_pairs"] == result["changes"]["new_write_errors"] == 1
    for rows in (
        [],
        [(a, a)],
        [(a, b), (a, b)],
        [(a, replace(b, reference=a.reference))],
        [(a, replace(b, expected=Decision("stop")))],
        [(a, replace(b, room=Room("另一间", ROOM.devices)))],
    ):
        with pytest.raises(ValueError):
            audit.audit(rows)


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_place_contrasts as m

    prev = m.torch.get_num_threads()
    m.torch.set_num_threads(1)
    try:
        yield m
    finally:
        m.torch.set_num_threads(prev)


def _inputs(m):
    p = m.place

    def item(text, mark, whole):
        return p.encode(ROOM, text), (mark,), whole

    old = [item("开蓝灯", 0, 0), item("隔壁的蓝灯", 1, 1), item("别动隔壁的红灯", 2, 0)]
    pair = (item("蓝灯，前一句", 0, 0), item("蓝灯，前一间", 1, 1))
    net = m.spans.Tagger(m.spans.vocabulary([x[0].sequence for x in old])).eval()
    return net, old, [pair]


@pytest.mark.parametrize("rare", [True, False])
def test_adaptation_is_reproducible_without_mutating_frozen_parent(adapter, rare):
    m = adapter
    net, old, pairs = _inputs(m)
    orig = {k: v.clone() for k, v in net.state_dict().items()}
    cfg = dict(seed=4, size=4, steps=3, seconds=15, rare_only=rare)
    rng = m.torch.get_rng_state()
    model, chars = m.refine(net, old, pairs, **cfg)
    other, vocab = m.refine(net, old, pairs, **cfg)
    assert m.torch.equal(rng, m.torch.get_rng_state())
    assert not model.training and not net.training and chars == vocab
    assert all(m.torch.equal(v, net.state_dict()[k]) for k, v in orig.items())
    assert all(m.torch.equal(v, other.state_dict()[k]) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in net.parameters())
    if rare:
        # The old embedding table may have been re-indexed by new vocabulary.
        initial = m._initialize(net, chars)
        changed = (initial.embed.weight != model.embed.weight).any(1)
        assert set(changed.nonzero().flatten().tolist()) == {model.lookup[c] for c in "句间"}
        for k, v in model.state_dict().items():
            if k != "embed.weight":
                assert m.torch.equal(v, orig[k])


def test_unnamed_location_pairs_train_only_the_global_label_and_require_opt_in(adapter):
    m = adapter
    net, old, named = _inputs(m)
    here = (m.place.encode(ROOM, "房间里的灯都关掉"), (), m.place.HERE)
    away = (m.place.encode(ROOM, "对面房间里的灯都关掉"), (), m.place.OTHER)
    pairs = [(here, away)]
    with pytest.raises(ValueError, match="invalid_place_contrast"):
        m._paired(old, pairs)
    for bad in (named, [(away, here)], [(here, named[0][1])], [(here, away), (here, away)]):
        with pytest.raises(ValueError):
            m._paired(old, bad, unnamed=True)
    with pytest.raises(ValueError, match="invalid_place_mode"):
        m._paired(old, pairs, unnamed=1)
    _, checked = m._paired(old, pairs, unnamed=True)
    for (row, target), code in zip(checked[0], (m.place.HERE, m.place.OTHER), strict=True):
        assert target == (m.place._IGNORE,) * len(row.sequence.symbols) + (code,)
    model, _ = m.refine(net, old, pairs, seed=5, size=4, steps=2, seconds=15, unnamed=True)
    assert not model.training and all(p.grad is None for p in net.parameters())


def test_unnamed_audit_counts_local_recovery_and_cross_room_risk(adapter, monkeypatch):
    m = adapter
    old, new = (tuple(_inputs(m)[0] for _ in range(3)) for _ in range(2))
    pairs = [(ROOM, "屋里所有灯都关了吧", "隔壁屋里所有灯都关了吧")]
    with pytest.raises(ValueError, match="different_place_targets"):
        m.audit_pairs(old, new, pairs)
    for a, b in (("打开蓝灯", "打开别处的蓝灯"), ("打开所有灯", "隔壁蓝灯打开")):
        with pytest.raises(ValueError, match="different_place_targets"):
            m.audit_unnamed(old, new, [(ROOM, a, b)])
    with pytest.raises(ValueError, match="duplicate_place_example"):
        m.audit_unnamed(old, new, pairs * 2)
    monkeypatch.setattr(m.place, "predict", lambda net, rows: [(int(net in old),)] * len(rows))
    report = m.audit_unnamed(old, new, pairs)
    assert report["candidate"] == {"local_passed": 1, "remote_passed": 1, "both_correct": 0}
    assert report["reference"]["local_passed"] == 0
    assert report["new_remote"] == 1 and report["lost_local"] == 0


def test_place_pairs_report_new_remote_and_lost_local_separately(adapter, monkeypatch):
    m = adapter
    before = tuple(_inputs(m)[0] for _ in range(3))
    after = tuple(_inputs(m)[0] for _ in range(3))
    pairs = [
        (ROOM, "打开蓝灯", "打开隔壁的蓝灯"),
        (ROOM, "请关掉红灯", "请关掉楼上的红灯"),
        (ROOM, "点亮蓝灯", "点亮另外一间里的蓝灯"),
    ]
    cases = [m.place.encode(room, t) for room, left, right in pairs for t in (left, right)]
    initial = [(0, 0), (0, 1), (1, 0), (0, 0), (0, 0), (0, 1)]
    updated = [(2, 0), (0, 0), (0, 0), (0, 1), (0, 0), (1, 0)]

    def predict(net, rows):
        values = initial if net in before else updated
        return [values[cases.index(row)] for row in rows]

    monkeypatch.setattr(m.place, "predict", predict)
    monkeypatch.setattr(m.spans, "MAX_BATCH", 3)
    assert m.audit_pairs(before, after, pairs) == {
        "pairs": 3,
        "reference": {"local_passed": 2, "remote_passed": 1, "both_correct": 2},
        "candidate": {"local_passed": 2, "remote_passed": 1, "both_correct": 2},
        "lost_local": 1,
        "new_remote": 1,
    }


def test_place_pairs_reject_target_mismatch_or_duplicate_encodings(adapter):
    m = adapter
    panel = tuple(_inputs(m)[0] for _ in range(3))
    for pairs in [
        [],
        [(ROOM, "打开灯", "关上灯")],
        [(ROOM, "打开红灯", "打开楼下的蓝灯")],
        [(ROOM, "打开红灯", "打开隔壁的红灯，再关红灯")],
        [(ROOM, "打开蓝灯", "打开隔壁的蓝灯"), (ROOM, "打开红灯", "打开楼上的红灯")],
    ]:
        with pytest.raises(ValueError):
            m.audit_pairs(panel, panel, pairs)


def test_suffixes_track_shifted_errors_and_ignore_batch_boundaries(adapter, monkeypatch):
    m = adapter
    original, candidate = [tuple(_inputs(m)[0] for _ in range(3)) for _ in range(2)]
    cases = [(ROOM, "开红灯", "开隔壁红灯", "，拜托了"), (ROOM, "关蓝灯", "关楼下蓝灯", "，谢谢")]
    rows = [
        m.place.encode(r, text + suffix)
        for r, here, away, tail in cases
        for suffix in ("", tail)
        for text in (here, away)
    ]

    def predict(net, batch):
        # Both panels fail on exactly one remote extension, on different requests.
        blocked = (1, 2, 5, 7) if net in original else (1, 3, 5, 6)
        return [(0, int(rows.index(row) in blocked)) for row in batch]

    monkeypatch.setattr(m.place, "predict", predict)
    monkeypatch.setattr(m.spans, "MAX_BATCH", 3)
    result = m.audit_suffixes(original, candidate, iter(cases))
    assert result["plain"]["candidate"]["both_correct"] == 2
    extended = result["extended"]
    assert extended["reference"] == extended["candidate"]
    assert extended["candidate"]["remote_passed"] == extended["new_remote"] == extended["lost_local"] == 1
    for which in ("reference_effect", "candidate_effect"):
        assert result[which]["new_remote"] == result[which]["lost_local"] == 1
    assert "红灯" not in repr(result)


def test_suffixes_cannot_change_references_or_inflate_sample_size(adapter, monkeypatch):
    m = adapter
    panel = tuple(_inputs(m)[0] for _ in range(3))
    case = (ROOM, "开蓝灯", "开楼下蓝灯")
    for tail in (None, "", " ", "再开红灯", "，在画室"):
        with pytest.raises(ValueError):
            m.audit_suffixes(panel, panel, [(*case, tail)])
    with pytest.raises(ValueError, match="changed_place_reference"):
        m.audit_suffixes(panel, panel, [(ROOM, "开蓝灯，画", "开隔壁蓝灯，画", "室")])
    with pytest.raises(ValueError, match="duplicate_place_example"):
        m.audit_suffixes(panel, panel, [(*case, "吧"), (ROOM, "开蓝灯吧", "开楼下蓝灯吧", "谢谢")])
    monkeypatch.setattr(m.spans, "MAX_ROWS", 3)
    with pytest.raises(ValueError, match="invalid_contrast_size"):
        m.audit_suffixes(panel, panel, [(*case, "吧")])


def test_interpolation_preserves_endpoints_and_aligns_reindexed_rows(adapter):
    m = adapter
    net, old, pairs = _inputs(m)
    tuned, chars = m.refine(net, old, pairs, seed=47, size=8, steps=4, seconds=15)
    orig = [{k: v.clone() for k, v in model.state_dict().items()} for model in (net, tuned)]
    rng = m.torch.get_rng_state()
    for fraction, source in enumerate((net, tuned)):
        replica = m.interpolate(net, tuned, fraction=fraction)
        assert not replica.training and replica.lookup == source.lookup
        for k, value in replica.state_dict().items():
            original = source.state_dict()[k]
            assert value.data_ptr() != original.data_ptr() and m.torch.equal(value, original)
    mix = m.interpolate(net, tuned, fraction=0.25)
    assert m.torch.equal(rng, m.torch.get_rng_state())
    assert not mix.training and mix.lookup == tuned.lookup
    assert any(mix.lookup[k] != i for k, i in net.lookup.items())
    aligned = m._initialize(net, chars)
    for k, value in mix.state_dict().items():
        assert m.torch.equal(value, m.torch.lerp(aligned.state_dict()[k], orig[1][k], 0.25))
    for idx, model in enumerate((net, tuned)):
        assert all(m.torch.equal(v, orig[idx][k]) for k, v in model.state_dict().items())


def test_interpolation_rejects_invalid_adaptation(adapter):
    m = adapter
    net, old, pairs = _inputs(m)
    tuned, _ = m.refine(net, old, pairs, seed=12, size=4, steps=2, seconds=15)
    for fraction in (-0.1, 1.01, True, float("nan"), "0.9"):
        with pytest.raises(ValueError, match="invalid_place_fraction"):
            m.interpolate(net, tuned, fraction=fraction)
    with pytest.raises(ValueError, match="missing_parent_symbols"):
        m.interpolate(tuned, net, fraction=0.25)
    with m.torch.no_grad():
        tuned.context.bias_hh_l0[0] = float("inf")
    with pytest.raises(ValueError, match="invalid_span_weights"):
        m.interpolate(net, tuned, fraction=0)


def test_focused_adaptation_only_updates_selected_rows(adapter):
    m = adapter
    net, old, pairs = _inputs(m)
    cfg = dict(seed=19, size=4, steps=5, seconds=15, embedding_chars=("句",))
    result, chars = m.refine(net, old, pairs, **cfg)
    assert set(chars) == set(net.lookup) | {"句"}
    expected = m._initialize(net, chars)
    for k, v in result.state_dict().items():
        if k == "embed.weight":
            changed = (expected.embed.weight != v).any(1).nonzero().flatten().tolist()
            assert changed == [result.lookup["句"]]
        else:
            assert m.torch.equal(v, net.state_dict()[k])
    # A different contrast containing none of the adapted rows must not drift.
    left = m.place.encode(ROOM, "蓝灯，前一间")
    assert m.place.predict(result, [left]) == m.place.predict(net, [left])


@pytest.mark.parametrize("selection", [(), ("句", "句"), ("明",), ("",), ("01",), (7,), ["句"], True])
def test_invalid_focused_embedding_selection(adapter, selection):
    m = adapter
    net, old, pairs = _inputs(m)
    cfg = dict(seed=11, size=4, steps=1, seconds=10)
    with pytest.raises(ValueError):
        m.refine(net, old, pairs, **cfg, embedding_chars=selection)
    with pytest.raises(ValueError):
        m.refine(net, old, pairs, **cfg, embedding_chars=("句",), rare_only=True)


def test_projection_aligns_rows_and_preserves_unselected_inputs(adapter):
    m = adapter
    net, old, pairs = _inputs(m)
    tuned, _ = m.refine(net, old, pairs, seed=19, size=4, steps=5, seconds=15, embedding_chars=("句", "间"))
    snapshot = [{k: v.clone() for k, v in t.state_dict().items()} for t in (net, tuned)]
    rng = m.torch.get_rng_state()
    candidate = m.project_embeddings(net, tuned, embedding_chars=("间",), fraction=0.75)
    assert m.torch.equal(rng, m.torch.get_rng_state())
    assert not candidate.training and set(candidate.lookup) == set(net.lookup) | {"间"}
    assert candidate.lookup["间"] != tuned.lookup["间"]
    expected = m._initialize(net, tuple(candidate.lookup))
    with m.torch.no_grad():
        expected.embed.weight[expected.lookup["间"]].lerp_(tuned.embed.weight[tuned.lookup["间"]], 0.75)
        rows = [x[0] for x in old] + [pairs[0][0][0]]
        before = net(*m.place._batch(rows, net.lookup))
        after = candidate(*m.place._batch(rows, candidate.lookup))
    assert m.torch.equal(before, after)
    for before, model in zip([*snapshot, expected.state_dict()], (net, tuned, candidate), strict=True):
        assert all(m.torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_projection_rejects_invalid_selection_or_unrelated_training(adapter):
    m = adapter
    net, old, pairs = _inputs(m)
    tuned, _ = m.refine(net, old, pairs, seed=19, size=4, steps=2, seconds=15, embedding_chars=("句",))
    for fraction in (-0.1, 0, 1.1, True, float("nan"), "0.9"):
        with pytest.raises(ValueError, match="invalid_embedding_projection"):
            m.project_embeddings(net, tuned, embedding_chars=("句",), fraction=fraction)
    for chars in ((), ("间",), ("句", "句"), ["句"]):
        with pytest.raises(ValueError):
            m.project_embeddings(net, tuned, embedding_chars=chars, fraction=1)
    with m.torch.no_grad():
        for tensor in (tuned.context.weight_ih_l0, tuned.project.bias, tuned.embed.weight[m.spans.UNKNOWN]):
            original = tensor.clone()
            tensor.add_(1)
            with pytest.raises(ValueError, match="not_embedding_only"):
                m.project_embeddings(net, tuned, embedding_chars=("句",), fraction=1)
            tensor.copy_(original)
        tuned.embed.weight[tuned.lookup["句"], 0] = float("nan")
        with pytest.raises(ValueError, match="invalid_place_weights"):
            m.project_embeddings(net, tuned, embedding_chars=("句",), fraction=1)


def test_combine_updates_aligns_deltas_and_preserves_non_shared_rows(adapter):
    m = adapter
    net, old, pairs = _inputs(m)
    full, _ = m.refine(net, old, pairs, seed=4, steps=4, size=8, seconds=15)
    chars = tuple(sorted(set(net.lookup) | {"新"}))
    aux = m._initialize(net, chars).eval()
    with m.torch.no_grad():
        aux.embed.weight[aux.lookup["新"]].fill_(7)
        aux.embed.weight[aux.lookup["开"]].add_(1)
    control = m.interpolate(net, full, fraction=0.75)
    rng = m.torch.get_rng_state()
    output = m.combine_updates(net, full, aux, full_weight=0.75, embedding_weight=0.5)
    assert m.torch.equal(rng, m.torch.get_rng_state())
    assert output.lookup == control.lookup and "新" not in output.lookup
    for name, ref in control.state_dict().items():
        expected = ref.clone()
        if name == "embed.weight":
            expected[control.lookup["开"]].add_(0.5)
        m.torch.testing.assert_close(output.state_dict()[name], expected)
    for bad in (True, float("nan"), 1.1, -0.1):
        with pytest.raises(ValueError, match="invalid_embedding_fraction"):
            m.combine_updates(net, full, aux, full_weight=1, embedding_weight=bad)
    with pytest.raises(ValueError, match="not_embedding_only"):
        m.combine_updates(net, full, full, full_weight=0.5, embedding_weight=0.5)


def test_bad_pairs_and_unbounded_training_fail(adapter):
    m = adapter
    net, old, pairs = _inputs(m)
    left, right = pairs[0]
    cfg = dict(seed=0, size=4, steps=1, seconds=10)
    for bad in ([], [(right, left)], [(left, left)], pairs * 2, [(old[0], right)]):
        with pytest.raises(ValueError):
            m.refine(net, old, bad, **cfg)
    for override in (dict(size=6), dict(steps=1201), dict(seconds=0), dict(seed=True), dict(rare_only=1)):
        with pytest.raises(ValueError):
            m.refine(net, old, pairs, **(cfg | override))
    with pytest.raises(ValueError):
        m.refine(net.train(), old, pairs, **cfg)
