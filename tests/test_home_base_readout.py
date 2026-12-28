"""Synthetic readout checks. These tests never require a checkpoint or open a device."""

from pathlib import Path

import pytest
import torch

from ldm.home_base import Decision


@pytest.fixture
def components(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_features as features
    import home_base_readout as model
    from home_base_turn import review_question

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield model, features, review_question
    finally:
        torch.set_num_threads(previous)


KEY = "b" * 64


class Head(torch.nn.Module):
    def _readout_positions(self, row, meta, length, device):
        return torch.as_tensor(row), torch.as_tensor(meta["column"])

    def forward(self, hidden, logits, meta):
        return logits


def layout(count=2):
    hidden = torch.arange(count * 3 * 4, dtype=torch.float32).reshape(count, 3, 4).requires_grad_()
    logits = torch.rand(count, 3, 12)
    meta = {"record_index": list(range(count)), "n_options": [6] * count, "column": [1, 2][:count]}
    return hidden, logits, meta


def batch(review):
    return [review({"用户原话": text, "房间": "测试", "点名对象": {}}) for text in ("全部灯打开", "都关上")]


def test_hook_returns_private_copy_and_never_changes_logits(components):
    _, f, review = components
    head = Head()
    h, logits, meta = layout()
    saved = h.detach().clone()
    with f.observe(head, batch(review), reviews_only=True) as seen:
        assert head(h, logits, meta) is logits
    assert len(seen) == 1 and not seen[0].requires_grad
    torch.testing.assert_close(seen[0], saved[[0, 1], [1, 2]])
    torch.testing.assert_close(h, saved)
    seen[0].zero_()
    torch.testing.assert_close(h, saved)
    assert head(h, logits, meta) is logits and not head._forward_pre_hooks


def test_native_batch_reads_only_the_last_question(components):
    _, f, review = components
    head = Head()
    h, logits, meta = layout()
    rows = batch(review)
    rows[0]["question"]["options"] = ["a", "b"]
    meta["n_options"][0] = 2
    with f.observe(head, rows) as seen:
        head(h, logits, meta)
    torch.testing.assert_close(seen[0], h.detach()[1, 2:3])
    with pytest.raises(ValueError, match="invalid_review_feature"), f.observe(head, rows, reviews_only=True):
        pass


@pytest.mark.parametrize("mode", ["empty", "twice", "nan", "reordered", "count", "throw"])
def test_capture_is_removed_on_failed_batch(components, mode):
    _, f, review = components
    head = Head()
    h, logits, meta = layout()
    with pytest.raises(ValueError), f.observe(head, batch(review)):
        if mode == "nan":
            h = torch.full_like(h, float("nan"))
        if mode == "reordered":
            meta["record_index"].reverse()
        if mode == "count":
            meta["n_options"][1] = 4
        if mode == "throw":
            raise ValueError("engine failure")
        if mode != "empty":
            head(h, logits, meta)
        if mode == "twice":
            head(h, logits, meta)
    assert not head._forward_pre_hooks


def test_ridge_matches_independent_primal_and_scores_are_row_local(components):
    model, _, _ = components
    x = torch.tensor([[1, 2, 3], [4, 4, 6], [7, 5, 9], [1, 7, 1], [3, 3, 4]], dtype=torch.float64)
    labels = [1, 0, 1, 1, 0]
    trained = model.fit(x, labels, contract=KEY)
    unit = torch.nn.functional.normalize(x - x.mean(0), dim=1)
    design = torch.cat((unit, torch.ones((5, 1), dtype=torch.float64)), dim=1)
    penalty = torch.diag(torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=torch.float64))
    truth = torch.tensor(labels, dtype=torch.float64) * 2 - 1
    solution = torch.linalg.solve(design.T @ design + penalty, design.T @ truth)
    torch.testing.assert_close(trained.weight, solution[:-1])
    assert trained.intercept == pytest.approx(solution[-1].item())
    assert trained.margins(x, KEY) == pytest.approx((design @ solution).tolist())
    assert trained.margins(x[1:2], KEY) == pytest.approx([trained.margins(x, KEY)[1]])
    with pytest.raises(ValueError, match="wrong_feature_contract"):
        trained.margins(x, "c" * 64)
    with pytest.raises(ValueError):
        trained.margins(x[:, :2], KEY)


@pytest.mark.parametrize("labels", [[1, 0], [1, True, 0], [0, 1, 2], [1, 1, 1], [0, 1, 0.0]])
def test_fit_rejects_bad_training_design(components, labels):
    model, _, _ = components
    with pytest.raises(ValueError, match="training_contract"):
        model.fit(torch.eye(3), labels, contract=KEY)


@pytest.mark.parametrize(
    "features",
    [
        torch.eye(3).long(),
        torch.tensor([1.0]),
        torch.ones(3, 5),
        torch.full((3, 4), float("inf")),
        torch.empty(3, 0),
    ],
)
def test_invalid_features_fail_closed(components, features):
    model, _, _ = components
    with pytest.raises(ValueError):
        model.fit(features, [1, 0, 1], contract=KEY)


def test_only_allowed_effect_is_withholding_the_whole_proposal(components):
    model, _, _ = components
    p = Decision("write", (("甲", "on"), ("乙", "off")), ("丙",))
    assert model.reviewed(p, -0.01) == model.reviewed(p, 0) == Decision("stop")
    assert model.reviewed(p, 1.0) is p
    for route in ("stop", "read", "inventory", "mentor"):
        other = Decision(route)
        assert model.reviewed(other, 1.0) is other
        assert model.reviewed(other, -1.0) is other
    for bad in (float("inf"), float("nan"), None, True):
        with pytest.raises(ValueError):
            model.reviewed(p, bad)


def test_checkpoint_round_trip(components, tmp_path):
    model, _, _ = components
    import home_base_readout_pack as pack

    model0 = model.fit(torch.eye(4), [0, 0, 1, 1], contract=KEY)
    path = tmp_path / "private.safetensors"
    payload = pack.serialize(model0)
    path.write_bytes(payload)
    digest = pack.sha(payload)
    restored = pack.restore(path, digest, KEY)
    rows = torch.arange(24).view(6, 4).float()
    assert model0.margins(rows, KEY) == restored.margins(rows, KEY)
    with pytest.raises(ValueError, match="wrong_feature_contract"):
        pack.restore(path, digest, "c" * 64)
    with pytest.raises(ValueError, match="wrong_readout_digest"):
        pack.restore(path, "f" * 64, KEY)
    with pytest.raises(ValueError, match="outside_git"):
        pack.restore(Path(__file__), digest, KEY)
    with pytest.raises(ValueError, match="unknown_readout"):
        pack.serialize(None)
    oversized = tmp_path / "oversized.safetensors"
    oversized.write_bytes(bytes(200001))
    with pytest.raises(ValueError, match="wrong_readout_digest"):
        pack.restore(oversized, pack.sha(oversized.read_bytes()), KEY)


@pytest.mark.parametrize(
    "defect",
    ["nonfinite", "dtype", "rank", "missing", "extra", "width", "empty", "oversized", "version", "metadata"],
)
def test_even_matching_digest_needs_the_correct_format(components, tmp_path, defect):
    import home_base_readout_pack as pack
    from safetensors.torch import save

    meta = {"contract": KEY, "version": pack.VERSION}
    tensors = {
        "center": torch.zeros(2, dtype=torch.float64),
        "weight": torch.ones(2, dtype=torch.float64),
        "intercept": torch.tensor(0.0, dtype=torch.float64),
    }
    if defect == "nonfinite":
        tensors["weight"][0] = float("nan")
    elif defect == "dtype":
        tensors["intercept"] = torch.tensor(1.0, dtype=torch.float32)
    elif defect == "rank":
        tensors["intercept"] = tensors["intercept"].reshape(1)
    elif defect == "missing":
        del tensors["weight"]
    elif defect == "extra":
        tensors["unknown"] = torch.zeros(1, dtype=torch.float64)
    elif defect == "width":
        tensors["weight"] = torch.ones(3, dtype=torch.float64)
    elif defect in ("empty", "oversized"):
        for name in ("center", "weight"):
            tensors[name] = torch.zeros(0 if defect == "empty" else pack.MAX_WIDTH + 1, dtype=torch.float64)
    elif defect == "version":
        meta["version"] = "incompatible"
    elif defect == "metadata":
        meta["fake"] = "field"
    path = tmp_path / "input.safetensors"
    blob = save(tensors, metadata=meta)
    path.write_bytes(blob)
    with pytest.raises(ValueError, match="wrong_feature_contract|invalid_checkpoint"):
        pack.restore(path, pack.sha(blob), KEY)


def test_checkpoint_changed_while_reading(components, tmp_path, monkeypatch):
    model, _, _ = components
    import home_base_readout_pack as pack

    path = tmp_path / "weights.safetensors"
    blob = pack.serialize(model.fit(torch.eye(2), [1, 0], contract=KEY))
    path.write_bytes(blob)
    reads = iter([blob, blob + b"modified"])
    monkeypatch.setattr(Path, "read_bytes", lambda self: next(reads))
    with pytest.raises(ValueError, match="readout_changed"):
        pack.restore(path, pack.sha(blob), KEY)


def _catalog_scores(room, text, answers):
    import hashlib
    import json

    import home_base_turn as turn

    batch = turn.questions(room, text)
    digest = hashlib.sha256(json.dumps(batch, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    votes = [[key, [float(k == key) for k in row["codes"]]] for key, row in zip(answers, batch, strict=True)]
    return {"h": digest, "votes": votes, "ms": 10}


@pytest.fixture
def contrast(components):
    import home_base_catalog_review as audit

    from ldm.home_base import Device, Room

    training = [(Room("另一个房间", (Device("挂灯", "lamp"),)), "关挂灯")]
    a = Room("测试间", (Device("台前灯", "lamp"),))
    b = Room(a.name, a.devices + (Device("台后灯", "lamp"),))
    text = "打开台前灯和台后灯"
    cases = [(a, text, Decision("stop")), (b, text, Decision("write", (("台前灯", "on"), ("台后灯", "on"))))]
    scores = [
        _catalog_scores(a, text, ("one", "on", "named_now")),
        _catalog_scores(b, text, ("pair", "on", "on", "named_now")),
    ]
    return audit, training, cases, scores


def test_catalog_pairs_require_both_catalogs_to_be_correct(contrast):
    audit, training, cases, scores = contrast
    out = audit.report(training, cases, scores, [-1, 1])
    assert out["baseline"]["missing_write"] == 1 and out["baseline"]["both"] == 0
    assert out["reviewed"]["missing_write"] == 0 and out["reviewed"]["both"] == 1
    stopped = audit.report(training, cases, scores, [-1, 0])["reviewed"]
    assert stopped["both"] == 0 and stopped["registered_lost"] == 1
    wrong = _catalog_scores(*cases[1][:2], ("pair", "on", "off", "named_now"))
    faulty = audit.report(training, cases, [scores[0], wrong], [-1, 1])["reviewed"]
    assert faulty["registered_wrong_write"] == 1 and faulty["both"] == 0


@pytest.mark.parametrize(
    "kind",
    [
        "text",
        "device",
        "room",
        "duplicate",
        "training",
        "missing",
        "alignment",
        "name",
        "catalog",
        "references",
        "label",
        "invalid_value",
    ],
)
def test_catalog_rejects_leaks_and_misalignment(contrast, kind):
    from ldm.home_base import Device, Room

    audit, training, cases, scores = contrast
    a, text, stop = cases[0]
    b, _, write = cases[1]
    if kind == "text":
        training.append((training[0][0], text + "！"))
    elif kind == "device":
        training.append((Room("其他", b.devices[1:]), "另一个请求"))
    elif kind == "room":
        training.append((Room(b.name, (Device("吊灯", "lamp"),)), "另一个请求"))
    elif kind == "duplicate":
        cases *= 2
        scores *= 2
    elif kind == "training":
        training *= 2
    elif kind == "missing":
        scores.pop()
    elif kind == "alignment":
        scores.reverse()
    elif kind == "name":
        cases[0] = (a, text + "!", stop)
    elif kind == "catalog":
        cases[0] = (Room(a.name, (Device("另一个灯", "lamp"),)), text, stop)
    elif kind == "references":
        cases[1] = (Room(a.name, a.devices + (Device("另一个灯", "lamp"),)), text, write)
    elif kind == "label":
        cases[1] = (b, text, Decision("write", write.steps[:1]))
    elif kind == "invalid_value":
        cases[1] = (b, text, Decision("write", (("台前灯", "on"), ("台后灯", "open:1"))))
    with pytest.raises(ValueError):
        audit.report(training, cases, scores, [1] * len(cases))


def test_check_both_omissions_before_counting_a_triple(contrast):
    from ldm.home_base import Room

    audit, training, cases, scores = contrast
    room, t, _ = cases[1]
    second = Room(room.name, room.devices[1:])
    negative = (second, t, Decision("stop"))
    first = _catalog_scores(second, t, ("one", "on", "named_now"))

    def run(rows, values):
        return audit.report(training, rows, [first] + scores, values, design="triple")

    result = run([negative] + cases, [0, -1, 1])
    assert result["reviewed"]["all_three"] == 1 and result["reviewed"]["triples"] == 1
    assert result["baseline"]["missing_write"] == 2 and result["baseline"]["all_three"] == 0
    partial = run([negative] + cases, [1, -1, 1])["reviewed"]
    assert (
        partial["all_three"] == 0
        and partial["missing_first_write"] == 1
        and partial["missing_second_write"] == 0
    )
    with pytest.raises(ValueError, match="omission_order"):
        run([cases[0]] + cases, [0, 0, 1])
    with pytest.raises(ValueError, match="omission_order"):
        run([cases[0], negative, cases[1]], [0, 0, 1])


def test_same_reference_controls_check_both_sides(contrast):
    audit, training, cases, scores = contrast
    room, t, write = cases[1]
    other = t + "并打开别的设备"
    wrong = _catalog_scores(room, other, ("pair", "on", "on", "named_now"))

    def run(first, last=cases[1], fit=None):
        return audit.report(
            fit or training, [first, last], [wrong, scores[1]], [-1, 1], design="same_references"
        )

    negative = (room, other, Decision("stop"))
    good = run(negative)
    assert good["baseline"]["missing_write"] == 1 and good["reviewed"]["both"] == 1
    with pytest.raises(ValueError, match="overlapping_split"):
        run(negative, fit=training + [(training[0][0], other + "!")])
    for bad in (
        cases[0],
        (room, t, Decision("stop")),
        (room, "台后灯与台前灯打开", Decision("stop")),
        (room, other, write),
    ):
        with pytest.raises(ValueError, match="reference_control"):
            run(bad)
    for op in ("preserve", "status", "stop", "unknown"):
        with pytest.raises(ValueError, match="invalid_pair_plan"):
            run(negative, (room, t, Decision("write", (("台前灯", op), ("台后灯", "on")))))
    with pytest.raises(ValueError, match="unknown_design"):
        audit.report(training, cases, scores, [-1, 1], design="bad")
