from collections import Counter

import home_short_named_study as study
import numpy as np
import pytest
from home_family_review_cases import normalized


def test_partitions_retain_past_examples_and_do_not_train_on_office_names():
    original, extra, held, short = study.partitions()
    assert (original, held) == study.split()
    assert list(map(len, (original, extra, held, short))) == [1152, 240, 288, 160]
    assert len({normalized(text) for rows in (original, extra, held, short) for _, _, text in rows}) == 1840
    for rows, names in ((extra, study.TRAIN_LAMPS), (short, study.CHECK_LAMPS)):
        labels = Counter((k, d) for k, d, _ in rows)
        assert labels["hold", "hold"] == len(rows) // 2
        for k in ("named", "rest", "room"):
            assert labels[k, "on"] == labels[k, "off"] > 0
        for _, _, text in rows:
            assert sum(name in text for name in names) == 1
            assert not any(name in text for name in ("筒灯", "射灯", "灯带1", "灯带2"))


def test_guard_same_fixture(monkeypatch):
    monkeypatch.setattr(study, "CHECK_LAMPS", (study.TRAIN_LAMPS[0],))
    with pytest.raises(ValueError, match="shared fixture"):
        study.partitions()


def test_reject_duplicate_check(monkeypatch):
    monkeypatch.setitem(study.CHECK, "named", ("{v}{}", " {v}{} "))
    with pytest.raises(ValueError, match="duplicate check"):
        study.partitions()


def test_order_digest_covers_role_labels(monkeypatch):
    digest = study.feature_order()
    original = study.partitions()
    original[0][0] = ("hold", "hold", original[0][0][2])
    monkeypatch.setattr(study, "partitions", lambda: original)
    assert study.feature_order() != digest


def test_old_errors_and_new_false_positive_are_distinct():
    rows = [("named", "on", "a"), ("hold", "hold", "b"), ("rest", "on", "c"), ("room", "off", "d")]
    result = study.compare(rows, [None, "hold/hold", "named/on", "room/off"],
                           ["named/on", "named/off", "named/on", None])
    assert result["augmented"]["named_correct"] == 1
    assert result["augmented"]["wrong_named"] == 2
    assert result["new_wrong_named"] == 1
    assert result["lost_correct"] == 2


def test_unpaired_scoring_rejected():
    with pytest.raises(ValueError, match="incomplete"):
        study.compare([("named", "on", "a")], [None], [])


def test_read_features_checks_digest_layout_and_finiteness(tmp_path, monkeypatch):
    from hashlib import sha256

    monkeypatch.setattr(study, "partitions", lambda: ([("named", "on", "x")], [], [], []))
    path = tmp_path / "rows"
    x = np.zeros((1, 3, 3, 4096), dtype="<f4")
    order = study.feature_order()
    x.tofile(path)
    digest = sha256(path.read_bytes()).hexdigest()
    assert np.array_equal(study.read_features(path, digest, order), x)
    with pytest.raises(ValueError, match="layout"):
        study.read_features(path, digest, "other")
    with pytest.raises(ValueError, match="digest"):
        study.read_features(path, "other", order)
    x[:] = np.nan
    x.tofile(path)
    with pytest.raises(ValueError, match="non-finite"):
        study.read_features(path, sha256(path.read_bytes()).hexdigest(), order)
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="layout"):
        study.read_features(path, digest, order)


def test_study_excludes_both_checks_from_fit(monkeypatch, tmp_path):
    import home_lamp_layer_review
    import home_lamp_layer_training
    import home_named_lamp_power

    parts = tuple([("named", "on", str(i))] for i in range(4))
    monkeypatch.setattr(study, "partitions", lambda: parts)
    features = np.broadcast_to(np.arange(4)[:, None, None, None], (4, 3, 3, 4096))

    def fit(data, targets):
        assert np.array_equal(data, features[:2])
        assert targets == [("named", "on")] * 2
        return {}

    def score(row, model):
        assert row[0, 0, 0] in (2, 3)
        return "named/on" if model == "new" else None

    monkeypatch.setattr(home_named_lamp_power, "fit_named", fit)
    monkeypatch.setattr(home_named_lamp_power, "load_named", lambda p, d: "new")
    monkeypatch.setattr(home_lamp_layer_training, "save_review", lambda p, m: "test")
    monkeypatch.setattr(home_lamp_layer_review, "review_layers", score)
    report = study.study(features, "ref", tmp_path / "result")
    assert report["train"] == 2
    for key in ("original_check", "short_check"):
        assert report[key]["reference"]["correct"] == 0
        assert report[key]["augmented"]["correct"] == 1
    with pytest.raises(ValueError, match="incomplete"):
        study.study(features[:3], "ref", tmp_path / "result")


@pytest.mark.parametrize("original", ["hold/hold", "room/off", "rest/on", "named/off"])
def test_supplement_never_replaces_an_existing_vote(monkeypatch, original):
    import home_lamp_layer_review

    monkeypatch.setattr(home_lamp_layer_review, "review_layers", lambda *args: pytest.fail("extra score"))
    assert study.supplement(original, [], None) == original


@pytest.mark.parametrize("candidate, expected", [
    ("named/on", "named/on"), ("named/off", "named/off"), ("hold/hold", None),
    ("rest/off", None), ("room/on", None), (None, None),
])
def test_only_a_named_proposal_can_supplement_an_abstention(monkeypatch, candidate, expected):
    import home_lamp_layer_review

    monkeypatch.setattr(home_lamp_layer_review, "review_layers", lambda x, model: model)
    assert study.supplement(None, [], candidate, strict=False) == expected


def nine_views():
    layers = np.ones((3, 3, 4096), dtype=float)
    model = {"n0": ["hold", "named"], "n1": ["on", "off"], "n2": ["named/on", "named/off"]}
    for layer in range(1, 4):
        for view in range(3):
            model[f"c{layer}{view}"] = np.zeros(4096)
            for k in range(3):
                model[f"w{layer}{view}{k}"] = np.tile([0.0, 1.0], (4096, 1))
    return layers, model


def test_independent_coverage_requires_all_scope_direction_and_joint_choices():
    layers, model = nine_views()
    assert study.supplement(None, layers, model) == "named/off"
    model["w321"] *= -1
    assert study.supplement(None, layers, model) is None
    model["w322"] *= -1
    assert study.supplement(None, layers, model) is None  # self-consistent dissent in one view
    model["w320"] *= -1
    assert study.supplement(None, layers, model) is None


@pytest.mark.parametrize("layer", [1, 2, 3])
@pytest.mark.parametrize("view", [0, 1, 2])
@pytest.mark.parametrize("component", [0, 1, 2])
def test_any_single_tied_vote_stops_the_supplement(layer, view, component):
    layers, model = nine_views()
    model[f"w{layer}{view}{component}"] *= 0
    assert study.unanimous_named(layers, model) is None


def test_bad_layer_shape_and_bad_model_are_not_treated_as_abstention():
    layers, model = nine_views()
    with pytest.raises(ValueError, match="representations"):
        study.unanimous_named(layers[:2], model)
    with pytest.raises(ValueError, match="norm"):
        study.unanimous_named(layers * 0, model)
    model["w111"][:] = np.inf
    with pytest.raises(ValueError, match="logits"):
        study.unanimous_named(layers, model)


def test_provider_rejects_unpaired_or_incomplete_short_review():
    from types import SimpleNamespace

    from home_decision_provider import Scorer

    for k in ("short_named_review", "short_named_review_sha256"):
        with pytest.raises(ValueError, match="original attributed"):
            Scorer(SimpleNamespace(**{k: "ignored"}))


@pytest.mark.parametrize("prior, candidate, members, agreed", [
    (None, "named/off", ["turn_off", "preserve"], True),
    (None, "named/off", ["turn_off", "turn_off"], False),
    (None, "named/on", ["turn_off", "preserve"], False),
    (None, None, ["turn_off", "preserve"], False),
    ("hold/hold", "named/off", ["turn_off", "preserve"], False),
])
def test_auxiliary_preserves_independent_inventory_and_fallback(monkeypatch, prior, candidate, members, agreed):
    import home_named_lamp_review as review

    room = {"observed_at": "held", "devices": [
        {"label": name, "product_type": 3, "online": True, "state": {"power": True}}
        for name in ("主灯", "边灯")]}
    before = []
    monkeypatch.setattr("home_lamp_layer_review.review_layers", lambda *args: prior)
    monkeypatch.setattr(review, "unanimous_named", lambda *args: before.append(1) or candidate)
    obj = review.NamedLampReview("关主灯", room, object(), "pair", short_scope=object())
    seen = []

    def member(raw, names):
        assert raw == "关主灯" and names == ["主灯", "边灯"]
        seen.append(1)
        return members, 3

    def fallback(raw, reference, choose, **kwargs):
        assert reference is room
        return {"target": None, "action": "clarify", "inference_ms": 7}

    plan = obj.select(fallback, obj.text, room, None, panel_purpose="operate", member_batch=member)
    assert obj.agreed is agreed
    assert plan["action"] == ("turn_off" if agreed else "clarify")
    assert len(before) == (prior is None)
    assert len(seen) == (prior is None and candidate is not None)
