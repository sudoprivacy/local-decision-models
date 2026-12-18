from collections import Counter
from itertools import permutations

import pytest
from home_named_lamp_power import FIT, ROLES, TEST, bind_one, interpret, split

NAMES = ("展灯2", "展灯20", "吊灯", "工作灯")


def test_disjoint_fixture_families_and_balanced_directions():
    train, held = split()
    assert not set(FIT).intersection(TEST)
    assert (len(train), len(held)) == (1152, 288)
    for rows, names, others in [(train, FIT, TEST), (held, TEST, FIT)]:
        counts = Counter((s, d) for s, d, _ in rows)
        assert set(counts) == {(s, d) for s in ROLES for d in ("on", "off")} | {("hold", "hold")}
        for role in ROLES:
            assert counts[role, "on"] == counts[role, "off"]
        for _, _, text in rows:
            assert sum(name in text for name in names) == 1
            assert not any(name in text for name in others)


def test_reject_existing_replay_as_training_data():
    training, _ = split()
    with pytest.raises(ValueError):
        split([("new", "off", "  " + training[1][2])])


@pytest.mark.parametrize("raw", ["展灯 ２", "展灯2还有展灯2", "展 灯2号"])
def test_binding_is_only_catalog_identity(raw):
    assert bind_one(raw, NAMES) == 0
    assert bind_one("展灯20", NAMES) == 1


@pytest.mark.parametrize("text", ["找不到", "展灯22", "展灯２跟吊灯", "展灯2和展灯20"])
def test_skip_missing_or_compound_reference_even_with_vote(text):
    assert interpret(text, NAMES, "named/on") is None


@pytest.mark.parametrize("bad", [[], ["吊灯"], ["灯1", "灯 １"], ["灯1", "  "]])
def test_invalid_inventory(bad):
    with pytest.raises(ValueError):
        bind_one("灯1", bad)


@pytest.mark.parametrize("vote, expected", [
    ("named/on", {"展灯2"}), ("rest/off", {"展灯20", "吊灯", "工作灯"}), ("room/on", set(NAMES)),
])
def test_permuting_catalog_does_not_change_targets(vote, expected):
    for catalog in permutations(NAMES):
        op, indices = interpret("展灯２", catalog, vote)
        assert op == vote.split("/")[1]
        assert {catalog[i] for i in indices} == expected


def test_abstentions_and_incompatible_votes():
    assert interpret("展灯2", NAMES, None) is None
    assert interpret("展灯2", NAMES, "hold/hold") is None
    with pytest.raises(ValueError):
        interpret("展灯2", NAMES, "only/on")
    with pytest.raises(ValueError):
        interpret("展灯2", NAMES, "named/dim")


def test_named_readout_cannot_be_confused_with_a_series_readout(tmp_path):
    from itertools import product

    import numpy as np
    from home_lamp_layer_review import load_review, review_layers
    from home_lamp_layer_training import fit_review, save_review
    from home_named_lamp_power import fit_named, load_named

    def classes(roles):
        return [*product(roles, ("on", "off")), ("hold", "hold")]

    samples = np.broadcast_to(np.eye(7, 4096)[:, None, None, :], (7, 3, 3, 4096))
    named, series = tmp_path / "named.npz", tmp_path / "series.npz"
    named_digest = save_review(named, fit_named(samples, classes(ROLES)))
    series_digest = save_review(series, fit_review(samples, classes(("all", "except", "only"))))
    model = load_named(named, named_digest)
    assert [review_layers(x, model) for x in samples] == [f"{s}/{d}" for s, d in classes(ROLES)]
    with pytest.raises(ValueError, match="class order"):
        load_review(named, named_digest)
    with pytest.raises(ValueError, match="class order"):
        load_named(series, series_digest)
    with pytest.raises(ValueError, match="scope readout"):
        load_named(series, named_digest)
