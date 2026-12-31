"""The scope contrast can select only reviewers, never supply an action."""

from copy import deepcopy

import pytest
import torch
from safetensors.torch import save
from test_home_base_goal_replay import _scored
from test_home_base_pair_review import contact as contact_fixture
from test_home_base_pair_review import pair as pair_fixture
from test_home_base_pair_review import prefer, trace

contact = contact_fixture
pair = pair_fixture


@pytest.fixture
def study(pair):
    import home_base_both_scope as both

    api, models, label, room, _ = pair
    opts = dict(models=models, preserved=object())

    def params(masks=(3, 3, 3)):
        original = (models["heads"]["scope"], *models["scope"][:2])
        result = []
        for index, (head, mask) in enumerate(zip(original, masks, strict=True)):
            net = prefer(deepcopy(head), mask)
            with torch.no_grad():
                net.choice[-1].bias[mask] += index
            raw = save(net.state_dict())
            result.append((raw, both.sha(raw)))
        return tuple(result)

    def vote(terms):
        return _scored(api.named.update.kit.room.replay, label, trace(api.audit, label, terms))

    return both, opts, params, label["record"], vote


def original(options):
    def select(record, trace):
        return options, (False, True, False)

    return select


@pytest.mark.parametrize("ops", [("on", "off"), ("off", "on"), ("on", "on"), ("off", "off")])
def test_only_scope_replaced_for_complete_votes(study, ops):
    both, opts, weights, doc, vote = study
    options = opts["models"]
    heads = options["heads"]
    parent = "a" * 64
    pin, select = both.bind(parent, original(opts), opts, weights())
    assert pin != parent and pin == both.bind(parent, original(opts), opts, weights())[0]
    assert pin != both.bind("b" * 64, original(opts), opts, weights())[0]
    receipt = vote(["pair", *ops, "named_now"])
    prior = deepcopy((doc, receipt))
    result, arms = select(doc, receipt)
    assert arms == (False, True, False, True)
    assert (doc, receipt) == prior
    updated = result["models"]
    assert updated is not options and updated["heads"] is not heads
    for name, m in heads.items():
        assert (m is updated["heads"][name]) == (name != "scope")
    assert result["preserved"] is opts["preserved"]
    assert all(updated[key] is options[key] for key in options if key not in ("heads", "scope"))
    assert tuple(a is b for a, b in zip(updated["scope"], options["scope"], strict=True)) == (
        False,
        False,
        True,
    )
    # A following singleton must retain its unmodified original selection.
    later, flags = select(doc, vote(["one", "off", "preserve", "named_now"]))
    assert later is opts and flags[-1] is False
    assert opts["models"]["heads"] is heads


@pytest.mark.parametrize(
    "codes",
    [
        ["one", "on", "off", "named_now"],
        ["pair", "on", "preserve", "named_now"],
        ["pair", "off", "off", "hold"],
        ["pair", "off", "off", "defer"],
        ["stop", "on", "on", "named_now"],
    ],
)
def test_ineligible_draft_never_changes_reviewers(study, codes):
    both, opts, weights, doc, vote = study
    _, select = both.bind("b" * 64, original(opts), opts, weights())
    result, arms = select(doc, vote(codes))
    assert result is opts and not arms[-1]


@pytest.mark.parametrize("member", range(3))
@pytest.mark.parametrize("code", [0, 1, 2, None])
def test_one_dissent_or_unknown_keeps_original(study, member, code, monkeypatch):
    both, opts, weights, doc, vote = study
    mask = [3] * 3
    if code is None:
        calls = iter([3] * member + [None])
        monkeypatch.setattr(both.pair, "_role", lambda *a: next(calls))
    else:
        mask[member] = code
    _, select = both.bind("c" * 64, original(opts), opts, weights(mask))
    result, arms = select(doc, vote(["pair", "on", "on", "named_now"]))
    assert result is opts and arms[-1] is False


def test_corrupt_receipt_and_checkpoints(study):
    both, opts, weights, doc, vote = study
    params = weights()
    original_select = original(opts)
    for broken in [params[:2], ((params[0][0] + b"!", params[0][1]), *params[1:])]:
        with pytest.raises(ValueError):
            both.bind("a" * 64, original_select, opts, broken)
    _, select = both.bind("a" * 64, original_select, opts, params)
    packet = vote(["pair", "on", "on", "named_now"])
    packet["h"] = "a" * 64
    with pytest.raises(ValueError, match="mismatched_score_receipt"):
        select(doc, packet)


def test_numeric_and_repeated_mentions_stay_outside_scope_experiment(study):
    both, opts, weights, doc, vote = study
    _, select = both.bind("d" * 64, original(opts), opts, weights())
    room = both.pair.audit.coverage._input(doc)
    name = both.pair.home._reference_spans(room.devices, doc["text"])[0][2].name
    for suffix in [name, "调到56%", "改成3000K"]:
        result, arms = select(dict(doc, text=doc["text"] + suffix), {})
        assert result is opts and arms[-1] is False
