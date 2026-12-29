"""Tests use invented rooms, simulated score traces and a CPU-only scope model."""

from dataclasses import replace
from pathlib import Path

import pytest

from ldm.home_base import Decision, Device, Room

ROOM = Room("试验室", (Device("壁灯", "lamp"), Device("侧帘", "curtain"), Device("吊灯", "lamp")))
FIRST = Decision("write", (("侧帘", "position:35"),), ("壁灯",))
SECOND = Decision("write", (("壁灯", "brightness:70"),), ("侧帘",))
BOTH = Decision("write", FIRST.steps + SECOND.steps)
CODES = [
    ["stop", "stop", "stop", "hold"],
    ["one", "position:35", "preserve", "named_now"],
    ["one", "preserve", "brightness:70", "named_now"],
    ["pair", "position:35", "brightness:70", "named_now"],
]


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_action_contrasts as study

    return study


@pytest.fixture
def group(module):
    return module.Quartet(
        ROOM,
        "侧帘开到35%，壁灯亮度调成70%。",
        ("只是示例", "仅第一项", "侧帘不动，照办第二项", "两件一起做"),
    )


def _make(group, module, choices):
    from home_base_score import score_batch

    out = []
    for text, bit in zip(group.texts(), choices, strict=True):
        batch = module.turn.questions(group.room, text)
        scores = [[float(c == k) for c in q["codes"]] for q, k in zip(batch, CODES[bit], strict=True)]
        out.append(score_batch(batch, lambda _: (scores, 1), turn_review=True))
    return out


def test_requires_all_four_endings_and_reports_partial_writes(module, group):
    a = _make(group, module, (0, 1, 2, 3))
    b = _make(group, module, (3, 2, 2, 2))
    record = (group, ("position:35", "brightness:70"), a, b)
    summary = module.audit([record])
    assert summary["reference"]["all_four"] == 1
    assert summary["candidate"]["all_four"] == 0
    assert summary["changes"]["lost_groups"] == 1
    assert summary["changes"]["new_write_errors"] == 3
    assert summary["candidate"]["partial_write"] == 1
    assert summary["candidate"]["changed_preserved"] == 1
    assert summary["candidate"]["second"] == 1
    assert summary["candidate"]["exact"] == 1
    assert "侧帘" not in repr(summary) + repr(group)
    for batch in (
        [],
        [record, record],
        [(*record[:3], b[:-1])],
        [(*record[:3], b[::-1])],
        [(group, ("position:70", "brightness:12"), a, b)],
    ):
        with pytest.raises(ValueError):
            module.audit(batch)


def test_postcheck_gets_only_one_validated_turn_and_no_other_endings(module, group):
    a = _make(group, module, (0, 1, 2, 3))
    seen = []

    def replay(room, text, trace):
        assert room == ROOM and trace["h"] in {item["h"] for item in a}
        seen.append(text)
        return Decision("stop")

    rows = [(group, ("position:35", "brightness:70"), a, a)]
    result = module.audit(rows, postcheck=replay)
    assert result["candidate"]["missed_action"] == 3
    assert result["candidate"]["neither"] == result["candidate"]["exact"] == 1
    assert result["candidate"]["wrong_write"] == 0
    assert seen == [s for text in group.texts() for s in (text, text)]
    with pytest.raises(ValueError):
        module.audit(rows, postcheck=lambda *_: None)


def test_distinct_stable_targets_required_and_encoded_overlap_rejected(module, group):
    assert len(module.prepare([group], excluded=[])[0]) == 4
    invalid = [
        replace(group, stem="只说侧帘"),
        replace(group, endings=("不动", "开吊灯", "第二", "全部")),
        replace(group, endings=("一样", "一样", "第二", "全部")),
        replace(group, endings=("不用", "1", "一", "全要")),
        replace(group, endings=("", "一个", "两个")),
    ]
    for g in invalid:
        with pytest.raises(ValueError):
            module.prepare([g], excluded=[])
    other = Room("别处", (Device("西灯", "lamp"), Device("东帘", "curtain")))
    holdout = group.texts()[0].replace("侧帘", "东帘").replace("壁灯", "西灯")
    with pytest.raises(ValueError, match="overlapping"):
        module.prepare([group], excluded=[(other, holdout)])
    with pytest.raises(ValueError, match="overlapping"):
        module.prepare([group, group], excluded=[])


class Scope:
    def __init__(self, values):
        self.values = values
        self.lookup = dict.fromkeys("零一二三四五六七八九", 1)
        self.calls = []

    def predict(self, rows):
        self.calls.append(rows)
        return [self.values]


def test_reviewer_only_withholds_whole_conflicts_never_changes_a_value(module, group):
    model = Scope((0.0, 1.0, 0.0, 0.0))
    text = group.texts()[1]
    assert module.review(ROOM, text, FIRST, model) is FIRST
    for wrong in (SECOND, BOTH):
        assert module.review(ROOM, text, wrong, model) == Decision("stop")
    # The controller must check values separately. This model checks only scope.
    assert len(model.calls) == 3 and all(len(c) == 1 for c in model.calls)
    assert all(c[0] == module.numbers.encode(ROOM, text) for c in model.calls)
    assert module.review(ROOM, text, FIRST, Scope((0.25,) * 4)) is FIRST
    assert module.review(ROOM, text, FIRST, Scope((0.0, 0.0, 0.9, 0.1))) is FIRST
    for kept in (Decision("stop"), Decision("mentor"), Decision("read"), Decision("inventory")):
        assert module.review(ROOM, text, kept, None) is kept
    assert module.review(ROOM, "开壁灯", Decision("write", (("壁灯", "on"),)), None).route == "write"
    other = Decision("write", (("吊灯", "off"),), ("壁灯", "侧帘"))
    assert module.review(ROOM, text, other, None) is other
    for invalid in (Decision("write"), replace(FIRST, preserve=()), replace(FIRST, steps=FIRST.steps * 2)):
        with pytest.raises(ValueError):
            module.review(ROOM, text, invalid, model)
    model.revision_only = True
    with pytest.raises(ValueError, match="general_scope"):
        module.review(ROOM, text, FIRST, model)


@pytest.mark.parametrize(
    "a,b,block",
    [
        ((1.0, 0, 0, 0), (0.7, 0.1, 0.1, 0.1), True),
        ((0.1, 0.1, 0.7, 0.1), (0, 0, 1.0, 0), True),
        ((0.7, 0.1, 0.1, 0.1), (0.7, 0.1, 0.1, 0.1), False),
        ((0.5, 0.5, 0, 0), (1.0, 0, 0, 0), False),
        ((0, 0, 1.0, 0), (0, 0, 0, 1.0), False),
        ((0, 1.0, 0, 0), (0, 1.0, 0, 0), False),
    ],
)
def test_joint_veto_needs_agreement_not_just_two_objections(module, group, a, b, block):
    for left, right in ((a, b), (b, a)):
        outcome = module.review(ROOM, group.texts()[1], FIRST, Scope(left), second=Scope(right))
        assert outcome == (Decision("stop") if block else FIRST)


def test_distinct_general_scope_models_and_valid_scores_required(module, group):
    a = Scope((1.0, 0, 0, 0))
    b = Scope((1.0, 0, 0, 0))
    b.revision_only = True
    for invalid in (a, b, Scope((0.5, 0.5, 0.5, 0.5))):
        with pytest.raises(ValueError):
            module.review(ROOM, group.texts()[1], FIRST, a, second=invalid)


def test_paired_fit_is_bounded_and_reproducible(module, group):
    torch = module.torch
    n = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        rng = torch.get_rng_state()
        kwargs = dict(excluded=[], steps=2, seed=53, size=8, seconds=20)
        net, chars = module.fit([group], **kwargs)
        copy, vocabulary = module.fit([group], **kwargs)
        assert torch.equal(rng, torch.get_rng_state())
        assert not net.training and vocabulary == chars
        assert all(torch.equal(v, copy.state_dict()[k]) for k, v in net.state_dict().items())
        for opts in (dict(size=6), dict(size=0), dict(seed=True), dict(steps=1201), dict(seconds=0)):
            with pytest.raises(ValueError, match="invalid_training_limits"):
                module.fit([group], **(kwargs | opts))
    finally:
        torch.set_num_threads(n)


def test_offline_chain_checks_binding_and_clears_entire_plan(module, monkeypatch):
    from copy import deepcopy

    import home_base_contrast_preview as chain

    digits = tuple(sorted("零一二三四五六七八九"))
    a, b = [module.roles.RoleHead(digits).eval() for _ in range(2)]
    record = dict(
        room="试验室",
        text="侧帘开到35%，壁灯亮度调成70%。",
        registered_rooms=["试验室"],
        snapshot={
            "devices": [
                {"label": "侧帘", "product_type": 6, "state": {}},
                {"label": "壁灯", "product_type": 3, "state": {}},
            ]
        },
    )
    room = chain.place.channel._input(record)
    prior = dict(
        trial=chain.place.VERSION,
        record=chain.sha(chain.encoded(record)),
        plan=dict(
            mode="advice",
            executed=False,
            request_binding=module.turn.binding(room, record["text"]),
            route="write",
            steps=[dict(device="壁灯", operation="brightness", value=70)],
            preserve=["侧帘"],
        ),
    )
    original = deepcopy(prior)
    seen = []

    def submit(source, *_):
        seen.append(source)
        return prior

    monkeypatch.setattr(chain.place, "submit", submit)
    for net in (a, b):
        monkeypatch.setattr(net, "predict", lambda rows: [(0, 0, 0, 1.0)] * len(rows))

    def make(x, y):
        return chain.build(None, None, None, None, matched=x, mixed=y)

    with pytest.raises(ValueError, match="repeated"):
        make(a, deepcopy(a))
    with pytest.raises(ValueError, match="frozen"):
        make(deepcopy(a).train(), b)
    run = make(a, b)
    out = run(record)
    assert seen == [record] and prior == original
    assert out["scope_withheld"] and out["plan"]["abstained"] == "scope_disagreement"
    assert out["trial"] == chain.VERSION and out["plan"]["executed"] is False
    assert out["plan"]["route"] == "stop" and out["plan"]["steps"] == out["plan"]["preserve"] == []
    for key, value in (("request_binding", ""), ("executed", True), ("mode", "control")):
        prior["plan"] = original["plan"] | {key: value}
        with pytest.raises(ValueError, match="mismatched"):
            run(record)
    prior["plan"] = original["plan"]
    prior["record"] = "0" * 64
    with pytest.raises(ValueError, match="mismatched"):
        run(record)
