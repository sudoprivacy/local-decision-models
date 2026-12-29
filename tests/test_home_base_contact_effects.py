from pathlib import Path

import pytest

from ldm.home_base import Decision
from ldm.home_base_yeelight import from_snapshot


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_contact_effects as trial

    room = from_snapshot(
        "机房",
        dict(
            devices=[
                dict(label=name, product_type=kind, state=dict(channel_power={"1": False, "2": True}))
                for name, kind in (("南面板", 13), ("北继电器", 7))
            ]
        ),
    )
    head = trial.effects.EffectsHead(tuple(sorted("零一二三四五六七八九"))).eval()
    return trial, room, head


TEXT = "北继电器第1路断开，南面板第1路接通，只做后面说的那个"
KEEP = ("北继电器",)
RIGHT = Decision("write", (("南面板", "close:1"),), KEEP)
WRONG = Decision("write", (("南面板", "open:1"),), KEEP)


def vote(module, reviewer, monkeypatch, ops):
    power = module.effects.power
    idx = power.PAIRS.index(ops) if ops else power.OTHER
    scores = tuple(
        tuple(float(i == label) for i in range(count))
        for label, count in zip(
            module.effects.labels(idx), (power.COUNT, module.effects.EACH, module.effects.EACH), strict=True
        )
    )
    monkeypatch.setattr(reviewer, "predict", lambda rows: [scores])


@pytest.mark.parametrize("plan,expected", [(RIGHT, "agree"), (WRONG, "direction")])
def test_same_channel_number_different_contact_direction(trial, monkeypatch, plan, expected):
    m, room, head = trial
    vote(m, head, monkeypatch, ("preserve", "on"))
    got = m.inspect(room, TEXT, plan, head)
    assert got == expected
    for mode in ("strict", "veto", "direction"):
        assert m.withhold(plan, got, strategy=mode) == (RIGHT if expected == "agree" else Decision("stop"))


@pytest.mark.parametrize("ops,expected", [(("off", "preserve"), "scope"), (None, "other")])
def test_keep_scope_and_direction_separate(trial, monkeypatch, ops, expected):
    m, room, head = trial
    vote(m, head, monkeypatch, ops)
    reason = m.inspect(room, TEXT, RIGHT, head)
    assert reason == expected
    assert m.withhold(RIGHT, reason, strategy="direction") == RIGHT
    assert m.withhold(RIGHT, reason, strategy="veto") == Decision("stop")


def test_direction_check_never_adds_a_missing_action(trial):
    m, room, head = trial
    for plan in (Decision("stop"), Decision("mentor")):
        assert m.inspect(room, TEXT, plan, None) == "outside"
        assert m.withhold(plan, "outside", strategy="strict") == plan
        with pytest.raises(ValueError, match="unexpected_contact"):
            m.withhold(plan, "direction", strategy="direction")
    with pytest.raises(ValueError, match="invalid_contact_review"):
        m.withhold(RIGHT, "scope", strategy="missing")
    with pytest.raises(ValueError, match="inconsistent_contact_address"):
        m.inspect(room, TEXT, Decision("write", (("南面板", "close:2"),), KEEP), head)
    with pytest.raises(ValueError, match="expected_contact_reviewer"):
        m.inspect(room, TEXT, RIGHT, head.train())


def test_whole_device_preservation_keeps_existing_review(trial):
    m, room, _ = trial
    assert m.inspect(room, "北继电器不要调整，眼下我只需要接通南面板的第1路", RIGHT, None) == "outside"
    assert m.inspect(room, "北继电器背光别动，南面板第1路接通", RIGHT, None) == "outside"


def test_uncertain_does_not_count_as_conflicting_direction(trial, monkeypatch):
    m, room, head = trial
    probs = tuple(tuple([1 / n] * n) for n in (m.effects.power.COUNT, m.effects.EACH, m.effects.EACH))
    monkeypatch.setattr(head, "predict", lambda rows: [probs])
    reason = m.inspect(room, TEXT, RIGHT, head)
    assert reason == "uncertain"
    assert m.withhold(RIGHT, reason, strategy="strict") == Decision("stop")
    for mode in ("veto", "direction"):
        assert m.withhold(RIGHT, reason, strategy=mode) == RIGHT


def test_reversal_audit_perturbs_only_one_operation_at_a_time(trial, monkeypatch):
    m, room, head = trial
    vote(m, head, monkeypatch, ("off", "on"))
    plan = Decision("write", (("北继电器", "open:1"), ("南面板", "close:1")))
    sample = (room, "北继电器第1路断开，南面板第1路接通", plan)
    assert m.audit_reversals([sample], head) == dict(
        plans=1, false_veto=0, confirmed=1, injected=2, detected=2
    )
    with pytest.raises(ValueError, match="unique_contact"):
        m.audit_reversals([sample, sample], head)
    with pytest.raises(ValueError, match="empty_contact"):
        m.audit_reversals([], head)


@pytest.fixture
def panel(trial, monkeypatch):
    m, room, head = trial
    import home_base_contact_targets as targets

    chars = tuple(head.lookup)
    peer = m.effects.EffectsHead(chars).eval()
    vote(m, head, monkeypatch, ("preserve", "on"))
    vote(m, peer, monkeypatch, ("preserve", "on"))
    scope = tuple(m.effects.roles.RoleHead(chars).eval() for _ in range(3))
    for model in scope:
        monkeypatch.setattr(model, "predict", lambda rows: [(0.25,) * 4])
    swap = Decision("write", (("北继电器", "open:1"),), ("南面板",))
    return targets, room, (head, peer), scope, swap


def test_exclusive_target_audit_keeps_direction_errors_separate(panel):
    targets, room, heads, scope, swap = panel
    example = (room, TEXT, RIGHT, swap)
    result = targets.audit([example], heads, scope)
    assert result["pairs"] == 1
    for kind in ("any_swap", "both_swap", "unopposed"):
        assert result[kind + "_detected"] == 1
        assert result[kind + "_false_veto"] == 0
    compare = targets.build(heads, scope)
    assert not any(compare(room, TEXT, WRONG)[0].values())
    with pytest.raises(ValueError, match="opposite_target"):
        compare(room, TEXT, RIGHT, WRONG)
    with pytest.raises(ValueError, match="duplicate_target"):
        targets.audit([example, example], heads, scope)
    with pytest.raises(ValueError, match="empty_target"):
        targets.audit([], heads, scope)


def test_exclusive_target_audit_requires_independent_evidence(panel, monkeypatch):
    targets, room, heads, scope, swap = panel
    with pytest.raises(ValueError, match="duplicate_contact"):
        targets.build((heads[0], heads[0]), scope)
    with pytest.raises(ValueError, match="repeated_contrast"):
        targets.build(heads, scope[:1] * 3)
    compare = targets.build(heads, scope)
    with pytest.raises(ValueError, match="exclusive"):
        compare(room, TEXT, Decision("stop"))
    monkeypatch.setattr(scope[0], "predict", lambda rows: [(0.0, 1.0, 0.0, 0.0)])
    (result,) = compare(room, TEXT, swap)
    assert result == dict(any_swap=True, both_swap=True, unopposed=False)
    vote(targets.contacts, heads[0], monkeypatch, ("off", "preserve"))
    (result,) = compare(room, TEXT, RIGHT)
    assert result == dict(any_swap=True, both_swap=False, unopposed=False)
