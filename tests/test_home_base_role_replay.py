"""Exercise two-endpoint attribution and the private offline role comparison."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import save

from ldm import home_base as h
from ldm.home_base_scope import target_conflict

A = h.Device("按键1", "panel", (1, 2, 3))
B = h.Device("按键10", "relay", (1, 2))
ROOM = h.Room("屋", (B, A))
PLAN = h.Decision("write", ((A.name, "open:2"), (B.name, "close:1")))
TEXT = "断开按键1的第2路，闭合按键10第一路"
LIGHT = h.Decision("write", ((A.name, "backlight_on"), (B.name, "close:1")))
REG = ("屋", "展间")


def reason(text=TEXT, plan=PLAN):
    return target_conflict(ROOM, text, plan, REG, paired_channels=True)


@pytest.mark.parametrize(
    "text",
    [
        TEXT,
        "断开按键1的第２路，闭合按键10第一路",
        "按键10通道一闭合、按键1的二号触点断开",
        "按键1第2个触点断开并把按键10通道 1 闭合",
    ],
)
def test_direct_address_matches_each_channel_by_name(text):
    assert target_conflict(ROOM, text, PLAN, REG) == "channel_conflict"
    assert reason(text) is None
    assert reason(text, h.Decision("write", tuple(reversed(PLAN.steps)))) is None
    wrong = h.Decision("write", ((A.name, "open:1"), (B.name, "close:2")))
    assert reason(text, wrong) == "channel_conflict"


@pytest.mark.parametrize(
    "text",
    [
        "断开按键1，闭合按键10的第2路和第1路",
        "断开按键1通道2并闭合按键10通道1/2",
        "断开按键1第2路，闭合按键10通道1.5",
        "断开按键1的第2路，闭合按键10第一路和2",
        "断开按键1的第2与1路，闭合按键10第一路",
        "断开按键1的第2路，闭合按键10第3路",
        "断开按键1的第2路，闭合按键10第-1路",
        "第2路断开按键1，闭合按键10第一路",
        "断开按键1的第2路，闭合按键10第一路，再提按键1",
        "按键1第2路按键10第1路",
        "断开按键1的第2路，闭合按键10第一路、第二路",
        "按键1和按键10的第1路",
        "断开按键1的第2路，按键10背光保持",
        "断开按键1的第2路，闭合按键10的第一路及背光",
    ],
)
def test_no_unqualified_repeated_or_extra_selector(text):
    assert reason(text) == "channel_conflict"


def test_preservation_is_explicit_and_cannot_supply_other_endpoint_number():
    t = "打开按键1的背光，同时闭合按键10第一路"
    assert reason(t, LIGHT) is None
    right = h.Decision("write", LIGHT.steps[:1], (B.name,))
    assert reason(t + "，但第二项撤销", right) is None
    assert reason(t, h.Decision("write", LIGHT.steps[:1])) == "channel_conflict"
    assert reason(t, h.Decision("write", ((A.name, "close:1"),), (B.name,))) == "channel_conflict"
    assert reason("展间的" + t, LIGHT) == "room_conflict"
    assert (
        reason(TEXT, h.Decision("write", ((A.name, "open:2"), (B.name, "close:1")), (B.name,)))
        == "channel_conflict"
    )
    with pytest.raises(ValueError, match="channel_mode"):
        target_conflict(ROOM, TEXT, PLAN, REG, paired_channels=1)


def test_undeclared_channel_not_accepted_even_if_votes_agree():
    bad = h.Decision("write", ((A.name, "open:2"), (B.name, "close:3")))
    assert reason("按键1第二路断开，按键10第三路闭合", bad) == "channel_conflict"


@pytest.mark.parametrize("count", ["，两件", "，2项", "。第二件"])
def test_explicit_task_count_is_separate_from_contact_address(count):
    assert reason(TEXT + count + "都办") is None
    assert reason(TEXT + count + "都办，另外开第2路") == "channel_conflict"


@pytest.mark.parametrize("clause", ["，两次动作都需要", "；２ 次操作均需要", "。二次操作一并取消"])
def test_two_actions_in_a_separate_clause_do_not_add_a_channel(clause):
    # This only verifies addressing. The model still decides whether to cancel.
    assert reason(TEXT + clause) is None
    assert reason(TEXT + clause + "，还有第2路") == "channel_conflict"
    wrong = h.Decision("write", ((A.name, "open:2"), (B.name, "close:2")))
    assert reason(TEXT + clause, wrong) == "channel_conflict"


@pytest.mark.parametrize(
    "suffix",
    [
        "、2",
        "，第2路",
        "，2次",
        "，两次动作",
        "，两次操作间隔三秒",
        "，2/3",
        "，两路都需要",
        "，3次动作都需要",
    ],
)
def test_additional_channels_and_repeat_counts_are_not_task_counts(suffix):
    assert reason(TEXT + suffix) == "channel_conflict"


def test_every_channel_assignment_checked_in_both_mention_orders():
    for a in A.channels:
        for b in B.channels:
            names = [f"断开{A.name}第{a}路", f"闭合{B.name}第{b}路"]
            for text in ["，".join(names), "，".join(reversed(names))]:
                for first in A.channels:
                    for second in B.channels:
                        plan = h.Decision("write", ((A.name, f"open:{first}"), (B.name, f"close:{second}")))
                        assert (reason(text, plan) is None) == ((first, second) == (a, b))


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_role_replay

    return home_base_role_replay


def weights(m, path, *, mutation=None):
    chars = tuple(sorted("零一二三四五六七八九"))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(203)
        head = m.roles.RoleHead(chars).eval()
    state = head.state_dict()
    if mutation:
        mutation(state)
    meta = dict(design="c" * 64, version=m.numbers.VERSION, vocab=m.sha(m.encoded(chars)))
    raw = save(state, metadata=meta)
    path.write_bytes(raw)
    return head, dict(digest=m.sha(raw), design=meta["design"], chars=chars)


def test_weights_require_digest_design_and_complete_vocabulary(m, tmp_path):
    p = tmp_path / "scope.safetensors"
    head, opts = weights(m, p)
    restored = m.restore(p, **opts)
    assert not restored.training
    with pytest.raises(ValueError, match="receipt"):
        m.restore(p, revision=True, **opts)
    for k, t in restored.state_dict().items():
        assert torch.equal(t, head.state_dict()[k])
    for key, v in [
        ("design", "d" * 64),
        ("digest", "c" * 64),
        ("design", None),
        ("chars", opts["chars"][1:]),
    ]:
        with pytest.raises(ValueError):
            m.restore(p, **(opts | {key: v}))
    p.write_bytes(p.read_bytes() + b"!")
    with pytest.raises(ValueError, match="mismatch"):
        m.restore(p, **opts)


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.pop("embed.weight"),
        lambda s: s.update({"embed.weight": s["embed.weight"][:1]}),
        lambda s: s["embed.weight"].fill_(float("inf")),
        lambda s: s.update({"embed.weight": s["embed.weight"].double()}),
    ],
)
def test_wrong_or_nonfinite_weights_rejected(m, tmp_path, change):
    p = tmp_path / "scope.safetensors"
    _, opts = weights(m, p, mutation=change)
    with pytest.raises(ValueError, match="invalid_role"):
        m.restore(p, **opts)


def export(text=TEXT):
    return dict(
        room="屋",
        text=text,
        registered_rooms=list(REG),
        snapshot={
            "devices": [
                dict(
                    label=d.name, product_type=k, state={"channel_power": {str(n): False for n in d.channels}}
                )
                for d, k in [(B, 7), (A, 13)]
            ]
        },
    )


class Fixed:
    lookup = set("零一二三四五六七八九")

    def __init__(self, p):
        self.p = p

    def predict(self, rows):
        assert len(rows) == 1
        return [self.p]


def replay(m, choice, labels, detector=None, text=TEXT, qualified=True, revision=None):
    seen = []

    def score(rows):
        queries = m.turn.questions(ROOM, text)
        assert [(q["state"], q["question"]) for q in queries] == rows
        seen.append(rows)
        return [[float(x == y) for x in q["codes"]] for q, y in zip(queries, labels, strict=True)], 27

    result = m.replay(
        export(text), score, Fixed(choice), detector, paired_channels=qualified, revision=revision
    )
    assert len(seen) == 1 and result["executed"] is False
    assert all(not p["executed"] and p["mode"] == "advice" for p in result["plans"].values())
    return result["plans"]


def test_compare_no_rewrite_of_active_write_no_change_to_legacy(m):
    votes = ("pair", "open:2", "close:1", "named_now")
    p = replay(m, (0, 1, 0, 0), votes, qualified=False)
    assert p["original"]["abstained"] == "channel_conflict"
    p = replay(m, (0, 1, 0, 0), votes)
    assert p["original"] == p["recovery"]
    assert p["original"]["route"] == "write"
    assert p["combined"] == p["veto"] and p["combined"]["route"] == "stop"
    weak = replay(m, (0.05, 0.9, 0.05, 0), votes)
    assert weak["combined"] == weak["original"]


def test_only_9b_operation_survives_and_all_candidates_are_checked(m):
    votes = ("one", "open:2", "close:1", "named_now")
    p = replay(m, (0, 1, 0, 0), votes)
    assert p["original"]["route"] == "stop"
    assert p["combined"]["steps"] == [{"device": A.name, "operation": "open", "channel": 2}]
    assert p["combined"]["preserve"] == [B.name]
    wrong = replay(m, (0, 1, 0, 0), ("one", "open:1", "close:1", "named_now"))
    assert wrong["combined"]["abstained"] == "channel_conflict"
    extra = replay(m, (0, 1, 0, 0), votes, Fixed([(0, 1)]))
    assert extra["combined"]["abstained"] == "possible_unregistered_target"
    assert extra["combined"]["steps"] == extra["combined"]["preserve"] == []
    assert replay(m, (0, 1, 0, 0), votes, text="展间的" + TEXT)["combined"]["abstained"] == "room_conflict"


def test_no_query_or_hold_recovery(m):
    for vote in ("hold", "defer", "observe"):
        p = replay(m, None, ("one", "open:2", "close:1", vote))
        assert p["original"] == p["combined"] and p["combined"]["route"] != "write"


class Revision(Fixed):
    revision_only = True


@pytest.mark.parametrize(
    "confirmation,route",
    [
        ((0, 1, 0, 0), "write"),
        ((0, 0, 1, 0), "stop"),
        ((1, 0, 0, 0), "stop"),
        ((0, 0, 0, 1), "stop"),
        ((0.1, 0.9, 0, 0), "stop"),
    ],
)
def test_only_explicit_pair_agreement_can_change_abstention(m, confirmation, route):
    votes = ("one", "open:2", "close:1", "named_now")
    p = replay(m, (0, 1, 0, 0), votes, revision=Revision(confirmation))
    assert p["agreed_revision"]["route"] == route
    assert p["agreed_revision"] in (p["original"], p["recovery"])
    blocked = replay(m, (0, 1, 0, 0), votes, Fixed([(1, 3)]), revision=Revision(confirmation))
    assert blocked["agreed_revision"]["route"] == "stop"


def test_revision_cannot_replace_scope_or_change_an_original_write(m):
    pair = ("pair", "open:2", "close:1", "named_now")
    p = replay(m, (0, 1, 0, 0), pair, revision=Revision((0, 1, 0, 0)))
    assert p["agreed_revision"] == p["original"] and p["original"]["route"] == "write"
    assert p["guarded_revision"]["abstained"] == "possible_withdrawn_target"
    assert p["guarded_revision"]["steps"] == [] and p["guarded_revision"]["preserve"] == []
    assert p["guarded_revision"]["executed"] is False
    with pytest.raises(ValueError, match="revision_model"):
        replay(m, (0, 1, 0, 0), pair, revision=Fixed(None))
    with pytest.raises(ValueError, match="scope_model"):
        m.compare(ROOM, TEXT, None, Revision(None))


@pytest.mark.parametrize("second", [(0, 0, 1, 0), (1, 0, 0, 0), (0.1, 0.9, 0, 0), (0, 0, 0, 1)])
def test_revision_guard_needs_agreement_on_which_single_target_remains(m, second):
    pair = ("pair", "open:2", "close:1", "named_now")
    p = replay(m, (0, 1, 0, 0), pair, revision=Revision(second))
    assert p["guarded_revision"] == p["original"] and p["original"]["route"] == "write"


def test_other_singleton_is_withheld_and_never_replaced(m):
    votes = ("one", "open:2", "preserve", "named_now")
    p = replay(m, (0, 0, 1, 0), votes, revision=Revision((0, 0, 1, 0)))
    assert p["original"]["steps"][0]["device"] == A.name
    assert p["guarded_revision"]["abstained"] == "possible_withdrawn_target"
    assert not p["guarded_revision"]["steps"]
    same = replay(m, (0, 1, 0, 0), votes, revision=Revision(None))
    assert same["guarded_revision"] == same["original"]


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        export() | {"roles": [1]},
        export() | {"registered_rooms": []},
        export() | {"registered_scenes": None},
    ],
)
def test_invalid_room_export(m, bad):
    with pytest.raises(ValueError):
        m.replay(bad, None, None, None)
