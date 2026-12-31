"""Private-room lamp set projection never contacts a gateway."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldm.home_base import Decision
from ldm.home_base_yeelight import _step


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_lamp_sets

    return home_base_lamp_sets


def record(text="关闭所有灯带", names=("灯带1", "筒灯", "灯带2", "射灯")):
    return dict(
        room="走廊",
        registered_rooms=["走廊", "阳台"],
        text=text,
        snapshot=dict(
            devices=[
                dict(product_type=3, label="色温灯" + str(i), display_name=n, state={})
                for i, n in enumerate(names, 1)
            ]
        ),
    )


def fake(mod, steps=(("灯带", "off"),), keep=(), choice="one", route="write"):
    def submit(x):
        c = mod.audit.coverage
        receipt = dict(
            trial=c.PREVIEW_VERSION,
            record=c.sha(c.encoded(x)),
            explicit_preserve=list(keep),
            withdrawn=[],
            plan=dict(
                mode="advice",
                executed=False,
                schema=c.turn.VERSION,
                request_binding=c.turn.binding(c._input(x), x["text"]),
                route=route,
                steps=[_step(*s) for s in steps],
                preserve=list(keep),
                inference_ms=10,
            ),
        )
        return SimpleNamespace(receipt=receipt, binding="test", trace=dict(votes=[[choice, []]]))

    return submit


def yes(batch):
    assert len(batch) == 1
    return [[0.9, 0.1]], 5


def never(*args):
    pytest.fail("unexpected model call")


@pytest.mark.parametrize(
    "phrase", ["开灯带1", "开灯带2，灯带1别动", "关闭全部灯", "开筒灯", "查射灯", "关闭灯带10"]
)
def test_keep_named_requests_unchanged(mod, phrase):
    names = tuple("灯带" + str(i) for i in range(1, 11)) + ("筒灯", "射灯")
    assert mod.review(record(phrase, names), never, never) is None


@pytest.mark.parametrize(
    "text",
    [
        "开灯带3",
        "灯带10打开",
        "停一下灯带 2",
        "打开灯带二",
        "打开灯带#3",
        "打开灯带０",
        "打开灯带-1",
        "打开一盏灯带",
        "开第2盏灯带",
        "开其中三条灯带",
        "开灯带但别开灯带1",
        "开灯带，再关掉灯带",
    ],
)
def test_no_alias_widening(mod, text):
    assert mod.review(record(text), never, never).decision == Decision("stop")


@pytest.mark.parametrize("tail", [("灯带3", "灯带5"), ("灯带",), ("灯带01",), ("灯带甲",), ("灯带１",)])
def test_incomplete_or_ambiguous(mod, tail):
    assert mod.review(record(names=("灯带1", "灯带2") + tail), never, never).decision == Decision("stop")


def test_original_words_and_members_are_bound(mod):
    assert mod.project(record("打开每一盏灯带"))[0].members == ("灯带1", "灯带2")
    r = record()
    before = deepcopy(r)

    def scope(rows):
        ctx, q = rows[0]
        assert ctx == {
            "房间": "走廊",
            "用户原话": r["text"],
            "点名对象": {"灯带": "灯组"},
            "组内登记名称": ["灯带1", "灯带2"],
        }
        return yes(rows)

    a = mod.review(r, fake(mod), scope)
    assert a.decision == Decision("write", (("灯带1", "off"), ("灯带2", "off")))
    assert before == r and a == mod.review(r, fake(mod), scope)
    r["snapshot"]["devices"][0]["state"]["power"] = True
    assert a.binding != mod.review(r, fake(mod), scope).binding
    r = record(names=("灯带3", "灯带1", "灯带2"))
    b = mod.review(r, fake(mod), yes)
    assert b.binding != a.binding and len(b.decision.steps) == 3


def test_shared_ending_requires_the_same_scope_review(mod):
    source = record(names=("顶棚灯带", "阅读灯", "墙边灯带", "台灯"))
    original = deepcopy(source)
    assert mod.review(source, never, never) is None
    family, logical = mod.project(source, shared_endings=True)
    assert family.alias == "灯带" and set(family.members) == {"顶棚灯带", "墙边灯带"}
    assert logical["text"] == source["text"]
    result = mod.review(source, fake(mod), yes, shared_endings=True)
    assert result.decision == Decision("write", tuple((n, "off") for n in family.members))
    veto = mod.review(source, fake(mod), lambda q: ([[0.2, 0.8]], 3), shared_endings=True)
    assert veto.decision == Decision("stop") and source == original


@pytest.mark.parametrize("phrase", ["打开顶棚灯带", "查一下墙边灯带", "关闭所有灯", "打开阅读灯"])
def test_shared_ending_never_masks_an_exact_name_or_single_character(mod, phrase):
    source = record(phrase, ("顶棚灯带", "阅读灯", "墙边灯带", "台灯"))
    assert mod.review(source, never, never, shared_endings=True) is None


@pytest.mark.parametrize(
    "phrase,rest",
    [
        ("开一条灯带", ()),
        ("开所有灯带，但不要开顶棚灯带", ()),
        ("开所有灯带", ("灯带1", "灯带2")),
        ("开所有灯带", ("灯带",)),
        ("关灯带3", ()),
        ("关闭所有灯带", ("灯带控制灯",)),
    ],
)
def test_ambiguous_ending_cannot_fall_back_to_whole_room(mod, phrase, rest):
    source = record(phrase, ("顶棚灯带", "墙边灯带", "主灯", *rest))
    assert mod.review(source, never, never, shared_endings=True).decision == Decision("stop")


def test_longer_ending_selects_only_matching_candidates(mod):
    names = ("北走廊灯带", "南走廊灯带", "书柜灯带", "主灯")
    for order in (names, names[::-1]):
        family, _ = mod.project(record("打开所有走廊灯带", order), shared_endings=True)
        assert family.alias == "走廊灯带" and set(family.members) == set(names[:2])
        larger, _ = mod.project(record("打开所有灯带", order), shared_endings=True)
        assert larger.alias == "灯带" and set(larger.members) == set(names[:3])


@pytest.mark.parametrize("namespace", ["registered_rooms", "registered_scenes"])
def test_shared_ending_must_not_collide_with_other_site_names(mod, namespace):
    source = record(names=("顶棚灯带", "墙边灯带", "主灯"))
    source.setdefault(namespace, []).append("灯带展区")
    assert mod.review(source, never, never, shared_endings=True).decision == Decision("stop")


def test_scope_veto_drops_whole_plan(mod):
    x = record("关掉靠窗的灯带，顺便打开筒灯")
    submit = fake(mod, (("灯带", "off"), ("筒灯", "on")), choice="pair")
    for probs in [[0.5, 0.5], [0.1, 0.9]]:
        assert mod.review(x, submit, lambda q: ([probs], 1)).decision == Decision("stop")
    assert mod.review(x, fake(mod), never).decision == Decision("stop")
    assert mod.review(record(), fake(mod, choice="all_off"), never).decision == Decision("stop")
    assert mod.review(record("关掉阳台所有灯带"), fake(mod), yes).decision == Decision("stop")


def test_except_and_preserve(mod):
    keep = mod.review(record("关掉所有灯带，筒灯别动"), fake(mod, keep=("筒灯",)), yes)
    assert keep.decision.preserve == ("筒灯",) and len(keep.decision.steps) == 2
    steps = (("筒灯", "on"), ("射灯", "on"))
    request = record("灯带不动，其他灯都打开")

    def both(questions):
        assert len(questions) == 3
        assert questions[1][0] == questions[2][0] == questions[0][0]
        assert questions[1][0]["组内登记名称"] == ["灯带1", "灯带2"]
        assert "组外灯具" not in questions[1][0]
        return [[0.9, 0.1], [0.9, 0.1], [0.1, 0.9]], 7

    for subset in (steps, steps[:1]):
        v = mod.review(request, fake(mod, subset, ("灯带",), "others/on"), both)
        assert v.decision == (
            Decision("write", tuple(sorted(steps)), ("灯带1", "灯带2"))
            if len(subset) == 2
            else Decision("stop")
        )


@pytest.mark.parametrize(
    "votes",
    [
        [[0.8, 0.2], [0.9, 0.1], [0.9, 0.1]],
        [[0.8, 0.2], [0.9, 0.1], [0.5, 0.5]],
        [[0.8, 0.2], [0.1, 0.9], [0.1, 0.9]],
        [[0.2, 0.8], [0.9, 0.1], [0.1, 0.9]],
    ],
)
def test_keeping_a_member_does_not_request_unrelated_lamps(mod, votes):
    r = record("打开所有灯带，靠窗的那盏别动")
    wrong = fake(mod, (("筒灯", "on"), ("射灯", "on")), ("灯带",), "others/on")
    result = mod.review(r, wrong, lambda qs: (votes, 3))
    assert result.decision == Decision("stop")
    with pytest.raises(ValueError, match="invalid_scope_result"):
        mod.review(r, wrong, lambda qs: ([[0.8, 0.2]], 3))


def test_read_and_quantity(mod):
    x = record("查一下这两盏灯带")
    assert mod.review(
        x, fake(mod, (("灯带", "status"),), choice="read", route="read"), yes
    ).decision == Decision("read", (("灯带1", "status"), ("灯带2", "status")))
    x = record("把灯带亮度都调成60%")
    assert mod.review(x, fake(mod, (("灯带", "brightness:60"),)), yes).decision.steps == (
        ("灯带1", "brightness:60"),
        ("灯带2", "brightness:60"),
    )
    with pytest.raises(ValueError):
        mod.review(x, fake(mod, (("灯带", "brightness:75"),)), yes)


def test_untrusted_scores_or_receipts(mod):
    for v in ([True, False], [float("nan"), 0], [0.8, 0.4], [1]):
        with pytest.raises(ValueError, match="scope_scores"):
            mod.review(record(), fake(mod), lambda q: ([v], 1))
    stale = fake(mod)(mod.project(record("打开所有灯带"))[1])
    with pytest.raises(ValueError, match="mismatched_receipt"):
        mod.review(record(), lambda x: stale, yes)
    stale.receipt["plan"]["executed"] = True
    with pytest.raises(ValueError, match="advice_required"):
        mod.review(record(), lambda x: stale, never)
