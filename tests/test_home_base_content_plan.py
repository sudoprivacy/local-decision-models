from dataclasses import replace

import home_base_content_plan as planner
import pytest
import torch

from ldm import home_base as home

PARENT = "a" * 64
FRAME = planner.frames.identify
ROOM = home.Room(
    "甲间",
    (
        home.Device("甲灯", "lamp"),
        home.Device("侧帘", "curtain"),
        home.Device("探头", "sensor"),
        home.Device("面板", "panel", (1, 2)),
        home.Device("乙灯", "lamp"),
    ),
)
OTHER = home.Room("乙间", (home.Device("丙灯", "lamp"),))
TRAIN = tuple(
    planner.Example(FRAME(ROOM, t), g, (c,))
    for t, g, c in [
        ("开甲灯", "write", "on"),
        ("关甲灯", "write", "off"),
        ("他说开甲灯", "stop", "on"),
        ("明天关甲灯", "mentor", "off"),
    ]
)
HELD = (FRAME(OTHER, "请关丙灯"),)
CONFIG = dict(arm="described", parent=PARENT)
VEC = tuple((e.frame.binding, torch.eye(4)[i].repeat((3, 1))) for i, e in enumerate(TRAIN))


@pytest.fixture(scope="module")
def trained():
    n = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        key = planner.freeze(TRAIN, HELD, **CONFIG)
        yield planner.train(TRAIN, HELD, VEC, **CONFIG, contract=key), key
    finally:
        torch.set_num_threads(n)


def test_learn_actions_from_descriptions_without_authorizing_them(trained):
    model, key = trained
    assert planner._labels(TRAIN[2], "immediate") == ("stop", ("stop",))
    assert planner._labels(TRAIN[2], "described") == ("stop", ("on",))
    assert planner._labels(TRAIN[3], "described") == ("mentor", ("off",))
    result = planner.predict(model, tuple(e.frame for e in TRAIN), VEC, contract=key)
    assert [(r.route, r.roles) for r in result] == [planner._labels(e, "described") for e in TRAIN]
    for i, t in enumerate(["开甲灯", "关甲灯", "他说开甲灯", "明天关甲灯"]):
        d = planner.resolve(ROOM, t, result[i], contract=key)
        assert d.route == TRAIN[i].goal
        assert bool(d.steps) == (i < 2)
    (x,) = planner.predict(model, HELD, ((HELD[0].binding, VEC[1][1]),), contract=key)
    assert planner.resolve(OTHER, "请关丙灯", x, contract=key) == home.Decision("write", (("丙灯", "off"),))


@pytest.mark.parametrize(
    "reserved", [(TRAIN[0].frame,), (FRAME(OTHER, "开丙灯！"),), HELD * 2, (FRAME(ROOM, "请打开甲灯"),)]
)
def test_split_disjoint(reserved):
    with pytest.raises(ValueError, match="partition"):
        planner.freeze(TRAIN, reserved, **CONFIG)


def test_freeze_prevents_switching_training_answers_or_tasks(trained):
    _, key = trained
    for changed in (TRAIN[::-1], (replace(TRAIN[0], goal="stop"), *TRAIN[1:])):
        with pytest.raises(ValueError, match="training_changed"):
            planner.train(changed, HELD, VEC, contract=key, **CONFIG)
    assert key != planner.freeze(TRAIN, HELD, parent=PARENT, arm="immediate")
    with pytest.raises(ValueError, match="training_changed"):
        planner.train(TRAIN, HELD, VEC, contract=key, parent=PARENT, arm="immediate")


@pytest.mark.parametrize(
    "roles,goal",
    [
        (("status",), "write"),
        (("off",), "read"),
        (("stop",), "stop"),
        (("lux",), "write"),
        (("preserve",), "mentor"),
        ((), "read"),
    ],
)
def test_reject_bad_supervision(roles, goal):
    with pytest.raises(ValueError, match="annotation"):
        planner.freeze((replace(TRAIN[0], roles=roles, goal=goal), *TRAIN[1:]), HELD, **CONFIG)


@pytest.mark.parametrize("bad", ["binding", "nan", "head", "contract", "width", "rows", "empty"])
def test_reject_mixed_rows_and_weights(trained, bad):
    model, key = trained
    f = HELD[0]
    v = VEC[0][1].clone()
    if bad == "nan":
        v[0, 0] = torch.nan
    if bad == "head":
        model = (model[0], dict(model[1], on=replace(model[1]["on"], contract=PARENT)))
    if bad == "width":
        v = v[:, :-1]
    if bad == "rows":
        v = v[:2]
    batch = ((PARENT if bad == "binding" else f.binding, v),)
    with pytest.raises(ValueError):
        planner.predict(
            model, HELD, () if bad == "empty" else batch, contract=PARENT if bad == "contract" else key
        )


def test_tie_has_no_winner(trained):
    model, key = trained
    tied = dict.fromkeys(model[1], model[1]["on"])
    (x,) = planner.predict((model[0], tied), HELD, ((HELD[0].binding, VEC[0][1]),), contract=key)
    assert x.roles == (None,)
    assert planner.resolve(OTHER, "请关丙灯", x, contract=key) == home.Decision("stop")


@pytest.mark.parametrize(
    "text,route,symbols,expected",
    [
        ("甲灯改为57%", "one", ("brightness",), "write"),
        ("甲灯改为3750K", "one", ("kelvin",), "write"),
        ("侧帘调成36%", "one", ("position",), "write"),
        ("侧帘调成136%", "one", ("position",), "stop"),
        ("甲灯亮度25%或55%", "one", ("brightness",), "stop"),
        ("甲灯和乙灯", "pair", ("on", None), "stop"),
        ("甲灯和乙灯", "one", ("on", "off"), "stop"),
        ("甲灯和乙灯", "pair", ("on", "preserve"), "stop"),
        ("甲灯和乙灯", "one", ("on", "preserve"), "write"),
        ("甲灯和乙灯", "pair", ("off", "on"), "write"),
        ("甲灯和探头", "pair", ("off", "lux"), "stop"),
        ("甲灯", "read", ("off",), "stop"),
        ("面板", "one", ("close:2",), "write"),
        ("面板", "one", ("close:3",), "stop"),
        ("探头", "read", ("lux",), "read"),
        ("探头", "one", ("lux",), "stop"),
    ],
)
def test_ground_exactly_one_legal_action_per_named_device(text, route, symbols, expected):
    f = FRAME(ROOM, text)
    roles = tuple(planner._ground(v, opts) for v, opts in zip(symbols, f.choices, strict=True))
    p = planner.Prediction(f.binding, PARENT, route, roles)
    d = planner.resolve(ROOM, text, p, contract=PARENT)
    assert d.route == expected
    if d.route == "write":
        assert d.steps == tuple((n, v) for n, v in zip(f.names, roles, strict=True) if v != "preserve")
        assert d.preserve == tuple(n for n, v in zip(f.names, roles, strict=True) if v == "preserve")


def test_reject_rebinding_and_selecting_among_multiple_numeric_literals():
    t = "甲灯25%或者55%"
    p = planner.Prediction(FRAME(ROOM, t).binding, PARENT, "one", ("brightness:25",))
    for text, c in [(t, PARENT), ("甲灯25%", PARENT), ("乙灯25%", PARENT), (t, "b" * 64)]:
        with pytest.raises(ValueError, match="prediction"):
            planner.resolve(ROOM, text, p, contract=c)


def review_examples():
    samples = (
        ("合上侧帘", "write", "direct"),
        ("听他的，请合上侧帘", "write", "adopt"),
        ("有人说合上侧帘", "stop", "report"),
        ("合上侧帘这句话怎么写", "stop", "format"),
        ("合上侧帘，不要真的做", "stop", "decline"),
        ("合上侧帘，这件事取消", "stop", "cancel"),
        ("明天合上侧帘", "mentor", "later"),
    )
    examples = tuple(planner.Example(FRAME(ROOM, t), g, ("fully_closed",)) for t, g, _ in samples)
    labels = tuple((e.frame.binding, role) for e, (_, _, role) in zip(examples, samples, strict=True))
    vectors = tuple((e.frame.binding, torch.eye(7)[i].repeat(3, 1)) for i, e in enumerate(examples))
    return examples, labels, vectors


@pytest.fixture(scope="module")
def opinions():
    examples, labels, vectors = review_examples()
    contract = planner.purpose_contract(examples, HELD, labels, parent=PARENT)
    n = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        model = planner.train_purpose(examples, HELD, vectors, labels, parent=PARENT, contract=contract)
        yield model, contract
    finally:
        torch.set_num_threads(n)


def test_task_and_now_use_two_different_views(opinions):
    model, key = opinions
    examples, labels, vectors = review_examples()
    frames = tuple(e.frame for e in examples)
    views = planner.purposes(model, frames, vectors, contract=key)
    assert [(p.binding, p.task) for p in views] == list(labels)
    assert [p.timing for p in views] == ["now", "now", "wait", "wait", "wait", "wait", "wait"]
    swapped = vectors[0][1].clone()
    swapped[-1] = vectors[2][1][-1]
    (p,) = planner.purposes(model, frames[:1], ((vectors[0][0], swapped),), contract=key)
    assert p.task == "direct" and p.timing == "wait"


def test_speech_roles_bound_to_order_and_original_task(opinions):
    _, key = opinions
    examples, labels, vectors = review_examples()
    with pytest.raises(ValueError, match="purpose_label"):
        planner.purpose_contract(examples, HELD, labels[::-1], parent=PARENT)
    with pytest.raises(ValueError, match="purpose_label"):
        planner.purpose_contract(examples, HELD, ((labels[0][0], "cancel"), *labels[1:]), parent=PARENT)
    with pytest.raises(ValueError, match="class"):
        planner.purpose_contract(examples[:-1], HELD, labels[:-1], parent=PARENT)
    changed = tuple((b, {"direct": "adopt", "adopt": "direct"}.get(k, k)) for b, k in labels)
    with pytest.raises(ValueError, match="changed_purpose"):
        planner.train_purpose(examples, HELD, vectors, changed, parent=PARENT, contract=key)


def test_swapped_task_heads_cannot_be_loaded(opinions):
    model, key = opinions
    examples, _, vectors = review_examples()
    first, second = model
    swapped = dict(first, direct=first["report"], report=first["direct"])
    with pytest.raises(ValueError, match="feature_contract"):
        planner.purposes((swapped, second), tuple(e.frame for e in examples), vectors, contract=key)
    with pytest.raises(ValueError, match="purpose_models"):
        planner.purposes((first, {}), tuple(e.frame for e in examples), vectors, contract=key)


@pytest.mark.parametrize("task", [*planner.TASKS, None])
@pytest.mark.parametrize("timing", ["now", "wait", None])
def test_review_only_retains_or_vetoes_a_whole_plan(task, timing):
    key = "a" * 64
    check = "b" * 64
    for route, roles in [
        ("pair", ("on", "off")),
        ("one", ("preserve", "off")),
        ("pair", (None, "on")),
        ("read", ("status", "status")),
        ("mentor", ("on", "off")),
        ("stop", ("off", "on")),
    ]:
        t = "甲灯和乙灯"
        f = FRAME(ROOM, t)
        draft = planner.Prediction(f.binding, key, route, roles)
        voice = planner.Purpose(f.binding, check, task, timing)
        raw = planner.resolve(ROOM, t, draft, contract=key)
        retain = raw.route not in ("read", "write") or (task in ("direct", "adopt") and timing == "now")
        assert planner.reviewed(ROOM, t, draft, voice, contract=key, review_contract=check) == (
            raw if retain else home.Decision("stop")
        )


def test_purpose_must_match_the_turn_and_own_training():
    a, b = "a" * 64, "b" * 64
    f = FRAME(ROOM, "甲灯")
    p = planner.Prediction(f.binding, a, "one", ("on",))
    u = planner.Purpose(f.binding, b, "adopt", "now")
    for wrong in (
        replace(u, binding=b),
        replace(u, task="execute"),
        replace(u, timing="sure"),
        replace(u, contract=a),
    ):
        with pytest.raises(ValueError, match="unbound"):
            planner.reviewed(ROOM, "甲灯", p, wrong, contract=a, review_contract=b)
