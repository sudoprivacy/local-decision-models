"""Power recovery must respect the original two scores and the final protection list."""

from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def pc(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_power_consistency

    return home_base_power_consistency


def example(pc, *, first="off", second="on", retained=1, withdrawn=False, scope="one", text=None):
    # Catalog order is the reverse of mention order.
    record = dict(
        room="画室",
        registered_rooms=["画室"],
        snapshot=dict(devices=[dict(label=n, product_type=3, state={}) for n in ("乙灯", "甲灯")]),
        text=text or "甲灯先关一下，乙灯帮我打开",
    )
    room = pc._input(record)
    batch = pc.turn.questions(room, record["text"])
    labels = [scope, first, second, "named_now"]
    scores = [[float(code == label) for code in q["codes"]] for q, label in zip(batch, labels, strict=True)]
    trace = pc.score_batch(batch, lambda _: (scores, 7), turn_review=True)
    names = ["甲灯", "乙灯"]
    picked = range(2) if retained is None else [retained]
    protected = [] if retained is None else [names[1 - retained]]
    plan = dict(
        schema=pc.turn.VERSION,
        request_binding=pc.turn.binding(room, record["text"]),
        mode="advice",
        executed=False,
        route="write",
        steps=[dict(device=names[i], operation=labels[i + 1]) for i in picked],
        preserve=protected,
        inference_ms=7,
    )
    result = dict(
        trial=pc.withdrawal.PREVIEW_VERSION,
        record=pc.sha(pc.encoded(record)),
        plan=plan,
        review_ms=2,
        explicit_preserve=[] if withdrawn else protected[:],
        withdrawn=protected[:] if withdrawn else [],
    )
    return record, result, trace


@pytest.mark.parametrize("first,second", [("on", "off"), ("off", "on"), ("off", "off"), ("on", "on")])
@pytest.mark.parametrize("retained", [0, 1])
def test_no_unexplained_partial_recovery(pc, first, second, retained):
    args = example(pc, first=first, second=second, retained=retained)
    before = deepcopy(args)
    result = pc._check(*args)
    assert before == args
    assert result["trial"] == pc.VERSION
    assert result["plan"] == dict(
        args[1]["plan"], route="stop", steps=[], preserve=[], abstained="inconsistent_power_scope"
    )
    assert result["explicit_preserve"] == result["withdrawn"] == []
    assert result["review_ms"] >= 2


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(retained=None, scope="pair"),
        dict(withdrawn=True, text="甲灯关闭，乙灯打开，撤回前一项"),
        dict(first="preserve", text="甲灯不要改，打开乙灯"),
        dict(retained=0, second="preserve", text="甲灯关了，乙灯维持原样"),
    ],
)
def test_never_remove_agreed_actions_or_existing_physical_protection(pc, kwargs):
    record, source, trace = example(pc, **kwargs)
    out = pc._check(record, source, trace)
    assert out == dict(source, trial=pc.VERSION, review_ms=out["review_ms"])
    out["plan"]["steps"].clear()
    assert source["plan"]["steps"]


@pytest.mark.parametrize("route", ["stop", "mentor"])
def test_no_reactivation(pc, route):
    record, source, trace = example(pc)
    source["plan"].update(route=route, steps=[], preserve=[])
    source["explicit_preserve"] = []
    assert pc._check(record, source, trace)["plan"] == source["plan"]


@pytest.mark.parametrize(
    "case", ["record", "binding", "digest", "vote", "action", "keep", "withdrawn", "executed", "trial"]
)
def test_fail_closed_on_inconsistent_sources(pc, case):
    record, source, trace = example(pc)
    if case == "record":
        record["text"] += "。"
    if case == "binding":
        source["plan"]["request_binding"] = "x"
    if case == "digest":
        trace["h"] = "x"
    if case == "vote":
        trace["votes"][1][0] = "on"
    if case == "action":
        source["plan"]["steps"][0]["operation"] = "off"
    if case == "keep":
        source["explicit_preserve"] = source["plan"]["preserve"] = ["乙灯"]
    if case == "withdrawn":
        source["withdrawn"] = ["甲灯"]
    if case == "executed":
        source["plan"]["executed"] = True
    if case == "trial":
        source["trial"] = pc.VERSION
    with pytest.raises(ValueError):
        pc._check(record, source, trace)


def test_one_batch_and_local_cleanup_after_failures(pc, monkeypatch):
    record, source, trace = example(pc)
    batches = []

    def score(batch):
        batches.append(batch)
        return [v for _, v in trace["votes"]], 7

    mode = "missing"

    def make(primary):
        def original(r):
            batch = [(q["state"], q["question"]) for q in pc.turn.questions(pc._input(r), r["text"])]
            if mode == "missing":
                return source
            primary(batch[::-1] if mode == "wrong" else batch)
            if mode == "twice":
                primary(batch)
            if mode == "failed":
                raise RuntimeError("simulated")
            return source

        return original

    monkeypatch.setattr(pc.contact, "build", make)
    monkeypatch.setattr(pc.withdrawal, "protect", lambda fn, *a, **k: fn)
    caller = pc.build(score, {}, order=(), kind_panel=(), direction_panel=())
    for mode, exception, code in [
        ("missing", ValueError, "missing_primary"),
        ("wrong", ValueError, "mismatched_primary"),
        ("twice", ValueError, "unexpected_primary"),
        ("failed", RuntimeError, "simulated"),
    ]:
        with pytest.raises(exception, match=code):
            caller(record)
    mode = "normal"
    batches.clear()
    assert caller(record)["plan"]["route"] == "stop"
    assert len(batches) == 1
