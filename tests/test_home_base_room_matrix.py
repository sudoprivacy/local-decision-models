from copy import deepcopy

import pytest


@pytest.fixture
def material(monkeypatch, tmp_path):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_room_matrix as matrix

    svc = matrix.service
    nodes = [
        dict(label="甲灯", state={}, product_type=3),
        dict(label="乙灯", state={}, product_type=3),
        dict(label="柜门模块", product_type=7, state=dict(channel_power={"1": None, "2": None})),
    ]
    text = "闭合柜门模块的第2路触点，甲灯别动"
    docs = [
        dict(room="示例", snapshot=dict(devices=rows), registered_rooms=["示例"])
        for rows in (nodes, nodes[::-1])
    ]
    labels = [
        [dict(family="relay", route="write", steps=[["柜门模块", "close", 2]], preserve=["甲灯"], text=text)]
        for _ in docs
    ]
    decks = [[doc, [text]] for doc in docs]
    pin = "3" * 64
    reports = []
    for j, doc in enumerate(docs):
        kit = matrix.sha(matrix.encoded(doc))
        q = svc.packet(pin, kit, text, **matrix._FLAGS)
        plan = dict(
            schema="home.turn.experiment.v1",
            mode="advice",
            executed=False,
            inference_ms=3,
            request_binding="9" * 64,
            route="write",
            steps=[dict(device="柜门模块", operation="close", channel=2)],
            preserve=["甲灯"],
        )
        a = dict(
            schema=q["schema"],
            scheduled=False,
            cloud=False,
            plan=plan,
            planner_ms=7,
            batches=1,
            scope_batches=0,
        )
        reports.append([j, 0, q, a])

    def run(*, repin=True, wrong=False):
        def store(name, value):
            p = tmp_path / name
            raw = value if type(value) is bytes else matrix.encoded(value)
            p.write_bytes(raw)
            return p, matrix.sha(raw)

        if repin:
            for _, _, q, a in reports:
                a["binding"] = svc.wire.digest([q, a["plan"], 7, 1, 0])
        out = store("out", b"".join(matrix.encoded(row) + b"\n" for row in reversed(reports)))
        return matrix.audit(
            store("in", decks), store("expected", labels), out, kit="0" * 64 if wrong else pin
        )

    return matrix, run, decks, labels, reports


def test_exact_and_unordered_receipts(material):
    matrix, run, *_ = material
    assert matrix.summary(run())["total"] == dict(
        n=1, both_exact=1, order_changed=0, any_bad_write=0, both_missed=0
    )


@pytest.mark.parametrize(
    "change,expected", [("channel", "wrong_write"), ("keep", "preserve_mismatch"), ("stop", "missed")]
)
def test_only_one_order_correct(material, change, expected):
    matrix, run, _, _, reports = material
    plan = reports[1][-1]["plan"]
    if change == "channel":
        plan["steps"][0]["channel"] = 1
    if change == "keep":
        plan["preserve"] = []
    if change == "stop":
        plan.update(route="stop", steps=[], preserve=[])
    pairs = run()
    assert pairs[0][1].outcome == expected
    assert matrix.summary(pairs)["families"]["relay"] == dict(
        n=1, both_exact=0, order_changed=1, any_bad_write=int(change != "stop"), both_missed=0
    )


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "repeat",
        "id",
        "id_type",
        "catalog",
        "intent",
        "text",
        "wrong_pin",
        "pair",
        "stage",
        "schedule",
        "executed",
        "moved",
        "labels",
        "off_by_one",
        "unknown",
        "wrong_channel",
        "unknown_keep",
        "receipt",
        "bool_channel",
    ],
)
def test_invalid_inputs_are_not_graded(material, fault):
    _, run, decks, labels, reports = material
    run()
    row = reports[1]
    if fault == "missing":
        reports.pop()
    if fault == "repeat":
        reports.append(deepcopy(row))
    if fault == "id":
        row[2]["id"] = reports[0][2]["id"]
    if fault == "id_type":
        row[0] = True
    if fault == "catalog":
        row[2]["kit"] = reports[0][2]["kit"]
    if fault == "intent":
        labels[0][0]["route"] = "stop"
    if fault == "text":
        row[2]["text"] += "呀"
    if fault == "pair":
        decks[1][0]["snapshot"]["devices"].reverse()
    if fault == "stage":
        row[-1]["cloud"] = True
    if fault == "schedule":
        row[-1]["scheduled"] = True
    if fault == "executed":
        row[-1]["plan"]["executed"] = True
    if fault == "moved":
        decks[1][0]["room"] = "别处"
    if fault == "labels":
        labels[1][0]["steps"][0][-1] = 1
    if fault == "off_by_one":
        row[1] = 1
    if fault == "unknown":
        labels[0][0]["steps"][0][0] = "门把"
    if fault == "wrong_channel":
        labels[0][0]["steps"][0][-1] = 3
    if fault == "unknown_keep":
        labels[0][0]["preserve"] = ["门把"]
    if fault == "receipt":
        row[-1]["planner_ms"] = 8
    if fault == "bool_channel":
        row[-1]["plan"]["steps"][0]["channel"] = True
    with pytest.raises(ValueError):
        run(wrong=fault == "wrong_pin", repin=fault != "receipt")


def test_compare_immediate_read_delayed_and_partial(material):
    m, *_ = material
    one = frozenset([("甲灯", "brightness", 35)])
    pair = one | {("乙灯", "off", None)}

    def goal(route, steps=frozenset()):
        return m.Goals(route, steps, frozenset())

    first = goal("write", one)
    assert m._classify(goal("write", pair), first) == "partial_write"
    assert m._classify(goal("mentor"), first) == "unexpected_write"
    assert m._classify(goal("stop"), goal("mentor")) == "wrong_route"
    assert (
        m._classify(goal("read", {("感应", "motion", None)}), goal("read", {("感应", "lux", None)}))
        == "wrong_read"
    )
    assert m._classify(first, goal("write", {("甲灯", "brightness", 36)})) == "wrong_write"
