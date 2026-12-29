"""Synthetic tests of the local value-coverage veto. No gateway or model service."""

from pathlib import Path

import pytest

from ldm import home_base as h

ROOM = h.Room(
    "灯具室",
    (
        h.Device("灯甲", "lamp"),
        h.Device("灯乙", "lamp"),
        h.Device("帘甲", "curtain"),
        h.Device("灯丙", "lamp"),
        h.Device("灯5", "lamp"),
        h.Device("灯50", "lamp"),
        h.Device("测试3000K灯", "lamp"),
        h.Device("亮度50%", "scene"),
    ),
)


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_values

    return home_base_values


@pytest.mark.parametrize(
    "text,steps,keep",
    [
        ("灯甲改成80%，色温给2900K", (("灯甲", "brightness:80"),), ()),
        ("灯甲改成80%，色温给2900K", (("灯甲", "kelvin:2900"),), ()),
        ("灯甲35%，灯乙52%", (("灯甲", "brightness:52"), ("灯乙", "brightness:35")), ()),
        ("灯甲35%，灯乙52%", (("灯甲", "brightness:35"), ("灯乙", "brightness:35")), ()),
        ("灯甲35%，帘甲52%", (("灯甲", "brightness:52"), ("帘甲", "position:35")), ()),
        ("灯甲色温3000K，灯乙关", (("灯甲", "off"), ("灯乙", "kelvin:3000")), ()),
        ("灯甲和灯乙都亮度50%，另改色温3200K", (("灯乙", "brightness:50"), ("灯甲", "brightness:50")), ()),
        ("灯甲别动，其他灯亮度55%", (("灯乙", "on"), ("灯丙", "on")), ("灯甲",)),
        ("灯甲换为8000K", (("灯甲", "on"),), ()),
        ("灯甲亮度43%，另加光色8000K", (("灯甲", "brightness:43"),), ()),
        ("灯甲亮度0%", (("灯甲", "off"),), ()),
        ("帘甲到30%", (("帘甲", "brightness:30"),), ()),
        ("灯甲开", (("灯甲", "brightness:60"),), ()),
        ("灯甲调到35%，灯乙保持不动", (("灯甲", "on"),), ("灯乙",)),
        ("测试3000K灯打开", (("测试3000K灯", "kelvin:3000"),), ()),
        ("灯甲和灯乙亮度一样", (("灯甲", "brightness:45"), ("灯乙", "brightness:45")), ()),
        ("灯甲80%，灯甲色温3200开尔文", (("灯甲", "brightness:80"),), ()),
        ("50%是灯甲，30%是灯乙", (("灯甲", "brightness:50"), ("灯乙", "brightness:30")), ()),
    ],
)
def test_incomplete_or_conflicting(m, text, steps, keep):
    assert not m.covered(ROOM, text, h.Decision("write", steps, keep))


@pytest.mark.parametrize(
    "bad", ["１％", "1.2%", "-2%", "1e2%", "1,2%", "．2%", "＋2%", "15.0K", "２９００Ｋ", "3100.5开尔文"]
)
def test_dont_silently_strip_unrepresentable_literals(m, bad):
    assert not m.covered(ROOM, "灯甲亮度55%和" + bad, h.Decision("write", (("灯甲", "brightness:55"),)))


@pytest.mark.parametrize(
    "text,steps,keep",
    [
        ("灯甲亮度80%，灯乙关掉", (("灯甲", "brightness:80"), ("灯乙", "off")), ()),
        ("灯甲亮度80%，灯乙色温2900k", (("灯甲", "brightness:80"), ("灯乙", "kelvin:2900")), ()),
        ("灯5改到20％，灯50亮度调成40%", (("灯5", "brightness:20"), ("灯50", "brightness:40")), ()),
        ("灯甲和灯乙一起调到60%", (("灯甲", "brightness:60"), ("灯乙", "brightness:60")), ()),
        ("灯甲60%，帘甲位置0%", (("灯甲", "brightness:60"), ("帘甲", "position:0")), ()),
        ("灯甲35%，帘甲关。撤销前者", (("帘甲", "fully_closed"),), ("灯甲",)),
        ("灯甲35%，灯乙亮度52%，只执行前一件", (("灯甲", "brightness:35"),), ("灯乙",)),
        ("灯甲35%，灯乙亮度52%，只执行后一件", (("灯乙", "brightness:52"),), ("灯甲",)),
        ("灯乙不动，其他都调到50%", (("灯甲", "brightness:50"), ("灯丙", "brightness:50")), ("灯乙",)),
        ("灯甲用 3400 开尔文", (("灯甲", "kelvin:3400"),), ()),
        ("调整到3000 K的是灯甲", (("灯甲", "kelvin:3000"),), ()),
        ("启动亮度50%", (("亮度50%", "run"),), ()),
        ("把测试3000K灯和灯5关掉", (("测试3000K灯", "off"), ("灯5", "off")), ()),
        ("关掉所有灯", (("灯甲", "off"), ("灯乙", "off")), ()),
        ("灯甲关掉，灯乙不要动", (("灯甲", "off"),), ("灯乙",)),
    ],
)
def test_bound_goals_and_exceptions(m, text, steps, keep):
    assert m.covered(ROOM, text, h.Decision("write", steps, keep))


@pytest.mark.parametrize("route", ["mentor", "read", "inventory", "stop"])
def test_nonwrites_are_unchanged(m, route):
    assert m.covered(ROOM, "灯甲用35%和4500K", h.Decision(route))
    assert m.proposal_covered(ROOM, "灯甲用35%和4500K", {"route": route})


@pytest.mark.parametrize("value", [True, None, "1", 1.0])
def test_untyped_values_never_match(m, value):
    step = dict(device="灯甲", operation="brightness", value=value)
    assert not m.proposal_covered(ROOM, "灯甲亮度1%", dict(route="write", steps=[step], preserve=[]))


@pytest.mark.parametrize(
    "value", ["三成", "7 成半", "八成亮度", "百分之五十", "百分之70", "一半", "半开", "半亮"]
)
def test_spoken_goal_cannot_degrade_to_a_power_action(m, value):
    decision = h.Decision("write", (("灯乙", "on"),), ("灯甲",))
    assert not m.covered(ROOM, f"灯甲照旧，灯乙调到{value}", decision)
    assert not m.covered(ROOM, f"灯乙调到{value}，灯甲照旧", decision)
    assert not m.covered(
        ROOM, f"灯甲亮度25%，帘甲开到{value}", h.Decision("write", (("灯甲", "brightness:25"),))
    )


def test_ratio_in_registered_name_is_not_a_value(m):
    room = h.Room("展馆", (h.Device("八成亮", "scene"),))
    assert m.covered(room, "运行八成亮", h.Decision("write", (("八成亮", "run"),)))


@pytest.mark.parametrize("spoken", ["三成", "3成", "3 成"])
def test_repeated_tenths_must_match_own_percentage(m, spoken):
    action = h.Decision("write", (("灯甲", "brightness:30"), ("灯乙", "off")))
    assert m.covered(ROOM, f"灯甲{spoken}，也就是30%，关掉灯乙", action)
    assert not m.covered(ROOM, f"灯甲30%，灯乙{spoken}", action)
    assert not m.covered(ROOM, f"灯甲{spoken}半，30%，关掉灯乙", action)
    assert not m.covered(ROOM, f"灯甲{spoken}，灯乙关", action)
    assert not m.covered(ROOM, "灯甲四成，30%，灯乙关", action)


@pytest.mark.parametrize(
    "spoken,digits",
    [
        ("零", 0),
        ("五", 5),
        ("十", 10),
        ("十九", 19),
        ("二十", 20),
        ("六十", 60),
        ("九十九", 99),
        ("一百", 100),
    ],
)
def test_restatement_must_match_local_literal_and_plan(m, spoken, digits):
    request = f"帘甲开到百分之{spoken}，也就是{digits}%"
    assert m.covered(ROOM, request, h.Decision("write", (("帘甲", f"position:{digits}"),)))
    assert not m.covered(ROOM, request, h.Decision("write", (("帘甲", "fully_open"),)))
    assert not m.covered(ROOM, request.split("，")[0], h.Decision("write", (("帘甲", "fully_open"),)))


@pytest.mark.parametrize(
    "text",
    [
        "灯甲百分之六十一，也就是60%",
        "灯甲百分之六十点五，60%",
        "灯甲百分之六十多，60%",
        "灯甲百分之六十半，60%",
        "灯甲百分之六十万，60%",
        "灯甲百分之六十6，60%",
        "灯甲百分之六十％，60%",
        "灯甲百分之负六十，60%",
        "灯甲百分之六十，百分之五十，60%",
        "灯甲百分之六十，60%，70%",
        "灯甲百分之六十，灯乙60%",
        "灯甲百分之六十，灯甲60%",
        "灯甲百分之六十，改成160%",
        "灯甲百分之六十，60K",
        "灯甲先亮到60%，再调到百分之六十点",
        "灯甲60%，帘甲百分之六十",
    ],
)
def test_ambiguous_or_unbound_restatement_is_still_withheld(m, text):
    assert not m.covered(ROOM, text, h.Decision("write", (("灯甲", "brightness:60"),)))


def test_restatement_does_not_create_another_choice_or_transfer_values(m):
    req = "灯甲改为60％（百分之六十），帘甲到百分之二十即20%"
    plan = h.Decision("write", (("灯甲", "brightness:60"), ("帘甲", "position:20")))
    assert m.covered(ROOM, req, plan)
    assert not m.covered(ROOM, req, h.Decision("write", (("灯甲", "brightness:20"), ("帘甲", "position:60"))))
    assert not m.covered(ROOM, req, h.Decision("write", (("灯甲", "brightness:60"), ("帘甲", "halt"))))
    room = h.Room("比例室", (h.Device("百分之六十亮", "scene"),))
    assert m.covered(room, "执行百分之六十亮", h.Decision("write", (("百分之六十亮", "run"),)))


def test_end_to_end_withholds_the_entire_incomplete_proposal(m):
    import home_base_scope_trial as runner

    class NoUnknown:
        def predict(self, rows):
            return [() for _ in rows]

    class Revision:
        revision_only = True

    heads = {"scope": object(), "omission": NoUnknown(), "revision": Revision()}
    record = dict(
        room="展厅",
        text="展灯亮度52%，色温3500K",
        snapshot=dict(devices=[dict(label="展灯", product_type=3, state={})]),
    )
    room = runner.roles.from_snapshot(record["room"], record["snapshot"])

    def score(rows):
        qs = runner.roles.turn.questions(room, record["text"])
        labels = ["one", "brightness:52", "named_now"]
        assert len(rows) == len(labels)
        return [[float(k == winner) for k in q["codes"]] for q, winner in zip(qs, labels, strict=True)], 1

    result = runner.submit(record, score, heads)
    assert result["trial"] == "home.offline.revision.v3"
    plan = result["plan"]
    assert plan["route"] == "stop" and not plan["steps"] and not plan["preserve"]
    assert plan["abstained"] == "value_coverage_conflict" and plan["executed"] is False
    assert plan["request_binding"] == runner.roles.turn.binding(room, record["text"])
    record["text"] = "展灯亮度52%"
    allowed = runner.submit(record, score, heads)["plan"]
    assert allowed["route"] == "write" and allowed["steps"] == [
        dict(device="展灯", operation="brightness", value=52)
    ]
    assert allowed["executed"] is False
