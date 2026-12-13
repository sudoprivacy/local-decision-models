"""Optional native employee-to-provider check. All field traffic stays in the synthetic fixture."""
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from test_office_scene_route import employee_room, WALL_LIGHTS_AND_CURTAIN
from test_office_scene_plan import site

# Fixtures use four office-shaped lamps and a curtain at 75%.
CASES = [
    ("original", WALL_LIGHTS_AND_CURTAIN["text"], (1,3), True, 0),
    ("half", "把壁灯1和阅读灯打开，窗帘顺便拉到一半。", (1,2), True, 50),
    ("all", "全屋灯打开，把窗帘合严实。", (1,2,3,4), True, 0),
    ("one", "只点亮吊灯，把帘子拉开到底。", (4,), True, 100),
    ("reordered", "麻烦拉严窗帘，同时把壁灯1和壁灯2的电源都打开。", (1,3), True, 0),
    ("kept", "窗帘留在它目前的位置，把吊灯的灯打开。", (4,), True, None),
    ("teaching", "我想知道开几盏灯再拉窗帘的操作步骤。", (), None, None),
    ("extra", "把全屋的灯打开，同时把空调设到二十四度。", (), None, None),
]


# Each row is (name, raw request, expected lamp goals, expected motor position, registered aliases).
DEFAULT_ALIASES = ("壁灯1", "阅读灯", "壁灯2", "吊灯")
STRIPS = ("灯带1", "射灯", "灯带2", "筒灯")
TRIALS = [(key, text, dict.fromkeys(lamps, power), motor, DEFAULT_ALIASES)
          for key, text, lamps, power, motor in CASES]
TRIALS.extend([
    ("strips_half", "把灯带都打开，同时把窗帘开到一半", {1: True, 3: True}, 50, STRIPS),
    ("opposite", "灯带要亮，射灯要灭，帘子给我留一半", {1: True, 3: True, 2: False}, 50, STRIPS),
    ("strips_only", "请只开两条灯带", {1: True, 3: True}, None, STRIPS),
    ("defer_mixed", "等人到了，再点亮灯带并把卷帘升到一半", {}, None, STRIPS),
    ("unsupported_mixed", "把灯带都调暖些，帘子开一半", {}, None, STRIPS),
])


@pytest.mark.parametrize("employee_room,case", [
    ({"text": text, "steps": [], "aliases": aliases}, (name, goals, motor))
    for name, text, goals, motor, aliases in TRIALS
], indirect=["employee_room"], ids=[r[0] for r in TRIALS])
def test_real_provider_in_native_employee_loop(employee_room, case, monkeypatch):
    origin = os.environ.get("LDM_TEST_INVENTORY_ORIGIN")
    if not origin:
        pytest.skip("A loopback-isolated test provider is required")
    addr = urlsplit(origin)
    assert addr.scheme == "http" and addr.hostname == "127.0.0.1" and addr.path == "/v1"
    import httpx
    from langchain_openai import ChatOpenAI

    if os.environ.get("LDM_TEST_PLAN_FRAME_ONLY") == "1":
        # Paired diagnostic: keep employee confirmation and signed member dispatch, isolate plan selection.
        plugin = sys.modules["employee_scene_plugin"]
        original_score = plugin.score_room
        def score_plan(request, snapshot, text, **options):
            return original_score(request, snapshot, text, **(options | {"inventory_plan": True}))
        monkeypatch.setattr(plugin, "score_room", score_plan)
    room = employee_room
    name, goals, motor = case
    expected = {f"device-{i}": goal for i, goal in goals.items()}
    for label, goal in expected.items():
        room.rows[label]["state"]["power"] = not goal
    initial = {label: row["state"]["power"] for label, row in room.rows.items() if "power" in row["state"]}
    if motor is not None:
        expected["device-5"] = motor
    data = {"case":name, "frames":[], "decisions":[]}
    with httpx.Client(trust_env=False, timeout=35) as session:
        backend = ChatOpenAI(model="home-decision-9b", base_url=origin, api_key="fixture",
                             max_retries=0, timeout=35, http_client=session)
        def invoke(messages, **kwargs):
            data["frames"].append(messages[0].content.split("\n",1)[0])
            try:
                reply = backend.invoke(messages, **kwargs)
            except Exception as exc:
                data["model_error"] = {"type": type(exc).__name__, "status": getattr(exc, "status_code", None)}
                raise
            obj = json.loads(reply.content)
            data["decisions"].append({k:v for k,v in obj.items() if k in ("action","steps","inference_ms")})
            return reply
        room.model.invoke.side_effect = invoke
        first = room.submit()
        submitted = len(room.writes)
        actual = {k:room.rows[k]["state"]["power"] for k, before in initial.items()
                  if room.rows[k]["state"]["power"] != before}
        pos = room.rows["device-5"]["state"]["position_percent"]
        if pos != 75:
            actual["device-5"] = pos
        report = first.response_metadata.get("office_scene", {})
        data.update(expected=expected, actual=actual, field_writes=submitted, complete=report.get("complete"),
                    questions=[q["question"] for q in room.questions],
                    exact=bool(data["decisions"]) and "model_error" not in data and actual == expected
                          and (not expected or report.get("complete") is True))
        if report.get("complete"):
            replay = room.submit()
            assert replay.response_metadata["office_scene"] == report and len(room.writes) == submitted
        output = os.environ.get("LDM_TEST_INVENTORY_RECEIPTS")
        if output:
            with Path(output).open("a", encoding="utf8") as f:
                f.write(json.dumps(data,ensure_ascii=False)+"\n")
        assert data["exact"], data
        if expected:
            assert len(room.questions) == 1 and report["other_properties_unchanged"]
        else:
            assert submitted == 0
