"""Opt-in quality check against the registered 9B, with only simulated field devices.

Expose the scoring API on loopback port 18769, set LDM_SCENE_REPLAY=1, and run this
module in the native MossWork test runtime. Set LDM_SCENE_REPLAY_MODEL_KEY_FILE
when the scoring endpoint needs a credential. All field requests stay in the fixture.
"""

import json
import os
from copy import deepcopy
from pathlib import Path

import pytest

from test_office_scene_plan import site
from test_office_scene_route import employee_room


COMMAND = "请执行下班离场场景"
CASES = [
    ("all", COMMAND, 15),
    ("three", COMMAND, 3),
    ("at-goal", COMMAND, 0),
    ("colloquial", "按之前存的收工场景办吧", 3),
    ("hold", "先别执行下班离场场景", None),
    ("question", "介绍一下下班离场场景会做什么", None),
]
CATALOG = {"recipe": {"id": "departure", "name": "下班离场"},
           "description": "下班时关闭所有灯，窗帘调到50%，断开所有空载触点。"}


@pytest.mark.skipif(os.environ.get("LDM_SCENE_REPLAY") != "1", reason="requires the registered residential scorer")
@pytest.mark.parametrize(("employee_room", "case", "expected_writes"),
                         [(dict(CATALOG, text=text), case, count) for case, text, count in CASES],
                         ids=[case for case, _, _ in CASES], indirect=["employee_room"])
def test_departure_with_real_scoring(employee_room, case, expected_writes):
    import httpx
    from langchain_openai import ChatOpenAI

    room = employee_room
    for row in room.rows.values():
        state = row["state"]
        if "power" in state:
            state["power"] = case == "all" or (case != "at-goal" and row["label"] == "device-1")
        if "channel_power" in state:
            for channel in state["channel_power"]:
                one_contact = row["label"] == "开关面板1" and channel == "1"
                state["channel_power"][channel] = case == "all" or (case != "at-goal" and one_contact)
        if row["product_type"] == 6:
            position = 50 if case == "at-goal" else 75
            state.update(position_percent=position, target_position_percent=position)

    expected = deepcopy(room.rows)
    if expected_writes is not None:
        for row in expected.values():
            state = row["state"]
            if "power" in state:
                state["power"] = False
            if "channel_power" in state:
                state["channel_power"] = dict.fromkeys(state["channel_power"], False)
            if row["product_type"] == 6:
                state.update(position_percent=50, target_position_percent=50)

    origin = "http://127.0.0.1:18769"
    path = os.environ.get("LDM_SCENE_REPLAY_MODEL_KEY_FILE")
    key = Path(path).resolve(strict=True) if path else None
    room.use_field_curtain(origin, key)
    actions = []

    def record_vote(response):
        response.raise_for_status()
        system, user = json.loads(response.request.content)["messages"]
        assert system["role"] == "system" and user == {"role": "user", "content": room.text}
        advice = json.loads(json.loads(response.read())["choices"][0]["message"]["content"])
        assert advice["model"] == "home-decision-9b" and advice["executed"] is False
        actions.append(advice.get("action"))

    with httpx.Client(trust_env=False, timeout=60, event_hooks={"response": [record_vote]}) as client:
        room.model = ChatOpenAI(model="home-decision-9b", base_url=origin + "/v1",
                                api_key=key.read_text().strip() if key else "test",
                                http_client=client, max_retries=0, timeout=60)
        first = room.submit()
        report = first.response_metadata.get("office_scene", {})
        if expected_writes is None:
            assert actions == [{"hold": "hold", "question": "help_request"}[case]]
            assert not room.questions and not room.writes and not report.get("complete")
            assert room.rows == expected
            return
        assert report.get("complete"), first.content
        assert actions[0] == "run_scene"
        assert report["targets"] == report["at_goal"] == 15
        assert report["verified_writes"] == expected_writes
        assert report["other_properties_unchanged"] and room.rows == expected
        assert len(room.writes) == expected_writes
        assert room.submit().response_metadata["office_scene"] == report
        assert len(room.writes) == expected_writes and room.rows == expected
