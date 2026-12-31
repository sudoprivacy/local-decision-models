"""Compare the position of one catalog fact on an offline, single-lamp planning batch."""

from copy import deepcopy

import home_base_turn as turn

from ldm import home_base as home

ARMS = ("original", "context", "question")


def questions(room, text, *, arm):
    """Use the same registered view as the planner. Never rewrite an utterance or action."""
    if arm not in ARMS:
        raise ValueError("unknown_name_experiment")
    refs = home._references(room, text)
    if len(refs) != 1 or refs[0].kind != "lamp":
        raise ValueError("single_registered_lamp_required")
    name = refs[0].name
    rows = turn.questions(room, text)
    if len(rows) != 3:
        raise ValueError("unexpected_question_layout")
    batch = deepcopy([(q["state"], q["question"]) for q in rows])
    for state, question in batch:
        if (
            state["房间"] != room.name
            or state["用户原话"] != text
            or state["点名对象"] != {name: home.KINDS["lamp"]}
        ):
            raise ValueError("different_name_context")
        if arm == "context":
            state["本房间已登记的完整设备名"] = name
            state["地点核对"] = "登记名称内部的字属于名字。若用户另外指定了别的地点，不操作本房间。"
        elif arm == "question":
            question["question"] = (
                f"「{name}」是当前房间内的一个完整设备名，不要拆分。用户另外指定的地点仍须核对。"
                + question["question"]
            )
    return batch
