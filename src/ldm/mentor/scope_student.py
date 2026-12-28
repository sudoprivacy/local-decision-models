"""Joint three-group lamp targets plus an intent check, scored as a single 9B batch.

For isolated synthetic evaluation only. There is no permission or dispatch path.
"""

import json

from . import joint_power

_GOALS = ("on", "off", "preserve", "stop")
_LABELS = ("打开", "关闭", "保持原样", "不能按这句话现在执行")
_PURPOSE = ("operate", "stop")
_INTENT = (
    "用户现在是否要求仅对当前房间的灯设定明确开关目标？可以有例外，也可以一部分开另一部分关。"
    "其他地点、还有其他操作或限定、定时、需要等、询问、举例、转述、反悔、任选或不确定，选暂缓。"
)
_ROLE = (
    "看整句话。只回答指定范围内灯的最终开关目标。灯被排除、要求不变或并未要求动它都选保持原样。"
    "若要求现在操作的条件不满足、涉及其他房间或附加任务、含义不明确、要求等待、咨询或引用，"
    "请选择不能按这句话现在执行。"
)


def _groups(text, catalog):
    first, second = sorted(joint_power._targets(text, catalog), key=text.index)
    if len(catalog) != 4:
        raise ValueError("expected_four_lamps")
    other = tuple(n for n in catalog if n not in (first, second))
    return ((first,), (second,), other)


def questions(text, catalog):
    groups = _groups(text, catalog)
    source = {"用户原话": text, "当前房间": list(catalog)}
    rows = [(source.copy(), dict(kind="choice", question=_INTENT, options=["现在操作", "暂缓"]), _PURPOSE)]
    for group in groups:
        label = "和".join(group)
        suffix = (
            "它们没有被点名，只有明确说要把其余灯、全部灯也一起操作时才动它们。" if len(group) > 1 else ""
        )
        question = _ROLE + "本题只问" + label + "。" + suffix
        rows.append((source.copy(), dict(kind="choice", question=question, options=list(_LABELS)), _GOALS))
    return rows


def training_rows(text, catalog, reviewed):
    rows = questions(text, catalog)
    if reviewed == "stop":
        answers = ["stop"] * 4
    else:
        if (
            type(reviewed) is not dict
            or set(reviewed) != set(catalog)
            or any(v not in _GOALS[:3] for v in reviewed.values())
            or set(reviewed.values()) == {"preserve"}
        ):
            raise ValueError("incomplete_room_supervision")
        answers = ["operate"]
        for group in _groups(text, catalog):
            labels = {reviewed[n] for n in group}
            if len(labels) != 1:
                raise ValueError("split_unnamed_group")
            answers.append(labels.pop())
    return [
        dict(state=json.dumps(s, ensure_ascii=False), questions=[q | {"gold": keys.index(a)}])
        for (s, q, keys), a in zip(rows, answers, strict=True)
    ]


def score(text, catalog, score_rows):
    return joint_power.score_batch(catalog, questions(text, catalog), score_rows)


def proposal(text, catalog, ballot):
    rows = questions(text, catalog)
    if (
        type(ballot) is not joint_power.Ballot
        or ballot.digest != joint_power._digest([catalog, rows])
        or type(ballot.elapsed_ms) is not int
        or ballot.elapsed_ms < 0
        or type(ballot.votes) is not tuple
        or len(ballot.votes) != 4
        or any(v is not None and v not in row[2] for v, row in zip(ballot.votes, rows, strict=True))
    ):
        raise ValueError("invalid_role_ballot")
    if any(v in (None, "stop") for v in ballot.votes) or set(ballot.votes[1:]) == {"preserve"}:
        return None
    return {name: v for g, v in zip(_groups(text, catalog), ballot.votes[1:], strict=True) for name in g}
