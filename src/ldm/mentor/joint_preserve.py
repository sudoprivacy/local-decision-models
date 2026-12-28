"""Offline joint 9B task for one immediate power goal and one explicit preservation.

The choices describe the requested effects before looking at any current state.
No instruction can grant an identity, schedule, or write permission here.
"""

import json

from . import joint_power

_ORDERS = (("+=", "-=", "=+", "=-", "stop"), ("=-", "stop", "+=", "=+", "-="))
_GOALS = {"+": "on", "-": "off", "=": "preserve"}
_QUESTION = (
    "哪一项完整表达用户原话？只接受立即打开或关闭一盏灯，同时明确另一盏不作改动。"
    "保持原样意味着无论原来亮灭都不要碰，要求保持亮着或关着不算原样。"
    "如果是转述、提问、举例、别的房间、定时、先后、还有其他要求或不明确，选择不执行。"
)


def questions(text, catalog):
    pair = joint_power._targets(text, catalog)
    if "其余要求" in pair:
        raise ValueError("ambiguous_catalog")
    rows = []
    for names, codes in zip((pair, pair[::-1]), _ORDERS, strict=True):
        options = []
        for code in codes:
            if code == "stop":
                options.append("不执行这组操作")
                continue
            roles = dict(zip(pair, code, strict=True))
            effects = {"+": "打开", "-": "关闭", "=": "保持原样不调整"}
            options.append("，".join(effects[roles[name]] + name for name in names))
        state = {"用户原话": text, "两盏灯": list(names)}
        rows.append((state, dict(kind="choice", question=_QUESTION, options=options), codes))
    return rows


def training_rows(text, catalog, reviewed):
    rows = questions(text, catalog)
    pair = rows[0][0]["两盏灯"]
    if reviewed == "stop":
        answer = "stop"
    elif type(reviewed) is dict and set(reviewed) == set(pair):
        valid = [c for c in _ORDERS[0][:-1] if [_GOALS[k] for k in c] == [reviewed[n] for n in pair]]
        if len(valid) != 1:
            raise ValueError("expected_power_and_preserve")
        answer = valid[0]
    else:
        raise ValueError("incomplete_supervision")
    return [
        {
            "state": json.dumps(state, ensure_ascii=False),
            "questions": [question | {"gold": codes.index(answer)}],
        }
        for state, question, codes in rows
    ]


def score(text, catalog, score_rows):
    return joint_power.score_views(catalog, questions(text, catalog), score_rows)


def proposal(text, catalog, ballot):
    rows = questions(text, catalog)
    if (
        type(ballot) is not joint_power.Ballot
        or ballot.digest != joint_power._digest([catalog, rows])
        or type(ballot.elapsed_ms) is not int
        or ballot.elapsed_ms < 0
        or type(ballot.votes) is not tuple
        or len(ballot.votes) != 2
    ):
        raise ValueError("mismatched_ballot")
    first, second = ballot.votes
    if first != second or first not in _ORDERS[0][:-1]:
        return None
    return {name: _GOALS[c] for name, c in zip(rows[0][0]["两盏灯"], first, strict=True)}


def compare(text, catalog, ballot, independent):
    """Measure agreement with a blind local review, never permission to dispatch.

    The reviewer sees the utterance only. Its two plans must name both lamps
    independently, including the one which must keep its initial state.
    """
    goals = proposal(text, catalog, ballot)
    if goals is None:
        return None
    evidence = independent(text)
    if type(evidence) is not dict or set(evidence) != {
        "power",
        "roles",
        "when",
        "inventory",
        "named",
        "alias",
    }:
        return None
    if not all(evidence[k] is True for k in ("roles", "when", "inventory")):
        return None
    target = next(n for n, action in goals.items() if action != "preserve")
    other = next(n for n in goals if n != target)
    power = evidence["power"]
    if (
        type(power) is not dict
        or set(power) != {"target", "power"}
        or power["target"] != target
        or power["power"] is not (goals[target] == "on")
    ):
        return None
    named = {target: "打开" if power["power"] else "关闭", other: "保持", "其余要求": "无"}
    alias = {
        "步骤": [{"设备": target, "动作": goals[target], "值": None}],
        "保持原状": [other],
    }
    return goals if evidence["named"] == named and evidence["alias"] == alias else None


_CONTEXT = """只做中文语句分类。X和Y各代替一个完整物件名称，所有其他汉字保留本义。请找出除了调整其中一个物件、保留另一个之外，还有什么要求。只选一类。
普通：直接要求现在调整。礼貌问法、顺便、一起、先不动其中一个、另一个不用调整都属普通。
范围：物件前后有地点、方位、空间描述。名词紧挨X或Y也可能是地点。
时机：指定时段、期限、等待、条件或先后。
暂缓：要求先不做整件事，撤销、咨询、记录、引用、推测或描述。
额外：还涉及别的东西，或其他要求。不确定也选额外。
「X替我亮一下，Y不用调」普通。「Y别改，能把X打开吗」普通。「把书房X调亮，Y就这样」范围。「X开一下，楼下Y照旧」范围。「周末X调亮，Y不要开」时机。「X开，Y照旧，先不做」暂缓。「X和电视打开，Y算了」额外。"""


def context_vote(text, catalog, complete):
    """Mask only registered names. The rest of the turn must stay on this machine."""
    from . import pair_coverage

    first, second = joint_power._targets(text, catalog)
    if "X" in text or "Y" in text:
        raise ValueError("ambiguous_alias")
    source = text.replace(first, "X").replace(second, "Y")
    return pair_coverage._category(source, complete, _CONTEXT, ["普通", "范围", "时机", "暂缓", "额外"])


def compare_context(text, catalog, ballot, independent, complete):
    """Apply the extra veto only to plans that already passed the blind review."""
    matched = compare(text, catalog, ballot, independent)
    if matched is None or context_vote(text, catalog, complete) != "普通":
        return None
    return matched
