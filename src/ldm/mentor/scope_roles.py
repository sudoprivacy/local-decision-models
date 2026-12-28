"""Factor lamp power goals into named roles, the rest of the room and direction.

Synthetic experiment only. No authorization inputs, outputs or dispatch.
"""

from . import joint_power, joint_scope

_DIRECTION = (
    "现在要在当前房间执行一次方向相同的开关灯操作吗？选用户明确要求的方向。"
    "只看需要动的灯，保持原样不算相反操作。如果是转述、咨询、举例、写作、等待、预约、带条件、"
    "其他房间、另有要求、方向不一致或要自己猜要动哪盏灯，选暂缓。"
)
_NAMED = (
    "只考虑问题里的这一盏灯。依照整句话，它属于这次要开关的范围吗？"
    "注意区分明确不动的例外、也要一起操作的灯。请忽略当前灯态。"
)
_REST = (
    "房间内还有没被逐一点名的灯。用户有没有明确要求把这些其余的灯也全部开或全部关？"
    "只说一盏灯不动，不能推断为其他的灯全部要动。"
)


def questions(text, catalog):
    groups = joint_scope._scene(text, catalog)
    pair = [groups[key][0] for key in ("a", "b")]
    base = {"用户原话": text, "点名的灯": pair}
    rows = []
    for n in pair:
        rows.append(
            (
                dict(base),
                dict(
                    kind="choice",
                    question=_NAMED + f"本题问的是{n}。",
                    options=[f"要操作{n}", f"{n}保持不变", "不确定"],
                ),
                ("include", "preserve", "stop"),
            )
        )
    rows.extend(
        [
            (
                base,
                dict(
                    kind="choice",
                    question=_REST,
                    options=["未点名的灯全部操作", "未点名的灯全部保持", "不确定"],
                ),
                ("include", "preserve", "stop"),
            ),
            (
                {"用户原话": text},
                dict(kind="choice", question=_DIRECTION, options=["开灯", "关灯", "暂缓"]),
                ("on", "off", "stop"),
            ),
        ]
    )
    return rows


def score(text, catalog, score_rows):
    return joint_power.score_batch(catalog, questions(text, catalog), score_rows)


def proposal(text, catalog, ballot):
    return _decode(text, catalog, ballot, questions(text, catalog))


def _decode(text, catalog, ballot, rows):
    if (
        type(ballot) is not joint_power.Ballot
        or ballot.digest != joint_power._digest([catalog, rows])
        or type(ballot.elapsed_ms) is not int
        or ballot.elapsed_ms < 0
        or type(ballot.votes) is not tuple
        or len(ballot.votes) != len(rows)
        or any(v is not None and v not in row[2] for v, row in zip(ballot.votes, rows, strict=True))
    ):
        raise ValueError("mismatched_role_ballot")
    if any(v in (None, "stop") for v in ballot.votes) or "include" not in ballot.votes[:3]:
        return None
    groups = joint_scope._scene(text, catalog)
    selected = {
        n for k, v in zip(("a", "b", "r"), ballot.votes[:3], strict=True) if v == "include" for n in groups[k]
    }
    return {n: ballot.votes[3] if n in selected else "preserve" for n in catalog}
