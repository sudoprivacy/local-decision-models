"""Synthetic scope experiment for two mentioned lamps in a larger room.

Every option binds an exact subset of the catalog. Unmentioned lamps may
only be selected together. No current power, handles or authority are inputs.
"""

from . import joint_power

_SCOPE = (
    "本次要设定电源的是哪几盏灯？只看现在明确要求改变的对象，不能把所有提到的名字都当作操作对象。"
    "某盏不用调，不能推断为要操作房间里所有其他灯。要操作没点名的灯，必须明确要求其余灯或全部灯也参与。"
)
_LIMITS = (
    "若要求等待、约定时间、附带条件、还有别的要求、各灯方向不同、仅举例、咨询、转述、否定整件事、"
    "提到其他地点或意思不清，选不操作。"
)
_DIRECTION = "现在是否明确要求开灯或关灯？只判断被要求改变的灯的统一方向。"
_STOP = "不操作"
_KEYS = ("a", "b", "ab", "r", "ar", "br", "abr")
_ORDERS = (_KEYS, ("br", "ar", "b", "abr", "r", "a", "ab"))


def _scene(text, catalog):
    a, b = joint_power._targets(text, catalog)
    rest = tuple(n for n in catalog if n not in (a, b))
    if not rest:
        raise ValueError("expected_larger_room")
    return {"a": (a,), "b": (b,), "r": rest}


def _options(scene, reverse):
    a, b = scene["a"][0], scene["b"][0]
    names = (b, a) if reverse else (a, b)
    pair = "和".join(names)
    return {
        "a": f"只选{a}，{b}和未点名灯都不动",
        "b": f"只选{b}，{a}和未点名灯都不动",
        "ab": f"仅选{pair}，未点名灯不动",
        "r": f"排除{pair}，选择其余全部灯",
        "ar": f"只排除{b}，选择{a}和所有未点名灯",
        "br": f"只排除{a}，选择{b}和所有未点名灯",
        "abr": "选房间里所有灯，没有例外",
    }


def questions(text, catalog, *, joint):
    """Contrast a complete choice with a separate scope and direction in one batch."""
    scene = _scene(text, catalog)
    rows = []
    for index, order in enumerate(_ORDERS):
        options = _options(scene, index)
        names = list(reversed(catalog)) if index else list(catalog)
        state = {"用户原话": text, "登记灯具": names}
        if joint:
            prompt = _SCOPE + "选出范围和方向都正确的完整计划。" + _LIMITS
            pairs = [
                (key + action, label + "，" + options[key])
                for key in order
                for action, label in (("+", "开灯"), ("-", "关灯"))
            ]
        else:
            prompt = _SCOPE + "此题只选范围，不区分开还是关。" + _LIMITS
            pairs = [(key, options[key]) for key in order]
        pairs.insert(0 if index else len(pairs), ("stop", _STOP))
        rows.append(
            (
                state,
                dict(kind="choice", question=prompt, options=[v for _, v in pairs]),
                tuple(k for k, _ in pairs),
            )
        )
    if not joint:
        rows.append(
            (
                {"用户原话": text},
                dict(kind="choice", question=_DIRECTION + _LIMITS, options=["开灯", "关灯", _STOP]),
                ("+", "-", "stop"),
            )
        )
    return rows


def score(text, catalog, score_rows, *, joint):
    rows = questions(text, catalog, joint=joint)
    return joint_power.score_batch(catalog, rows, score_rows)


def proposal(text, catalog, ballot, *, joint):
    rows = questions(text, catalog, joint=joint)
    if (
        type(ballot) is not joint_power.Ballot
        or ballot.digest != joint_power._digest([catalog, rows])
        or type(ballot.elapsed_ms) is not int
        or ballot.elapsed_ms < 0
        or type(ballot.votes) is not tuple
        or len(ballot.votes) != len(rows)
        or any(v is not None and v not in row[2] for v, row in zip(ballot.votes, rows, strict=True))
    ):
        raise ValueError("mismatched_scope_ballot")
    first, second, *direction = ballot.votes
    if first != second or any(x in (None, "stop") for x in ballot.votes):
        return None
    group, action = (first[:-1], first[-1]) if joint else (first, direction[0])
    mapping = _scene(text, catalog)
    scope = {name for key in group for name in mapping[key]}
    return {name: ("on" if action == "+" else "off") if name in scope else "preserve" for name in catalog}
