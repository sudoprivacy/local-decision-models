"""Label-free per-lamp questions for an offline four-lamp readout experiment.

The catalog is a list of candidates, never a claim that they were named.
The raw options and features are diagnostic only. There is no dispatch path.
"""

from __future__ import annotations

ROLES = ("absent", "preserve", "level", "on", "off", "stop")
_OPTIONS = (
    "用户没有点名这盏灯",
    "点名这盏灯，明确要求保留原状",
    "立即把这盏灯的亮度设到指定值",
    "立即打开这盏灯",
    "立即关闭这盏灯",
    "点名了但整句不宜直接执行，或缺少明确指令",
)
_QUESTION = (
    "只判断指定对象在用户原话中的作用，其他灯仅作参照。"
    "有延时、条件、举例、撤销、询问或任何对象的要求不明确时，点名的灯均选最后一项。"
    "点名要求保持的灯也属于句中对象。"
)


def questions(text, catalog):
    if type(text) is not str or not text.strip() or len(text) > 300:
        raise ValueError("invalid_turn")
    if (
        type(catalog) is not tuple
        or len(catalog) != 4
        or any(type(name) is not str or not name.strip() or len(name) > 24 for name in catalog)
        or len(set(catalog)) != 4
    ):
        raise ValueError("invalid_lamp_catalog")
    return [
        (
            {"用户原话": text, "候选灯具": list(catalog), "指定对象": name},
            dict(kind="choice", question=_QUESTION, options=list(_OPTIONS)),
        )
        for name in catalog
    ]
