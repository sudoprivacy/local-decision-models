"""Generate label-free option rows for bounded, synthetic lighting experiments.

Questions are independently scored in a single batch for all named targets.
The caller owns the offline, reviewed labels and scores the whole proposal.
"""

from __future__ import annotations

import json
import re

_FIXED = {"preserve": "本句不操作这盏灯", "on": "立即开灯", "off": "立即关灯", "read": "只查询开关状态"}
_VALUE = re.compile(r"(?<![\d.+\-])([1-9][0-9]{0,4})(%|秒)")


def questions(text: str, names: tuple[str, ...], *, reverse=False):
    if not names or not all(names) or len(names) != len(set(names)):
        raise ValueError("invalid_catalog")
    if any(x in y for x in names for y in names if x != y):
        raise ValueError("ambiguous_catalog")
    targets = [n for n in names if n in text]
    if not 1 <= len(targets) <= 2 or len(text) > 300:
        raise ValueError("unsupported_scope")
    options = dict(_FIXED)
    for match in _VALUE.finditer(text):
        n, unit = match.groups()
        if unit == "%" and int(n) <= 100:
            options["bright:" + n] = "把亮度调到" + n + "%"
        elif unit == "秒" and int(n) <= 86400:
            options["delay_on:" + n] = n + "秒后开灯"
            options["delay_off:" + n] = n + "秒后关灯"
        else:
            raise ValueError("invalid_parameter")
    if len(options) > 8:
        raise ValueError("too_many_parameters")
    keys = tuple(reversed(options) if reverse else options)
    inventory = list(reversed(names) if reverse else names)
    return [
        (
            {"原话": text, "房间灯具": inventory, "指定灯具": target},
            {
                "kind": "choice",
                "question": "根据整句，用户对指定灯具的要求是什么？不要执行被否定的操作、教程或示例。",
                "options": [options[k] for k in keys],
            },
            keys,
        )
        for target in targets
    ]


def training_rows(text, names, reviewed_plan):
    """Pair a reviewed synthetic paraphrase with its server-owned plan after question generation.

    Every mentioned target must have a label, including preserve. Never accept
    model-provided device IDs, option indices or substitutions for missing labels.
    """
    rows = []
    for reverse in (False, True):
        batch = questions(text, names, reverse=reverse)
        if {s["指定灯具"] for s, _, _ in batch} != set(reviewed_plan):
            raise ValueError("incomplete_supervision")
        for state, question, codes in batch:
            choice = reviewed_plan[state["指定灯具"]]
            if choice not in codes:
                raise ValueError("unsupported_label")
            rows.append(
                {
                    "state": json.dumps(state, ensure_ascii=False),
                    "questions": [question | {"gold": codes.index(choice)}],
                }
            )
    return rows
