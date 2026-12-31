"""Opt-in wire format for the original-language part of the local pair review.

Require a model-authored label for every registered light, including the ones
not mentioned. Expand the labels before the ordinary scope, purpose, coverage
and independent alias checks. No recovery through another format on failure.
"""

import json
import re

from . import local_teacher, nine_wire, pair_coverage, pair_review

_ROLES = dict(zip("无开关留疑调", ("未提及", "打开", "关闭", "保持", "不明", "设亮度"), strict=True))
_SUFFIX = (
    "\n逐灯按登记顺序逐一写出灯名和一个字的角色。无=未提及，开=打开，关=关闭，留=保持，疑=不明，调=设亮度。"
)


def _original(complete, prompt, source, schema, limit):
    names = list(nine_wire.LAMPS)
    props = schema["properties"]
    if (
        list(props) != ["涉及设备", "形式", *names]
        or any(props[n] != {"type": "string", "enum": list(_ROLES.values())} for n in names)
        or json.loads(source, object_pairs_hook=local_teacher.unique)["登记灯具"] != names
    ):
        raise ValueError("unexpected_pair_catalog")
    # Repeat names literally. A positional role array can silently swap two lights.
    pattern = "".join(re.escape(name) + "[" + "".join(_ROLES) + "]" for name in names)
    shape = {k: props[k] for k in ("涉及设备", "形式")}
    shape["逐灯"] = {"type": "string", "pattern": "^" + pattern + "$"}
    compact = dict(type="object", properties=shape, required=list(shape), additionalProperties=False)
    raw = complete(prompt + _SUFFIX, source, compact, limit)
    answer = json.loads(raw, object_pairs_hook=local_teacher.unique)
    if type(answer) is not dict or set(answer) != set(shape):
        raise ValueError("invalid_pair_fields")
    labels = answer.pop("逐灯")
    if type(labels) is not str or not re.fullmatch(pattern, labels):
        raise ValueError("invalid_pair_labels")
    for name in names:
        answer[name] = _ROLES[labels[len(name)]]
        labels = labels[len(name) + 1 :]
    return json.dumps(answer)


def evaluate_complete(
    text, *, score=nine_wire._score, complete=local_teacher._complete, roles=local_teacher.suggest
):
    """Only change the output representation of one question in the sealed comparison worker."""

    def ask(prompt, source, schema, limit):
        if prompt == pair_review.PROMPT + pair_coverage.PAIR_CLARIFICATION:
            return _original(complete, prompt, source, schema, limit)
        return complete(prompt, source, schema, limit)

    return pair_review.evaluate_complete(text, score=score, complete=ask, roles=roles)
