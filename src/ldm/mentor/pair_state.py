"""Extra local veto for a two-lamp plan that proposes leaving one lamp alone.

Ask about that lamp without disclosing the proposed operation or its current
state. A veto cannot add a missing step, change a goal, or authorize a write.
"""

import json

from . import local_teacher, nine_wire, pair_review

PROMPT = """指定灯具本来的开关状态未知。请根据原话判断用户对这盏灯的意图。
 要开：要求最终亮着。即使一开始不亮也要点亮。
 要关：要求最终灭着。即使一开始亮着也要熄灭。
 原样：明确不让动、不用调整、不要去开或关、保持原状或不作操作。此时不论它原先开或关都必须尊重原有状态。
 不明：不清楚、只提问、陈述、要求其他动作。
 例如“壁灯就照旧，台灯要开着”，问壁灯则选原样，问台灯则选要开。"""
LABELS = ("要开", "要关", "原样", "不明")


def _judge(text, name, complete):
    if name not in nine_wire.LAMPS or name not in text:
        raise ValueError("unknown_state_target")
    field = "对" + name + "的要求"
    schema = dict(
        type="object",
        additionalProperties=False,
        required=[field],
        properties={field: dict(type="string", enum=list(LABELS))},
    )
    source = f"原话：{text}\n只回答关于「{name}」的问题。"
    result = json.loads(complete(PROMPT, source, schema, 42), object_pairs_hook=local_teacher.unique)
    if type(result) is not dict or set(result) != {field} or result[field] not in LABELS:
        raise ValueError("invalid_state_review")
    return result[field]


def evaluate_complete(text, *, complete=local_teacher._complete, **options):
    evidence = pair_review.evaluate_complete(text, complete=complete, **options)
    for name, goal in evidence.get("goals", {}).items():
        if goal["op"] == "preserve" and _judge(text, name, complete) != "原样":
            return {"source": pair_review.SOURCE, "reason": "incomplete"}
    return evidence
