"""Compare Kelvin prompts using the same isolated DGX scorer and employee utterance."""

from unittest.mock import patch

import home_room_kelvin as kelvin
from home_room_kelvin import kelvin_mentions


def quantity_context(text, name):
    return {"员工原话": text, "灯": name, "原话中的色温数值": [
        {"原文": literal, "开尔文": value} for literal, value in kelvin_mentions(text)
    ]}


def endpoint_mode(text, name):
    state = quantity_context(text, name)
    return state, "对于这盏灯，员工现在给出的指令是哪一种？请考虑整句。", {
        "set": "现在把灯的色温调到指定读数，完成后就是这个色温。",
        "delta": "现在把色温调高或调低一个差值，最终读数另算。",
        "other": "现在要做的是别的操作，色温只是描述设备或条件。",
        "passive": "现在没有明确的调色温指令，例如询问、讲解、转述或将来才做。",
    }


def endpoint_direction(text, name):
    state = quantity_context(text, name)
    return state, "员工原文怎样描述这次数值和色温的关系？", {
        "set": "数值是要达到的色温，没有限定只能升高或只能降低。",
        "lower": "数值是要达到的色温，且明确要求降低到该色温。",
        "raise": "数值是要达到的色温，且明确要求升高到该色温。",
        "delta": "数值是增加或减少的幅度。",
        "other": "色温和数值只是背景，这次要操作的是别的事。",
        "passive": "没有一个明确要求现在执行的目标。",
    }


def worked_example(text, name):
    state = quantity_context(text, name)
    state["单位示例"] = {
        "终值": "原来 5800 K，调低到 2800 K，最后是 2800 K。",
        "改变量": "原来 5800 K，调低 2800 K，最后是 3000 K。",
    }
    return state, "按员工的整句话填写操作单：这个数字是最后的仪表读数，还是变化量？", {
        "delta": "加减的数量。最终读数是原数加或减它，不能把这个量直接设进去。",
        "lower": "最终读数，并且只许往较低的方向到达该数。",
        "raise": "最终读数，并且只许往较高的方向到达该数。",
        "set": "最终读数，直接设成此值，没有限定方向。",
        "other": "只用于描述、指认或筛选设备，真正要执行的另有其事。",
        "passive": "当前没有唯一且要立即执行的终值。",
    }


def arithmetic_relation(text, name):
    state = quantity_context(text, name)
    return state, "选择能完整转述员工原意的等价操作。读数 x 指原话中的色温数字。", {
        "delta": "结果 = 原读数 + x 或原读数 − x；x 表示调节幅度。",
        "set": "结果 = x；这句话直接给出目标，没有限制调节方向。",
        "lower": "结果 = x，并明确要求目标不高于原读数。",
        "raise": "结果 = x，并明确要求目标不低于原读数。",
        "passive": "眼下不该这样调节，或缺少唯一目标。",
        "other": "要执行别的动作；x 是状态或条件。",
    }


def score(scorer, text, snapshot, variant):
    """Evaluate one room request in a dedicated, single-threaded model process without dispatch."""
    if variant == "literal":
        return scorer.observed_room(text, snapshot)
    if variant == "annotated":
        def annotate(builder):
            def question(raw, name):
                state, prompt, choices = builder(raw, name)
                return {**quantity_context(raw, name), **state}, prompt, choices
            return question
        first = annotate(kelvin.kelvin_mode_question)
        second = annotate(kelvin.kelvin_meaning_question)
    else:
        first = endpoint_mode
        second = {"role": endpoint_direction, "contrast": worked_example, "formula": arithmetic_relation}[variant]
    with patch.object(kelvin, "kelvin_mode_question", first), patch.object(kelvin, "kelvin_meaning_question", second):
        return scorer.observed_room(text, snapshot)
