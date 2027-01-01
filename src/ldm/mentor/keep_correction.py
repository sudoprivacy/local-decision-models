"""Isolated comparison of corrected requests. No access to the proposed plan or to an executor."""

import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from . import (
    keep_review,
    local_teacher,
    native_power,
    nine_wire,
    pair_correction,
    pair_coverage,
    pair_instruction,
    power_review,
)

_POWER = """
请区分改口与分步。统计需要让灯实际发生的变化，不能靠开关词的个数计数。说话时收回一个方向、改成相反方向，原先的说法从未要求落实。被收回的动作计零。另一盏明确要求原状不动也计零。只有整句最终仍要求立即完成一盏灯的一个开关时，才选立即单灯开关。
例如「床头灯开，哎我说反了要关，吊灯照旧」选立即单灯开关，立即关闭床头灯。「别碰壁灯，台灯关，哦更正一下是开」选立即单灯开关，立即开启台灯。
对比「先让床头灯亮一会儿，再关，吊灯照旧」要真实经历两种状态，选多项操作。「等大家到齐，吊灯开，口误是关」仍要等，选有条件或定时。「壁灯开，不对关，算了别做了」已撤销。引用、教学、陈述过去的改口不算本人的操作委托。"""
_SCOPE = """
以更正后的完整要求为准。用户在说话过程中改正自己的口误，旧方向就作废。真正要求经历先后两种状态则不能只做最后的动作，选其他。更正后还有条件、时机、额外任务时也选其他。
「壁灯先别碰，台灯点亮，啊不，应该关掉」只关台灯，壁灯保持，选保留。
「关台灯，我讲错了，是打开；床头灯照旧」只开台灯，床头灯保持，选保留。
「先开壁灯，然后关掉，台灯别动」和「没人时开吊灯，不对，关吊灯，台灯别动」都选其他。"""


def _contrast(complete):
    """Only change the two questions that count effects. No hints about the expected answer."""

    def ask(prompt, source, schema, limit):
        if prompt == pair_coverage.PROMPT:
            prompt += _SCOPE
        elif prompt.startswith(power_review.POWER_REVIEW):
            prompt = prompt.replace(power_review.POWER_REVIEW, power_review.POWER_REVIEW + _POWER, 1)
        return complete(prompt, source, schema, limit)

    return ask


def evaluate(data, *, complete=local_teacher._complete):
    """Choose the question variant once, before reviewing. A veto never triggers another attempt."""
    start = perf_counter()
    request = keep_review._request(data)
    binding = native_power._binding(data)
    text = request["text"]
    names = tuple(nine_wire.LAMPS)
    first, inventory, timing = pair_correction.questions(text, names)
    original = complete(*first)
    proposal = pair_correction.parse(text, names, original)
    category = json.loads(original, object_pairs_hook=local_teacher.unique)["性质"]
    if native_power._binding(data) != binding:
        raise ValueError("changed_review_request")
    if category != "明确更正":
        return keep_review._evaluate(data, native_power.pair_opinion, started=start)

    # An ambiguous or unsupported correction cannot use either the old or the new vote.
    # Retain the same protected target, place, purpose, order and alias checks.
    with ThreadPoolExecutor(max_workers=2) as pool:
        devices = pool.submit(complete, *inventory)
        conditions = pool.submit(complete, *timing)
        answers = (original, devices.result(), conditions.result())
    edit, scope, unrestricted = pair_correction.corroborate(text, names, answers)
    if native_power._binding(data) != binding or edit != proposal:
        raise ValueError("changed_review_request")
    ask = _contrast(complete)

    def paired(raw):
        return pair_instruction.evaluate_complete(raw, complete=ask)

    def blind(raw):
        if edit is None or not scope or not unrestricted:
            return None
        vote = power_review.power_check(raw, names, ask)
        if vote != {"target": edit.target, "power": edit.power}:
            return None
        return vote

    return keep_review._evaluate(
        data, lambda req: native_power._pair_opinion(req, paired), blind_check=blind, started=start
    )


def serve(source, sink):
    keep_review.serve(source, sink, review=evaluate)
