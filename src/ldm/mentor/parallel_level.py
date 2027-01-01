"""Speculate exactly one hidden name vote for a local pair study.

No plan, alias, room state or proposed action is passed to the worker.
The ordinary named-level reviewer still builds and validates its own question.
No cross-request cache and no second attempt if the question or answer differs.
"""

import json

from . import named_level, nine_wire


def schedule(pool, text, complete):
    if "%" not in text and "％" not in text:
        return complete
    names = sorted((n for n in nine_wire.LAMPS if n in text), key=text.index, reverse=True)
    if len(names) != 2:
        raise ValueError("expected_named_pair")
    choices = [*named_level.LABELS.values(), "不明"]
    shape = dict(
        type="object",
        required=names,
        additionalProperties=False,
        properties={n: dict(type="string", enum=choices) for n in names},
    )
    source = json.dumps({"灯具": names, "原话": text}, ensure_ascii=False)
    request = (named_level.PROMPT, source, shape, 56)
    # Keep key order in the binding. A re-ordered schema can change the answer.
    binding = json.dumps(request, ensure_ascii=False)
    vote = pool.submit(complete, *request)

    def receive(*args):
        if json.dumps(args, ensure_ascii=False) != binding:
            raise ValueError("unexpected_named_question")
        return vote.result()

    return receive
