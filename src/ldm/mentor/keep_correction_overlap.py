"""Read-only two-frame study. Only the original sentence is available before sampling."""

import json
from concurrent.futures import ThreadPoolExecutor

from . import (
    keep_correction,
    keep_overlap,
    local_teacher,
    nine_wire,
    pair_correction,
    pair_coverage,
    pair_instruction,
    power_review,
)


def begin(text, pool, *, complete=local_teacher._complete):
    """Start the shared prerequisite first. No model can see another answer or the plan."""
    names = tuple(nine_wire.LAMPS)
    first, inventory, timing = pair_correction.questions(text, names)
    contrast = keep_correction._contrast(complete)

    def classify():
        answer = complete(*first)
        proposal = pair_correction.parse(text, names, answer)
        category = json.loads(answer, object_pairs_hook=local_teacher.unique)["性质"]
        return category == "明确更正", answer, proposal

    def ask(prompt, source, schema, limit):
        # Only the scope question depends on the edit classification.
        if prompt == pair_coverage.PROMPT and classification.result()[0]:
            return contrast(prompt, source, schema, limit)
        return complete(prompt, source, schema, limit)

    def blind():
        corrected, original, proposal = classification.result()
        if not corrected:
            return power_review.power_check(text, names, complete)
        with ThreadPoolExecutor(max_workers=1) as checks:
            devices = checks.submit(complete, *inventory)
            conditions = complete(*timing)
            answers = (original, devices.result(), conditions)
        edit, scope, unrestricted = pair_correction.corroborate(text, names, answers)
        if edit is None or edit != proposal or not scope or not unrestricted:
            return None
        vote = power_review.power_check(text, names, contrast)
        if vote != {"target": edit.target, "power": edit.power}:
            return None
        return vote

    classification = pool.submit(classify)
    roles = pool.submit(pair_instruction.evaluate_complete, text, complete=ask)
    return roles, pool.submit(blind), classification


def serve(source, sink):
    keep_overlap.serve(source, sink, begin=begin)
