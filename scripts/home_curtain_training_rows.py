"""Build MS-SWIFT choice rows from the same questions used for curtain inference."""

import json

from home_curtain_position_review import review_curtain_request


def training_rows(text, observation, positions, intent, goal, *, reverse=False):
    """A request for an unregistered absolute value has intent "move" and goal None."""
    if intent != "move" and goal is not None:
        raise ValueError("only a movement instruction has a target position")
    if goal is not None and type(goal) is not int:
        raise ValueError("expected a whole percentage or None")
    rows = []

    def record(state, question, options, *, require_full_input):
        label = goal if rows else intent
        index = options.index(label)
        rows.append({
            "state": json.dumps(state, ensure_ascii=False, allow_nan=False),
            "questions": [{"kind": "choice", **question, "gold": index}],
        })
        return label, 0

    review_curtain_request(record, text, observation, positions, reverse=reverse)
    return rows
