"""Build labelled ms-swift examples using the same two prompts as recovery inference."""

import json

from home_recovery_review import recovery_proposal


def recovery_training_rows(text, devices, completed, latest, choice):
    """An explicit lamp choice is its room label, even when no receipt can be applied."""
    lookup = {device["label"]: index for index, device in enumerate(devices)}
    gold = lookup.get(choice, choice)
    rows = []

    def capture(state, question, candidates):
        if gold not in candidates:
            raise ValueError("label is missing from the recovery question")
        rows.append({
            "state": json.dumps(state, ensure_ascii=False, allow_nan=False),
            "questions": [{"kind": "choice", "question": question,
                           "options": list(candidates.values()), "gold": list(candidates).index(gold)}],
        })
        return gold, 0

    recovery_proposal(text, devices, completed, latest, capture)
    return rows
