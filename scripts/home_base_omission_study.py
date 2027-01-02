"""Fit and compare a separate omission panel on offline, named lamp turns.

The comparison chooses its reviewer before planning. It cannot inspect the
outcome of a previous review, authorize a write, or invent a missing step.
"""

import home_base_lamp_scope_audit as scope
import home_base_withdrawal_review as edits
from home_base_prepare import encoded, sha
from home_base_score import score_batch

VERSION = "home.offline.omission-study.v1"
SEEDS = (5111, 6563, 8737)
layout = scope.role.layout


def _features(room, text):
    item = layout.identify(room, text)
    row = edits.numbers.encode(room, text)
    return item.family, row


def corpus(room, examples, held):
    """Exclude both name-swapped cases and collisions in the actual role inputs."""
    if not 4 <= len(examples) <= edits.roles.spans.MAX_ROWS or not 1 <= len(held) <= 4096:
        raise ValueError("invalid_omission_split")
    families, sequences = set(), set()
    for text in held:
        family, row = _features(room, text)
        families.add(family)
        sequences.add(row.sequence.symbols)
    records = []
    for text, label in examples:
        if type(label) is not int or label not in range(4):
            raise ValueError("invalid_omission_label")
        family, row = _features(room, text)
        if family in families or row.sequence.symbols in sequences:
            raise ValueError("repeated_omission_input")
        families.add(family)
        sequences.add(row.sequence.symbols)
        records.append((row, label))
    if {label for _, label in records} != set(range(4)):
        raise ValueError("missing_omission_class")
    return records


def fit(room, examples, held, *, steps=300, size=40, seconds=90):
    """CPU only. Bind the three independent runs to the exact split and fitted state."""
    records = corpus(room, examples, held)
    split = sha(encoded([VERSION, examples, held, size, steps]))
    panel = []
    for seed in SEEDS:
        model, chars = edits.roles.fit(records, seed=seed, steps=steps, size=size, seconds=seconds)
        weights = [(k, sha(t.contiguous().numpy().tobytes())) for k, t in model.state_dict().items()]
        model.withdrawal_version = edits.KIND_VERSION
        model.withdrawal_design = sha(encoded([split, seed, chars, weights]))
        panel.append(model)
    result = tuple(panel)
    edits._check(result, edits.KIND_VERSION)
    return result


def opinions(panel, room, text):
    edits._check(panel, edits.KIND_VERSION)
    _, row = _features(room, text)
    return tuple(edits.roles.choice(model.predict([row])[0]) for model in panel)


def select(panel, room, text, raw, readout, dual):
    """Require original model support and unanimous keep-one evidence. No plan input."""
    entry = layout.identify(room, text)
    questions = layout.audit.final_state_questions(room, text)
    scores = score_batch(questions, lambda _: raw, turn_review=True)
    votes = [v[0] for v in scores["votes"]]
    support = scope.inspect(entry, readout, dual, votes)
    if not support.original_support or len(support.selected) != 1:
        return False
    return opinions(panel, room, text) == (edits.KEEP_ONE,) * 3
