"""Private, offline observation of an existing counted two-lamp scoring batch.

Only the first (intent) and last (scope) features are copied. They never
appear in a plan or scoring receipt. No labels enter the forward pass.
"""

from __future__ import annotations

import home_base_counted_pair as counted
import home_base_scope_prompt_replay as replay
from home_base_features import _capture

VERSION = "home.offline.pair_speech.v1"
ARM = "level_counts"


def observe_pair(head, room, text, score):
    """Score once, verifying the batch and removing the hook even on failure."""
    batch = counted.questions(room, text, arm=ARM)
    if len(batch) != 4:
        raise ValueError("expected_four_questions")
    sizes = tuple(len(row["question"]["options"]) for row in batch)
    seen = []

    def read(module, args):
        if module is not head or seen:
            raise ValueError("unexpected_multiple_forwards")
        vectors = _capture(module, args, sizes)
        seen.append(vectors[[0, 3]].clone())

    handle = head.register_forward_pre_hook(read)
    try:
        trace = replay.probe(room, text, ARM, score)
        if len(seen) != 1:
            raise ValueError("missing_readout")
    finally:
        handle.remove()
    replay.checked_decision(room, text, ARM, trace)
    return trace, seen[0]
