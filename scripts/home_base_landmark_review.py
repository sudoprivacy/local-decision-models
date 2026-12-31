"""Offline choice of an omission reviewer for two distinct named lamps.

Both reviewers must be restored from pinned weights by the caller. This
comparison reads no device state or expected answer, and returns no action.
The selected arm must still run the entire original planning pipeline.
"""

from enum import Enum

import home_base_place_targets as place
import home_base_target_spans as spans
import torch
from home_base_review_compare import _panel
from home_base_span_replay import _check_weights

VERSION = "home.offline.landmark-review.v1"
_CONTEXT = 0.90
_EXTRA = 0.98


class Arm(Enum):
    ORIGINAL = "original"
    LANDMARK = "landmark"


def _frozen(net):
    if type(net) is not spans.Tagger or net.training or net.lookup != spans.table(tuple(net.lookup)):
        raise ValueError("expected_frozen_omission_model")
    return _check_weights(net.state_dict(), tuple(net.lookup))


def _select(row, prior, probabilities):
    if probabilities.shape != (len(row.symbols), 3) or not probabilities.isfinite().all().item():
        raise ValueError("invalid_landmark_scores")
    extra = probabilities[:, spans.EXTRA].tolist()
    if not prior:
        # A second reviewer may detect a missed action anywhere in the request.
        # A registered name is masked in both networks.
        if any(p > _EXTRA and not spans._known(ch) for p, ch in zip(extra, row.symbols, strict=True)):
            return Arm.LANDMARK
        return Arm.ORIGINAL
    if spans.segments(row, extra):
        return Arm.ORIGINAL
    # Recheck every character previously attributed to a missing device.
    # A high score for one mention cannot clear a second, uncertain mention.
    support = probabilities[:, spans.CONTEXT].tolist()
    for left, right in prior:
        scores = [p for p, (lo, hi) in zip(support, row.offsets, strict=True) if left <= lo and hi <= right]
        if len(scores) != right - left or not scores or min(scores) < _CONTEXT:
            return Arm.ORIGINAL
    return Arm.LANDMARK


def build(original, specialist, locations):
    """Freeze both reviewers once. An undecided second opinion changes nothing."""
    first, second = _frozen(original), _frozen(specialist)
    _panel(locations)
    panel = tuple(_frozen(model) for model in locations)
    if not first.lookup.keys() <= second.lookup.keys() or (
        first.lookup == second.lookup
        and all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters(), strict=True))
    ):
        raise ValueError("expected_distinct_landmark_specialist")

    @torch.inference_mode()
    def choose(room, text):
        row = spans.encode(room, text)
        devices = [d for _, _, d in spans.h._reference_spans(room.devices, text)]
        if len(devices) != 2 or devices[0] == devices[1] or any(d.kind != "lamp" for d in devices):
            return Arm.ORIGINAL
        (prior,) = first.predict([row])
        (probabilities,) = second(*spans.batch([row], second.lookup)).softmax(-1)
        arm = _select(row, prior, probabilities)
        if prior and arm is Arm.LANDMARK:
            # Reconsider an alarm only with affirmative location evidence for
            # both mentions and the complete request, including preserved lamps.
            example = place.encode(room, text)
            if len(example.positions) != 2 or any(
                place.predict(net, [example])[0] != (place.HERE,) * 3 for net in panel
            ):
                return Arm.ORIGINAL
        return arm

    return choose
