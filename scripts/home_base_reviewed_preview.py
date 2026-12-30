"""One local model batch and a single reviewed, offline advice result.

Supply a trusted local scorer and already verified, frozen review models.
The caller retains the original snapshot and all credentials. There is no
dispatch interface and no training label in the scoring or review inputs.
"""

from copy import deepcopy
from time import monotonic_ns

import home_base_checkpoint_compare as audit
import home_base_review_compare as review
import home_base_turn as turn
from home_base_grade import _evaluate
from home_base_prepare import encoded, sha
from home_base_score import score_batch

from ldm.home_base_yeelight import _step

VERSION = "home.offline.reviewed-preview.v1"


def build(score, heads, referee, *, original_place, paired_place, scope, power, check_count=False):
    """Use the same local, whole-plan checks as the paired trace comparison."""
    compare = review.build(
        heads,
        referee,
        original_place=original_place,
        paired_place=paired_place,
        scope=scope,
        power=power,
        check_opposite=True,
        check_count=check_count,
    )

    def preview(record):
        source = deepcopy(record)
        room = review.place.channel._input(source)
        text = source["text"]
        key = turn.binding(room, text)
        digest = sha(encoded(source))
        questions = turn.questions(room, text)
        trace = score_batch(questions, score, turn_review=True)
        start = monotonic_ns()
        raw = _evaluate(room, text, questions, trace, interface=turn)
        frozen = encoded(trace)
        result = compare(source, trace)
        if (
            sha(encoded(source)) != digest
            or sha(encoded(record)) != digest
            or encoded(trace) != frozen
            or turn.binding(room, text) != key
        ):
            raise ValueError("review_input_changed")
        if (
            type(result) is not review.Comparison
            or result.raw != raw
            or not audit._allowed_draft(room, text, questions, trace, raw, result.draft)
            or result.candidate not in (result.draft, review.STOP)
        ):
            raise ValueError("inconsistent_review")
        final = result.candidate
        return dict(
            trial=VERSION,
            record=digest,
            review_ms=(monotonic_ns() - start) / 1e6,
            plan=dict(
                schema=turn.VERSION,
                mode="advice",
                executed=False,
                request_binding=key,
                route=final.route,
                steps=[_step(*item) for item in final.steps],
                preserve=list(final.preserve),
                inference_ms=trace["ms"],
            ),
        )

    return preview
