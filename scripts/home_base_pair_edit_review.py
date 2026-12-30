"""Require independent evidence for the identity of a withdrawn lamp, offline.

This is a separate decoder of the original three language features. It has no
path to take a withheld plan as input, replace a prior receipt or reach devices.
"""

from dataclasses import dataclass
from time import monotonic_ns

import home_base_pair_edits as edits
import home_base_withdrawal_review as review

VERSION = "home.offline.pair-edit-review.v1"


def _vote(panel):
    if (
        type(panel) is not tuple
        or len(panel) != 3
        or any(v is not None and (type(v) is not int or not 0 <= v <= 3) for v in panel)
    ):
        raise ValueError("invalid_edit_panel")
    return next((v for v in range(4) if panel.count(v) >= 2), None)


def _select(out, combined, remaining, kinds, orders):
    kind, order = _vote(kinds), _vote(orders)
    if out.scope != "now":
        return out.scope
    if kind == review.INACTIVE or order == review.OTHER:
        return None
    ordinal = (review.RETRACT_FIRST, review.RETRACT_SECOND)
    if kind == review.RETRACT_ONE or order in ordinal:
        if kind != review.RETRACT_ONE or order not in ordinal:
            return None
        # Both target heads must independently request the same active power state.
        keep = 1 - ordinal.index(order)
        goal = combined[keep]
        if goal not in ("on", "off") or goal != remaining[keep]:
            return None
        return ("withdraw", goal) if keep == 1 else (goal, "withdraw")
    agreed = out.agreed()
    return None if agreed is None or "withdraw" in agreed else agreed


@dataclass(frozen=True, repr=False)
class Reviewer:
    model: edits.Model
    kinds: tuple
    orders: tuple

    def __post_init__(self):
        if type(self.model) is not edits.Model:
            raise ValueError("invalid_pair_edit_model")
        review._check(self.kinds, review.KIND_VERSION)
        review._check(self.orders, review.VERSION)

    def preview(self, room, text, record, *, contract, registered_rooms=()):
        if type(registered_rooms) not in (tuple, list):
            raise ValueError("invalid_site_rooms")
        start = monotonic_ns()
        model = self.model
        _, x = edits.replay.checked(room, text, record, width=model.scope.center.numel())
        x = x.double()
        out = model.predict(x.unsqueeze(0), contract=contract)[0]
        selected = out.scope
        if selected == "now":
            row = review.numbers.encode(room, text)

            def panel(nets):
                return tuple(review.roles.choice(net.predict([row])[0]) for net in nets)

            def decode(head, options):
                return tuple(edits.ridge._select(head._scores(x[1:]), options))

            selected = _select(
                out,
                decode(model.joint, edits.GOALS),
                decode(model.remaining, edits.ridge.GOALS),
                panel(self.kinds),
                panel(self.orders),
            )
        receipt = edits._preview(room, text, selected, record["scores"][0]["ms"], tuple(registered_rooms))
        return dict(receipt, trial=VERSION, review_ms=(monotonic_ns() - start) // 1_000_000)
