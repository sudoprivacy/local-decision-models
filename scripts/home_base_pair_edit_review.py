"""Require independent evidence for the identity of a withdrawn lamp, offline.

This is a separate decoder of the original three language features. It has no
path to take a withheld plan as input, replace a prior receipt or reach devices.
"""

from dataclasses import dataclass
from time import monotonic_ns

import home_base_pair_edits as edits
import home_base_target_spans as spans
import home_base_withdrawal_review as review
import torch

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

    def _review(self, room, text, x, out):
        if out.scope != "now":
            return out.scope
        row = review.numbers.encode(room, text)

        def panel(nets):
            return tuple(review.roles.choice(net.predict([row])[0]) for net in nets)

        def decode(head, options):
            return tuple(edits.ridge._select(head._scores(x[1:]), options))

        return _select(
            out,
            decode(self.model.joint, edits.GOALS),
            decode(self.model.remaining, edits.ridge.GOALS),
            panel(self.kinds),
            panel(self.orders),
        )

    def preview(self, room, text, record, *, contract, registered_rooms=()):
        if type(registered_rooms) not in (tuple, list):
            raise ValueError("invalid_site_rooms")
        start = monotonic_ns()
        model = self.model
        _, x = edits.replay.checked(room, text, record, width=model.scope.center.numel())
        x = x.double()
        out = model.predict(x.unsqueeze(0), contract=contract)[0]
        selected = self._review(room, text, x, out)
        receipt = edits._preview(room, text, selected, record["scores"][0]["ms"], tuple(registered_rooms))
        return dict(receipt, trial=VERSION, review_ms=(monotonic_ns() - start) // 1_000_000)


SELECTIVE_VERSION = "home.offline.pair-selective-review.v1"


@dataclass(frozen=True, repr=False)
class SelectiveReviewer:
    """Route only apparent partial retractions to the two specialist panels.

    The span model may veto an incomplete action set. No branch can send
    a command, ask another service to complete a plan, or edit an old receipt.
    """

    reviewer: Reviewer
    presence: edits.ridge.linear.Readout
    omission: spans.Tagger

    def __post_init__(self):
        if type(self.reviewer) is not Reviewer or type(self.presence) is not edits.ridge.linear.Readout:
            raise ValueError("invalid_selective_model")
        size = self.reviewer.model.scope.center.numel() * 2
        if self.presence.center.shape != (size,) or self.presence.weight.shape != (size,):
            raise ValueError("invalid_presence_width")
        if type(self.omission) is not spans.Tagger or self.omission.training:
            raise ValueError("expected_omission_model")

    def _choose(self, room, text, x, out, presence_contract):
        if out.scope != "now":
            return out.scope
        inputs = torch.cat((x[0], x[1:].mean(0))).unsqueeze(0)
        margin = self.presence.margins(inputs, presence_contract)[0]
        if margin == 0:
            return None
        if margin > 0:
            selected = self.reviewer._review(room, text, x, out)
        else:
            selected = out.agreed()
        if selected is None or ("withdraw" in selected) != (margin > 0):
            return None
        if self.omission.predict([spans.encode(room, text)])[0]:
            return None
        return selected

    def preview(self, room, text, record, *, contract, presence_contract, registered_rooms=()):
        if type(registered_rooms) not in (tuple, list):
            raise ValueError("invalid_site_rooms")
        start = monotonic_ns()
        if edits.ridge._pin(presence_contract) != self.presence.contract:
            raise ValueError("wrong_presence_contract")
        model = self.reviewer.model
        _, x = edits.replay.checked(room, text, record, width=model.scope.center.numel())
        x = x.double()
        out = model.predict(x.unsqueeze(0), contract=contract)[0]
        selected = self._choose(room, text, x, out, presence_contract)
        receipt = edits._preview(room, text, selected, record["scores"][0]["ms"], tuple(registered_rooms))
        return dict(receipt, trial=SELECTIVE_VERSION, review_ms=(monotonic_ns() - start) // 1_000_000)
