"""Two isolated experiments on request-bound offline advice for two named lamps.

Callers pin the source exports. Annotation never changes the guarded plan.
The direction check can only withhold an existing two-action proposal.
Neither review supplies replacement actions.
"""

from copy import deepcopy

import home_base_direction_preview as direction
import home_base_final_effects as effects
import home_base_release_audit as audit
import home_base_review_kit as kit
import home_base_withdrawal_review as edits
import torch
from home_base_pair_conflict import Review
from home_base_prepare import encoded, sha

VERSION = "home.offline.paired-intent.v1"


def _source(record, source):
    audit._validate_shape(source)
    audit.quantities.checked(record, source)
    return edits._input(record), record["text"], edits._decision(source["plan"])


def annotate(kind, order):
    """Interpret a protected endpoint only if both independent panels find a majority."""
    edits._check(kind, edits.KIND_VERSION)
    edits._check(order, edits.VERSION)
    designs = [m.withdrawal_design for m in (*kind, *order)]

    def review(record, source):
        room, text, draft = _source(record, source)
        result = deepcopy(source)
        votes = ()
        names = edits._candidate(room, text, draft)
        if names and not source["withdrawn"]:
            row = edits.numbers.encode(room, text)
            votes = tuple(
                tuple(edits.roles.choice(m.predict([row])[0]) for m in panel) for panel in (kind, order)
            )
            wanted = (edits.RETRACT_FIRST, edits.RETRACT_SECOND)[names.index(draft.preserve[0])]
            if votes[0].count(edits.RETRACT_ONE) >= 2 and votes[1].count(wanted) >= 2:
                result.update(withdrawn=list(draft.preserve), explicit_preserve=[])
                audit.quantities.checked(record, result)
        binding = sha(encoded([VERSION, "intent", designs, record, source, votes, result]))
        return Review(result, votes, binding)

    return review


def restore(raw, *, digest, design):
    """Load an independent joint head bound to its frozen training recipe."""
    if type(raw) is not bytes or not 0 < len(raw) <= kit._LIMIT or sha(raw) != digest:
        raise ValueError("untrusted_paired_weights")
    if type(design) is not str or len(design) != 64 or set(design) - set("0123456789abcdef"):
        raise ValueError("invalid_pair_design")
    key = torch.tensor(list(bytes.fromhex(design)), dtype=torch.uint8)
    net = kit._decode(kit.load(raw), {"pair": effects.EffectsHead}, key)["pair"]
    direction.check_model(net)
    net.pair_design = design
    net.pair_digest = digest
    return net


def directions(panel):
    """Only a unanimous pair of complete, contrary on/off assignments may veto."""
    if type(panel) is not tuple or len(panel) != 2:
        raise ValueError("expected_two_joint_heads")
    for net in panel:
        direction.check_model(net)
        if not getattr(net, "pair_digest", None) or not getattr(net, "pair_design", None):
            raise ValueError("unbound_joint_head")
    a, b = panel
    if (
        a.pair_design == b.pair_design
        or a.pair_digest == b.pair_digest
        or (
            a.lookup == b.lookup
            and all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))
        )
    ):
        raise ValueError("duplicate_joint_head")
    pins = [(m.pair_design, m.pair_digest) for m in panel]

    def review(record, source):
        room, text, draft = _source(record, source)
        result = deepcopy(source)
        votes = ()
        if len(draft.steps) == 2 and edits._candidate(room, text, draft, include_pairs=True):
            row = effects.encode(room, text)
            votes = tuple(effects.decide(effects.numbers.predict(m, [row])[0]) for m in panel)
            code = votes[0]
            if (
                code == votes[1]
                and code != effects.power.OTHER
                and "preserve" not in effects.power.PAIRS[code]
                and code != effects.power.label(room, text, draft)
            ):
                result["plan"].update(
                    route="stop", steps=[], preserve=[], abstained="lamp_direction_conflict"
                )
                audit.quantities.checked(record, result)
        binding = sha(encoded([VERSION, "direction", pins, record, source, votes, result]))
        return Review(result, votes, binding)

    return review
