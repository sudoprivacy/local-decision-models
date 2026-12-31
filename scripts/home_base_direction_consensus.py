"""Compare two single-change direction specialists on frozen traces only.

Use the primary trace only to confirm the preservation scope. The choice of
direction reviewer must not depend on whether 9B proposed on or off.
"""

import home_base_direction_specialist as direction
import home_base_release_audit as audit
import home_base_values as values


def _consensus(original, specialist, contrast):
    """Try the newer reviewer only on a narrow disagreement in final direction.

    The first specialist must have abstained. Its three unique first choices
    must nevertheless corroborate the new reviewer's full confident verdict,
    including the other lamp's preservation. Retain all downstream checks.
    """
    effects = direction.effects
    votes = tuple(effects.decide(s) for s in (original, specialist, contrast))
    if votes[1] != effects.power.OTHER:
        return False
    if direction.select(original, contrast) is not direction.Arm.SPECIALIST:
        return False
    for row, expected in zip(specialist, effects.labels(votes[2]), strict=True):
        if row.count(max(row)) != 1 or row.index(max(row)) != expected:
            return False
    return True


def use_contrast(room, text, trace, original, specialist, contrast, *, scope_changed):
    """Offline comparison only. Refuse to change two cross-checks at once."""
    if type(scope_changed) is not bool:
        raise ValueError("expected_scope_flag")
    if scope_changed or not _consensus(original, specialist, contrast):
        return False
    refs = audit.home._reference_spans(room.devices, text)
    if (
        len(refs) != 2
        or refs[0][2] == refs[1][2]
        or any(d.kind != "lamp" for _, _, d in refs)
        or values._sources(room, text) != []
    ):
        return False
    votes, draft = audit.checked_power_draft(room, text, trace, final_state=True)
    effects = direction.effects
    keep = effects.power.PAIRS[effects.decide(contrast)].index("preserve")
    return (
        votes[0] == "one"
        and votes[-1] == "named_now"
        and votes[1 + keep] == "preserve"
        and votes[2 - keep] in ("on", "off")
        and draft.route == "write"
        and draft.preserve == (refs[keep][2].name,)
        and draft.steps == ((refs[1 - keep][2].name, votes[2 - keep]),)
    )
