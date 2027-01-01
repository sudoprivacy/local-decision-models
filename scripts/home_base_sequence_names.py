"""Offline name controls for sequence review. No device or scheduling access.

Change only complete registered mentions in the independent question. The
room planner, original user request and action proposal are never rewritten.
"""

import home_base_lamp_sequence as seq
import home_base_sequence_review as review
from home_base_prepare import encoded, sha

from ldm import home_base as home

VERSION = "home.offline.sequence-names.v1"
SHORT = ("射灯", "筒灯")
NUMBERED = ("灯带1", "灯带2")


def _rewrite(room, text, source, dest):
    """Reject new, missing or merged alias mentions, including across boundaries."""
    tables = dict(zip(source, dest, strict=True))
    pieces = []
    spans = []
    offset = end = 0
    for lo, hi, device in home._reference_spans(room.devices, text):
        plain = text[end:lo]
        alias = tables[device.name]
        pieces.extend((plain, alias))
        offset += len(plain)
        spans.append((offset, offset + len(alias), alias))
        offset += len(alias)
        end = hi
    return "".join(pieces) + text[end:], spans


def question(room, text, aliases):
    """One fixed view per experiment, assigned by first mention, not catalog order."""
    if type(aliases) is not tuple or aliases not in (SHORT, NUMBERED):
        raise ValueError("invalid_sequence_aliases")
    return _view(room, text, aliases)


def _view(room, text, aliases):
    names = seq._names(room, text)
    view = home.Room("对照", tuple(home.Device(n, "lamp") for n in aliases))
    rewritten, spans = _rewrite(room, text, names, aliases)
    seq.speech.question(rewritten)
    found = [(a, b, d.name) for a, b, d in home._reference_spans(view.devices, rewritten)]
    if found != spans or _rewrite(view, rewritten, aliases, names)[0] != text:
        raise ValueError("ambiguous_sequence_alias")
    return view, rewritten, names


def training_example(room, text, draft, replacements):
    """Rename an entire synthetic training example, including every target role."""
    if type(replacements) is not tuple or len(replacements) != 2:
        raise ValueError("invalid_training_names")
    view, rewritten, names = _view(room, text, replacements)
    label = seq._label(names, draft)
    other = draft
    if draft.states:
        slot = names.index(draft.target)
        other = seq.Draft(draft.kind, replacements[slot], replacements[1 - slot], draft.states)
    if seq._label(seq._names(view, rewritten), other) != label:
        raise ValueError("changed_training_roles")
    return rewritten, other


def restore(answer, aliases, names):
    """Map both readings back to registered names. Never choose a winning arm."""
    if type(answer) is not seq.Comparison or type(aliases) is not tuple or aliases not in (SHORT, NUMBERED):
        raise ValueError("invalid_sequence_comparison")
    if type(names) is not tuple or len(names) != 2 or names[0] == names[1]:
        raise ValueError("invalid_sequence_names")
    for name in names:
        home._text(name, 40)

    def original(draft):
        seq._label(aliases, draft)
        if not draft.states:
            return draft
        slot = aliases.index(draft.target)
        return seq.Draft(draft.kind, names[slot], names[1 - slot], draft.states)

    joint = original(answer.joint)
    factored = original(answer.factored)
    if answer.agreed != (answer.joint if answer.joint == answer.factored else None):
        raise ValueError("inconsistent_sequence_vote")
    return seq.Comparison(joint, factored, joint if joint == factored else None)


def wrap(propose, classify_text, pin, *, aliases):
    """Use the original veto and a distinct binding. Fail closed on bad input."""
    if type(aliases) is not tuple or aliases not in (SHORT, NUMBERED):
        raise ValueError("invalid_sequence_aliases")
    seq.speech.contract(pin)
    binding = sha(encoded([VERSION, pin, aliases]))

    def classify(room, text):
        view, rewritten, names = question(room, text, aliases)
        return restore(classify_text(view, rewritten), aliases, names)

    return review.wrap(propose, classify, binding)


def paired(propose, original, renamed, *, original_pin, renamed_pin, aliases):
    """Stop on either veto. A rejected draft never reaches the second reader."""
    seq.speech.contract(original_pin)
    seq.speech.contract(renamed_pin)
    binding = sha(encoded([VERSION, "paired", original_pin, renamed_pin, aliases]))
    checked = review.wrap(propose, original, binding)
    return wrap(checked, renamed, renamed_pin, aliases=aliases)
