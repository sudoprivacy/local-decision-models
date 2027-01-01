"""Offline veto for lossy reductions of a lamp sequence to a single action.

Compare two readers of the same registered mentions, before restoring aliases.
Neither reader can invent a new proposal or give authority to execute one.
"""

import home_base_lamp_sequence as seq

VERSION = "home.offline.sequence-conflict.v1"


def _check(names, answer):
    if type(answer) is not seq.Comparison:
        raise ValueError("invalid_sequence_comparison")
    for draft in (answer.joint, answer.factored):
        seq._label(names, draft)
    if answer.agreed != (answer.joint if answer.joint == answer.factored else None):
        raise ValueError("inconsistent_sequence_comparison")


def veto(room, text, candidate, previous):
    """Check each prior reading, even if the previous readers disagreed.

    A generic out-of-scope classification says nothing about the order.
    Retain explicit withdrawal, uncertainty, multi-step evidence and conflicting
    single steps. Only a matching candidate can survive. Never choose the prior
    action in place of a proposed one.
    """
    names = seq._names(room, text)
    _check(names, candidate)
    _check(names, previous)
    single = candidate.agreed
    if single is None or single.kind != "single":
        return candidate
    for earlier in (previous.joint, previous.factored):
        if earlier.kind != "other" and earlier != single:
            stop = seq.Draft("uncertain")
            return seq.Comparison(stop, stop, stop)
    return candidate
