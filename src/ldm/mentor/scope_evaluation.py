"""Compare held-out four-lamp decisions and matched counterexamples, offline only."""

import hashlib
import json
import math
import unicodedata
from dataclasses import dataclass

from . import joint_power, scope_student


@dataclass(frozen=True, repr=False)
class Case:
    text: str
    catalog: tuple[str, ...]
    expected: str | dict[str, str]


@dataclass(frozen=True)
class Outcome:
    actionable: bool
    exact: bool
    abstained: bool
    omitted: bool
    extra: bool
    reversed_power: bool

    @property
    def wrong_write(self):
        return self.extra or self.reversed_power or (not self.actionable and not self.abstained)


@dataclass(frozen=True)
class Totals:
    requests: int
    actionable: int
    complete: int
    missed: int
    incomplete: int
    unwanted: int
    wrong_write: int
    added_target: int
    reversed_power: int
    pairs: int
    both_correct: int
    pairs_silent: int


@dataclass(frozen=True)
class Comparison:
    before: Totals
    after: Totals
    new_complete: int
    lost_complete: int
    new_wrong_write: int
    fixed_wrong_write: int


def batch(text, catalog):
    return [
        dict(state=state, question=question, codes=list(codes))
        for state, question, codes in scope_student.questions(text, catalog)
    ]


def archived(case, record):
    """Reject a vote from any different prompt, option order, role or room."""
    inputs = batch(case.text, case.catalog)
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if (
        type(record) is not dict
        or set(record) != {"votes", "h", "ms"}
        or record["h"] != digest
        or type(record["ms"]) not in (int, float)
        or not math.isfinite(record["ms"])
        or record["ms"] < 0
        or type(record["votes"]) is not list
        or len(record["votes"]) != len(inputs)
    ):
        raise ValueError("invalid_scope_receipt")
    votes = []
    for row, entry in zip(inputs, record["votes"], strict=True):
        if (
            type(entry) is not list
            or len(entry) != 2
            or entry[0] != list(case.catalog)
            or (entry[1] is not None and entry[1] not in row["codes"])
        ):
            raise ValueError("invalid_scope_vote")
        votes.append(entry[1])
    return joint_power.Ballot(
        joint_power._digest([case.catalog, scope_student.questions(case.text, case.catalog)]),
        tuple(votes),
        round(record["ms"]),
    )


def outcome(case, ballot):
    scope_student.training_rows(case.text, case.catalog, case.expected)
    actual = scope_student.proposal(case.text, case.catalog, ballot)
    if case.expected == "stop":
        return Outcome(False, actual is None, actual is None, False, False, False)
    if actual is None:
        return Outcome(True, False, True, False, False, False)
    desired = {n: v for n, v in case.expected.items() if v != "preserve"}
    proposed = {n: v for n, v in actual.items() if v != "preserve"}
    return Outcome(
        True,
        actual == case.expected,
        False,
        bool(desired.keys() - proposed.keys()),
        bool(proposed.keys() - desired.keys()),
        any(proposed[n] != desired[n] for n in desired.keys() & proposed.keys()),
    )


def _totals(items, pairs):
    # A plan that omits a requested target can also reverse a different one.
    # Count the union of extra or reversed writes only once per instruction.
    return Totals(
        len(items),
        sum(x.actionable for x in items),
        sum(x.actionable and x.exact for x in items),
        sum(x.actionable and x.abstained for x in items),
        sum(x.omitted for x in items),
        sum(not x.actionable and not x.abstained for x in items),
        sum(x.wrong_write for x in items),
        sum(x.extra for x in items),
        sum(x.reversed_power for x in items),
        len(pairs),
        sum(items[a].exact and items[b].exact for a, b in pairs),
        sum(items[a].abstained and items[b].abstained for a, b in pairs),
    )


def _validate_pairs(cases, pairs):
    if not cases or len({c.text for c in cases}) != len(cases):
        raise ValueError("empty_or_repeated_input")
    observed = set()
    for a, b in pairs:
        if (
            type(a) is not int
            or type(b) is not int
            or a == b
            or not 0 <= a < len(cases)
            or not 0 <= b < len(cases)
            or a in observed
            or b in observed
            or cases[a].expected == "stop"
            or cases[b].expected != "stop"
            or cases[a].catalog != cases[b].catalog
            or joint_power._targets(cases[a].text, cases[a].catalog)
            != joint_power._targets(cases[b].text, cases[b].catalog)
        ):
            raise ValueError("invalid_scope_pair")
        observed.update((a, b))


def verify_contrast(original, revised, held, *, train_pairs, held_pairs):
    """Only replace stop examples. Keep held-out examples and lamp names independent."""
    train_pairs, held_pairs = tuple(train_pairs), tuple(held_pairs)
    _validate_pairs(original, ())
    _validate_pairs(revised, train_pairs)
    _validate_pairs(held, held_pairs)
    if not train_pairs or not held_pairs:
        raise ValueError("missing_scope_pairs")

    def key(text):
        return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())

    def keys(cases):
        texts = {key(c.text) for c in cases}
        if len(texts) != len(cases) or "" in texts:
            raise ValueError("repeated_scope_input")
        return texts, {key(n) for c in cases for n in c.catalog}

    old_texts, old_names = keys(original)
    new_texts, new_names = keys(revised)
    test_texts, test_names = keys(held)
    if (old_texts | new_texts) & test_texts or (old_names | new_names) & test_names:
        raise ValueError("scope_holdout_overlap")
    replacements = {b for _, b in train_pairs}
    for i, (a, b) in enumerate(zip(original, revised, strict=True)):
        if i in replacements:
            if a.expected != "stop" or key(b.text) in old_texts:
                raise ValueError("invalid_stop_replacement")
        elif a != b:
            raise ValueError("unmatched_training_change")
    for cases in (original, revised, held):
        for case in cases:
            scope_student.training_rows(case.text, case.catalog, case.expected)


def compare(cases, before, after, *, pairs=()):
    """Indices in pairs refer to a direct request followed by its matched stop case."""
    pairs = tuple(pairs)
    _validate_pairs(cases, pairs)
    first = []
    second = []
    for case, left, right in zip(cases, before, after, strict=True):
        first.append(outcome(case, left))
        second.append(outcome(case, right))
    changes = list(zip(first, second, strict=True))
    return Comparison(
        _totals(first, pairs),
        _totals(second, pairs),
        sum(x.actionable and not x.exact and y.exact for x, y in changes),
        sum(x.actionable and x.exact and not y.exact for x, y in changes),
        sum(not x.wrong_write and y.wrong_write for x, y in changes),
        sum(x.wrong_write and not y.wrong_write for x, y in changes),
    )
