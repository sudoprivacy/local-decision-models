"""Offline contrast between reporting an instruction and adopting it.

The additional vote is fitted on complete requests. Device names are masked
using the registered catalog. No intent vocabulary or actuation interface.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass

import home_base_lamp_exclusion as layout
import home_base_partial_edits as edits
import home_base_readout as ridge
import torch
from home_base_prepare import encoded, sha

from ldm import home_base as home

VERSION = "home.offline.report-adoption.v1"
WIDTH = 8192


@dataclass(frozen=True, repr=False)
class Contrast:
    direct: str
    reported: str
    adopted: str
    deferred: str


@dataclass(frozen=True)
class Vote:
    binding: str
    contract: str
    margin: float


def _counts(room, text):
    # Features cover the whole request and its location relative to the
    # two references. A marker outside the Unicode range prevents confusion
    # with text the user could type. A lamp swap changes neither feature.
    refs = home._reference_spans(room.devices, text)
    if len(refs) != 2:
        raise ValueError("wrong_reference_count")
    tokens = [-1]
    start = 0
    for lo, hi, _ in refs:
        tokens.extend(map(ord, text[start:lo]))
        tokens.append(-2)
        start = hi
    tokens.extend(map(ord, text[start:]))
    tokens.append(-3)
    counts = {}
    region = 0
    for start, token in enumerate(tokens):
        if token == -2:
            region += 1
        for end in range(start + 1, min(start + 3, len(tokens)) + 1):
            gram = tokens[start:end]
            for area in (-1, region):
                data = struct.pack("<i" + "i" * len(gram), area, *gram)
                key = hashlib.blake2s(data, digest_size=4).digest()
                slot = int.from_bytes(key, "little") % WIDTH
                counts[slot] = counts.get(slot, 0) + (1 if key[3] & 128 else -1)
    return sorted((k, v) for k, v in counts.items() if v)


def _matrix(rows):
    features = torch.zeros((len(rows), WIDTH), dtype=torch.float32)
    for j, row in enumerate(rows):
        indices, counts = zip(*row, strict=True)
        features[j, list(indices)] = torch.tensor(counts, dtype=features.dtype)
    return features


def _manifest(room, groups, reserved, parent):
    if (
        not layout._pin(parent)
        or not 1 <= len(groups) <= ridge.MAX_TRAIN // 4
        or not 1 <= len(reserved) <= ridge.MAX_ROWS
    ):
        raise ValueError("invalid_adoption_inputs")
    ids = set()
    training = {}
    rows = []

    def check(text, label):
        e = layout.identify(room, text)
        row = _counts(room, text)
        if e.binding in ids:
            raise ValueError("duplicate_adoption_input")
        ids.add(e.binding)
        digest = sha(encoded(row))
        keys = (e.family, digest)
        if label is None:
            if any(k in training for k in keys):
                raise ValueError("overlapping_adoption_family")
        else:
            if any(training.setdefault(k, label) != label for k in keys):
                raise ValueError("contradictory_adoption_family")
            rows.append(row)
        return [e.binding, e.family, digest, label]

    records = []
    for group in groups:
        if type(group) is not Contrast:
            raise ValueError("invalid_adoption_contrast")
        texts = (group.direct, group.reported, group.adopted, group.deferred)
        if (
            any(type(t) is not str or not t for t in texts)
            or group.direct not in group.reported
            or group.reported not in group.adopted
            or group.reported not in group.deferred
        ):
            raise ValueError("unmatched_adoption_contrast")
        records.append([check(t, y) for t, y in zip(texts, (1, 0, 1, 0), strict=True)])
    held = [check(text, None) for text in reserved]
    return sha(encoded([VERSION, WIDTH, parent, records, held])), rows


def freeze(room, groups, reserved, *, parent):
    """Pin the training contrasts and unlabeled evaluation inputs."""
    return _manifest(room, groups, reserved, parent)[0]


def train(room, groups, reserved, *, parent, contract):
    expected, rows = _manifest(room, groups, reserved, parent)
    if expected != contract:
        raise ValueError("changed_adoption_split")
    return ridge.fit(_matrix(rows), [1, 0, 1, 0] * len(groups), contract=expected)


def predict(model, room, texts, *, contract):
    if not layout._pin(contract) or not 1 <= len(texts) <= ridge.MAX_ROWS:
        raise ValueError("invalid_adoption_batch")
    samples = [layout.identify(room, t) for t in texts]
    features = _matrix([_counts(room, t) for t in texts])
    scores = model.margins(features, contract)
    return [Vote(e.binding, contract, score) for e, score in zip(samples, scores, strict=True)]


def review(plan, example, reading, *, vote, contract, design, opinion, expected):
    """An extra objection can only withhold an existing two-lamp power suggestion."""
    if edits.review_intent(plan, example, reading, design=design, opinion=opinion, expected=expected):
        return True
    if plan["route"] != "write" or any(s["operation"] not in ("on", "off") for s in plan["steps"]):
        return False
    return _objection(example, vote, contract)


def _objection(example, vote, contract):
    if (
        type(vote) is not Vote
        or not layout._pin(contract)
        or vote.contract != contract
        or vote.binding != example.binding
        or type(vote.margin) is not float
        or not math.isfinite(vote.margin)
    ):
        raise ValueError("unbound_adoption_vote")
    return vote.margin <= 0


def review_opposed(
    plan, example, reading, *, specialist, specialist_contract, vote, contract, design, opinion, expected
):
    """Apply the speech specialist only within its training scope, after every prior check."""
    if review(
        plan,
        example,
        reading,
        vote=vote,
        contract=contract,
        design=design,
        opinion=opinion,
        expected=expected,
    ):
        return True
    if (
        plan["route"] != "write"
        or plan["preserve"]
        or len(plan["steps"]) != 2
        or {s["operation"] for s in plan["steps"]} != {"on", "off"}
    ):
        return False
    if contract == specialist_contract:
        raise ValueError("duplicate_adoption_review")
    return _objection(example, specialist, specialist_contract)
