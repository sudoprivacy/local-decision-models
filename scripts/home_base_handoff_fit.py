"""Paired, offline handoff review on existing 9B readouts, without another inference.

Use only with a pinned mixed-room release. The two heads may jointly withhold
a disputed mentor handoff. They cannot add an action or override a stop.
"""

from __future__ import annotations

import math
import re

import home_base_delay_frequency as frequency
import home_base_delay_learn as pairs
import home_base_mixed_contact as contact
import home_base_mixed_scope as scope
import home_base_readout as ridge
import home_base_readout_pack as pack
import home_base_room_service as service
import home_base_turn as turn
import torch
from home_base_prepare import encoded, sha
from home_base_score import score_batch

from ldm.home_base_yeelight import from_snapshot

VERSION = "home.mixed.handoff.v1"
ARMS = ("intent", "review")


def contract(parent, training, arm):
    if arm not in ARMS or any(
        type(v) is not str or not re.fullmatch("[0-9a-f]{64}", v) for v in (parent, training)
    ):
        raise ValueError("invalid_handoff_contract")
    return sha(encoded([VERSION, parent, training, arm, "paired_unit_contrast"]))


def _matrix(x, arm):
    if not isinstance(x, torch.Tensor) or x.layout != torch.strided or x.ndim != 3 or x.size(1) != 2:
        raise ValueError("invalid_handoff_features")
    return ridge._matrix(x[:, ARMS.index(arm), :], ridge.MAX_ROWS)


def fit(x, records, bindings, *, parent, training):
    """Train on complete opposite-label pairs only. Label one means keep the handoff."""
    if torch.get_num_threads() != 1 or type(records) is not list or type(bindings) not in (list, tuple):
        raise ValueError("invalid_handoff_training")
    if 2 * len(records) > ridge.MAX_TRAIN or sha(encoded(records)) != training:
        raise ValueError("wrong_handoff_training")
    positive, negative = pairs._order(records, bindings)
    result = {}
    for arm in ARMS:
        pin = contract(parent, training, arm)
        rows = _matrix(x, arm)
        if len(rows) != len(records):
            raise ValueError("wrong_handoff_count")
        center = rows.mean(0)
        unit = ridge._normalize(rows, center)
        diff = unit[positive] - unit[negative]
        if (torch.linalg.vector_norm(diff, dim=1) <= 1e-12).any().item():
            raise ValueError("identical_opposite_features")
        augmented = torch.cat([rows, center + diff, center - diff])
        labels = [row[2] for row in records] + [1] * len(positive) + [0] * len(negative)
        result[arm] = ridge.fit(augmented, labels, contract=pin)
    return result


def margins(models, x, *, parent, training):
    if type(models) is not dict or set(models) != set(ARMS):
        raise ValueError("incomplete_handoff_review")
    results = [models[k].margins(_matrix(x, k), contract(parent, training, k)) for k in ARMS]
    return list(zip(*results, strict=True))


def release_key(parent, training, pins):
    if (
        type(pins) is not dict
        or set(pins) != set(ARMS)
        or any(type(pin) is not str or not re.fullmatch("[0-9a-f]{64}", pin) for pin in pins.values())
        or pins["intent"] == pins["review"]
    ):
        raise ValueError("invalid_handoff_files")
    return sha(encoded([VERSION, [[arm, contract(parent, training, arm), pins[arm]] for arm in ARMS]]))


def restore(directory, release, *, parent, training, pins):
    """Restore only the paired private checkpoints for this specific parent and training input."""
    if release_key(parent, training, pins) != release or directory.is_symlink() or not directory.is_dir():
        raise ValueError("wrong_handoff_release")
    return {
        arm: pack.restore(
            directory / (arm + ".private.safetensors"), pins[arm], contract(parent, training, arm)
        )
        for arm in ARMS
    }


def questions(room, text):
    if not scope.eligible(room, text):
        raise ValueError("not_a_mixed_request")
    rows = turn.questions(room, text)
    raw = [(row["state"], row["question"]) for row in rows]
    return rows, contact.capability_role(room, text, raw)


def disputed(room, text, digest, result):
    rows, expected = questions(room, text)
    if sha(encoded(expected)) != digest:
        raise ValueError("wrong_handoff_batch")
    votes = score_batch(rows, lambda _: result, turn_review=True)["votes"]
    return votes[0][0] == "stop" and votes[-1][0] == "defer"


def withhold(plan, conflict, opinions):
    service._advice(plan)
    if (
        type(conflict) is not bool
        or type(opinions) is not tuple
        or len(opinions) != 2
        or not all(type(v) is float and math.isfinite(v) for v in opinions)
    ):
        raise ValueError("invalid_handoff_result")
    return plan["route"] == "mentor" and conflict and max(opinions) < 0


def wrap(build, score, head, read, *, release):
    """Use only on an isolated serial worker. Never override an existing action or stop."""
    if type(release) is not str or not re.fullmatch("[0-9a-f]{64}", release):
        raise ValueError("invalid_handoff_release")

    def propose(source, record):
        text = record["text"]
        room = from_snapshot(
            record["room"], record["snapshot"], registered_scenes=tuple(record.get("registered_scenes", ()))
        )
        if not scope.eligible(room, text):
            return build(score)(source, record)
        trace = []

        def observe(batch):
            if trace:
                return score(batch)
            pin = sha(encoded(batch))
            with frequency.capture(head, batch, text) as features:
                result = score(batch)
            trace.append((disputed(room, text, pin, result), features[0]))
            return result

        plan, count, scopes = build(observe)(source, record)
        if plan["route"] != "mentor":
            return plan, count, scopes
        if not trace:
            raise ValueError("missing_handoff_input")
        conflict, vectors = trace[0]
        if conflict and withhold(plan, conflict, read(vectors.unsqueeze(0))):
            bound = sha(encoded([VERSION, release, source, record, plan, "withheld"]))
            plan = dict(plan, route="stop", abstained="handoff_withheld", request_binding=bound)
            service._advice(plan)
        return plan, count, scopes

    return propose
