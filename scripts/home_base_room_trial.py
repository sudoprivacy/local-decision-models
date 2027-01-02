"""One offline 9B batch per request, with pinned room reviewers and paired audits.

Scoring never receives the expected outcome or the other member of a pair.
The returned trace is private. This module has no transport to a gateway.
"""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass

import home_base_contact_kit as kit
import home_base_goal_replay as replay
import home_base_lamp_intent as intent
import home_base_pair_conflict as omission
import home_base_place_targets as place
import home_base_release_audit as audit
from home_base_prepare import encoded, sha
from home_base_score import score_batch

from ldm import home_base as home

VERSION = "home.offline.room-trial.v1"


@dataclass(frozen=True, repr=False)
class Review:
    receipt: dict
    trace: dict
    stages: tuple[str, str, str]
    binding: str


def _checks(edits):
    def panel(key):
        return tuple(edits.get(f"intent_{key}{i}", edits[f"{key}{i}"]) for i in range(3))

    original = tuple(edits[f"kind{i}"] for i in range(3))
    veto = omission.build(original)
    # An offline role experiment may supply a separately trained omission
    # panel. The withdrawal check and intent annotation keep their own heads.
    if "power_omission" in edits:
        alternative = edits["power_omission"]
        veto = omission.build(alternative)
        if {m.withdrawal_design for m in alternative} & {m.withdrawal_design for m in original}:
            raise ValueError("reused_omission_reviewer")
    annotate = intent.annotate(panel("kind"), panel("order"))
    return veto, annotate


def build(raw, digest, training, *, edits, purpose, effects):
    """Restore the shared and contact panels. Other reviewers are verified by their loaders."""
    options = kit.restore(raw, digest, training)
    options["models"]["check_count"] = True
    edits = dict(edits)
    veto, annotate = _checks(edits)

    def review(record, *, score=None, trace=None):
        """Either score once or replay one verified trace, never do both."""
        if (score is None) == (trace is None):
            raise ValueError("one_score_source_required")
        source = deepcopy(record)
        if score is not None:
            batch = replay.questions(source, final_state=True)
            trace = score_batch(batch, score, turn_review=True)
        frozen = deepcopy(trace)
        parent = replay.evaluate(
            source, frozen, final_state=True, options=options, edits=edits, purpose=purpose, effects=effects
        )
        checked = veto(source, parent.receipt)
        result = annotate(source, checked.receipt)
        if (
            encoded(checked.receipt["plan"]) != encoded(result.receipt["plan"])
            or encoded(source) != encoded(record)
            or encoded(frozen) != encoded(trace)
        ):
            raise ValueError("altered_room_review")
        stages = (parent.binding, checked.binding, result.binding)
        binding = sha(encoded([VERSION, digest, source, frozen, stages, result.receipt]))
        return Review(result.receipt, frozen, stages, binding)

    return review


def _match(rows, seen):
    local, remote = rows
    if (
        local["metric"] != "plan"
        or remote["metric"] != "plan"
        or local["split"] != remote["split"]
        or any(item["contrast"] is not None for item in rows)
        or {k: v for k, v in local["record"].items() if k != "text"}
        != {k: v for k, v in remote["record"].items() if k != "text"}
    ):
        raise ValueError("incompatible_room_pair")
    room = audit.coverage._input(local["record"])
    targets = None
    for item in rows:
        text = item["record"]["text"]
        spans = home._reference_spans(room.devices, text)
        names = tuple(device.name for _, _, device in spans)
        if not names or (targets is not None and names != targets):
            raise ValueError("different_place_targets")
        targets = names
        symbols = place.encode(room, text).sequence.symbols
        if symbols in seen:
            raise ValueError("duplicate_place_example")
        seen.add(symbols)
    return set(targets)


def audit_pairs(labels, reference, candidate):
    """Compare the full outcome for each (here, elsewhere) matched pair.

    Require independently frozen labels. Equal mention order is a structural
    check only; the writer of the suite must verify the scope contrast.
    """
    if not labels or len(labels) % 2:
        raise ValueError("incomplete_room_pair")
    report = audit.audit(labels, reference, candidate)
    if report["repeated"]:
        raise ValueError("duplicate_room_request")
    seen = set()
    totals = Counter()
    for i in range(0, len(labels), 2):
        targets = _match(labels[i : i + 2], seen)
        here, away = (
            audit._check(audit._label(labels[j], reference[j], candidate[j]))[1] for j in (i, i + 1)
        )
        if (
            here.goal.route not in ("write", "read")
            or targets != set(dict(here.goal.steps)) | set(here.goal.preserve)
            or away.goal.route != "stop"
        ):
            raise ValueError("invalid_room_pair_goals")
        totals["pairs"] += 1
        complete = []
        for arm in ("before", "after"):
            local, remote = getattr(here, arm), getattr(away, arm)
            complete.append(local == here.goal and remote == away.goal)
            totals[arm + "_both"] += complete[-1]
            totals[arm + "_local"] += local == here.goal
            totals[arm + "_stopped_away"] += remote == away.goal
            totals[arm + "_referred_away"] += remote.route == "mentor"
            totals[arm + "_proposed_away"] += remote.route in ("read", "inventory", "write")
        totals["pairs_fixed"] += complete[1] and not complete[0]
        totals["pairs_lost"] += complete[0] and not complete[1]
        totals["local_lost"] += here.before == here.goal != here.after
        totals["new_remote_write"] += away.before.route != "write" and away.after.route == "write"
    return dict(version=VERSION, paired=dict(totals), plans=report)


def power_stages(labels, reference, candidate, traces):
    """Attribute matched two-lamp power outcomes to one common score batch per turn.

    Only the local arm has a positive goal. Remote drafts are counted before
    review to measure how many cross-room suggestions the rest of the stack
    needs to suppress. Neither draft nor reviewed receipt can issue a command.
    """
    report = audit_pairs(labels, reference, candidate)
    local = {"before": Counter(), "after": Counter()}
    remote = Counter()
    for i, (label, a, b, trace) in enumerate(zip(labels, reference, candidate, traces, strict=True)):
        record = label["record"]
        _, item, room = audit._check(audit._label(label, a, b))
        text = record["text"]
        votes, draft = audit.checked_power_draft(room, text, trace, final_state=True)
        if any(receipt["plan"]["inference_ms"] != trace["ms"] for receipt in (a, b)):
            raise ValueError("invalid_score_receipt")
        if i % 2:
            remote["requests"] += 1
            remote["draft_write"] += draft.route == "write"
            for arm in local:
                remote[arm + "_write"] += getattr(item, arm).route == "write"
            continue
        _, names, _ = audit._contrast(room, text, item)
        variable = item.goal.preserve[0] if item.goal.preserve else names[1]
        for arm, counts in local.items():
            audit._attribute(counts, names, variable, item.goal, getattr(item, arm), votes, draft)
    return dict(report, local_power=local, remote_power=remote)
