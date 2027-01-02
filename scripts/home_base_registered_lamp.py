"""Bound, offline single-lamp catalog prompts for the frozen home planner.

All arms retain the full original utterance and the unchanged device question.
The actual scoring input and the canonical output space have separate digests.
No external activations, predictions or action callbacks enter the experiment.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass, replace

import home_base_name_context as names
import home_base_shadow as shadow
from home_base_prepare import encoded, sha

plans = shadow.plans
frames = plans.frames
home = plans.home
VERSION = "home.offline.registered-lamp.v1"
ARMS = (*names.ARMS, "segments")


@dataclass(frozen=True, repr=False)
class Trial:
    prompt: str
    binding: str
    scope: str | None
    role: str | None
    task: str | None
    timing: str | None
    proposed: home.Decision
    reviewed: home.Decision
    decision: home.Decision
    inference_ms: float


def questions(room, text, *, arm):
    if arm not in ARMS:
        raise ValueError("unknown_registered_lamp_arm")
    frame = frames.identify(room, text)
    if frame.kinds != ("lamp",):
        raise ValueError("one_registered_lamp_required")
    batch = names.questions(room, text, arm="original" if arm == "segments" else arm)
    rows = frames.questions(room, text)
    batch[1] = (rows[1]["state"], rows[1]["question"])
    if arm == "segments":
        ((lo, hi, item),) = home._reference_spans(room.devices, text)
        for i in (0, 2):
            batch[i][0]["本房间设备名在原话中的位置"] = {
                "前文": text[:lo],
                "登记名": item.name,
                "后文": text[hi:],
            }
    for row, (state, q) in zip(rows, batch, strict=True):
        if (
            any(state[k] != v for k, v in row["state"].items())
            or q["kind"] != row["question"]["kind"]
            or q["options"] != row["question"]["options"]
        ):
            raise ValueError("changed_registered_lamp_layout")
    return batch


def _capture(room, text, head, score, arm):
    source = frames.identify(room, text)
    rows = frames.questions(room, text)
    batch = questions(room, text, arm=arm)
    prompt = sha(encoded(batch))
    sizes = tuple(len(row["codes"]) for row in rows)
    seen = []

    def observe(module, args):
        if module is not head or seen:
            raise ValueError("unexpected_registered_forward")
        seen.append(frames.features._capture(head, args, sizes))

    def run(canonical):
        if sha(encoded(canonical)) != source.binding or sha(encoded(batch)) != prompt:
            raise ValueError("wrong_registered_batch")
        result = score(batch)
        if sha(encoded(batch)) != prompt:
            raise ValueError("changed_registered_batch")
        return result

    hook = head.register_forward_pre_hook(observe)
    try:
        record = frames.score_batch(rows, run, turn_review=True)
    finally:
        hook.remove()
    if (
        len(seen) != 1
        or frames.identify(room, text) != source
        or sha(encoded(questions(room, text, arm=arm))) != prompt
    ):
        raise ValueError("incomplete_registered_capture")
    return source, replace(source, binding=prompt), record["ms"], seen[0]


def bind(candidate, *, base_digest, head, score, arm):
    """Choose the arm before scoring. Return diagnostics only, never a command."""
    if (
        type(candidate) is not shadow.Candidate
        or candidate.keys.base != base_digest
        or not callable(score)
        or arm not in ARMS
    ):
        raise ValueError("invalid_registered_experiment")

    def ask(room, text):
        src, actual, ms, vector = _capture(room, text, head, score, arm)
        fs, xs = (actual,), ((actual.binding, vector),)
        banks, keys = candidate.banks, candidate.keys
        base = plans.predict(banks[:2], fs, xs, contract=keys.plan)
        (pred,) = shadow.routes.predict(
            (banks[4],), fs, xs, base, source=keys.plan, contract=keys.scope, arm="flat"
        )
        (purpose,) = plans.purposes(banks[2:4], fs, xs, contract=keys.purpose)
        (vote,) = shadow.speaker.predict(banks[6]["combined"], fs, xs, contract=keys.speech, arm="combined")
        # Project only the three typed judgments, never relabel the captured features.
        # The original resolver checks identities, allowed slots and the complete plan.
        stamp = sha(encoded([VERSION, arm, candidate.digest, src.catalog, src.binding, actual.binding]))
        projected = []
        for item, key in zip((pred, purpose, vote), (keys.scope, keys.purpose, keys.speech), strict=True):
            if item.binding != actual.binding or item.contract != key:
                raise ValueError("wrong_registered_judgment")
            projected.append(replace(item, binding=src.binding, contract=sha(encoded([stamp, key]))))
        p, intent, speech = projected
        raw = plans.resolve(room, text, p, contract=p.contract)
        reviewed = plans.reviewed(room, text, p, intent, contract=p.contract, review_contract=intent.contract)
        decision = shadow.speaker.reviewed(
            room,
            text,
            p,
            intent,
            speech,
            plan_key=p.contract,
            purpose_key=intent.contract,
            speaker_key=speech.contract,
        )
        if arm == "original" and (src != actual or candidate.replay(room, text, xs[0]) != decision):
            raise ValueError("different_original_plan")
        binding = sha(encoded([stamp, astuple(pred), astuple(purpose), astuple(vote), astuple(decision)]))
        return Trial(
            actual.binding,
            binding,
            p.route,
            p.roles[0],
            intent.task,
            intent.timing,
            raw,
            reviewed,
            decision,
            ms,
        )

    return ask


def bind_room(candidate, *, base_digest, head, score):
    """Use catalog context only on the single-lamp path of the offline room package.

    Pick once from the input schema, before scoring. A refusal or runtime failure
    is final, with no retry using a different prompt or another interpretation.
    """
    registered = bind(candidate, base_digest=base_digest, head=head, score=score, arm="context")
    original = candidate.bind(base_digest=base_digest, head=head, score=score)

    def ask(room, text):
        if frames.identify(room, text).kinds != ("lamp",):
            return original(room, text)
        trial = registered(room, text)
        return dict(
            schema=shadow.VERSION,
            mode="advice",
            executed=False,
            scheduled=False,
            cloud=False,
            binding=trial.binding,
            route=trial.decision.route,
            steps=trial.decision.steps,
            preserve=trial.decision.preserve,
            inference_ms=trial.inference_ms,
        )

    return ask


def _load_review(directory, digest):
    import json

    import home_base_address_review as address
    import home_base_span_replay as archive
    from home_base_prepare import private_path

    private_path(directory)
    manifest = directory / "manifest.json"
    if (
        not plans._pin(digest)
        or directory.is_symlink()
        or manifest.is_symlink()
        or not manifest.is_file()
        or manifest.stat().st_size > 131072
    ):
        raise ValueError("invalid_omission_directory")
    data = manifest.read_bytes()
    if sha(data) != digest:
        raise ValueError("unverified_omission_manifest")
    items = json.loads(data)
    if type(items) is not list or len(items) != 2:
        raise ValueError("expected_two_omission_models")
    heads = []
    for i, entry in enumerate(items):
        if (
            type(entry) is not list
            or len(entry) != 3
            or not plans._pin(entry[0])
            or not plans._pin(entry[1])
            or type(entry[2]) is not list
        ):
            raise ValueError("invalid_omission_entry")
        heads.append(
            archive.restore(
                directory / f"{i}.safetensors", digest=entry[0], design=entry[1], chars=tuple(entry[2])
            )
        )
    if address.rooms.MARKER in heads[0].lookup or address.rooms.MARKER not in heads[1].lookup:
        raise ValueError("wrong_omission_order")
    return tuple(heads)


def _review(room, text, rooms, result, heads):
    import home_base_address_review as address

    if result.route != "write":
        return result
    detector = address.bind(*heads, room, text, rooms)
    hits = address._alerts(detector, address.spans.encode(room, text))
    return address.spans.reviewed(result, hits)


def bind_snapshot(
    candidate,
    *,
    base_digest,
    head,
    score,
    name,
    snapshot,
    registered_rooms,
    registered_scenes=(),
    review_directory=None,
    review_digest=None,
):
    """Freeze one Pro LAN catalog for local trials, with no transport or scheduling.

    The caller supplies a trusted complete room snapshot and site registry.
    Re-bind after a registry change. No request can provide new site metadata.
    """
    from ldm import home_base_yeelight as site

    room = site.from_snapshot(name, snapshot, registered_scenes=registered_scenes)
    if not registered_rooms:
        raise ValueError("missing_registered_rooms")
    site.target_conflict(room, "", home.Decision("stop"), registered_rooms)
    fingerprint = sha(encoded([VERSION, "context", candidate.digest, astuple(room), registered_rooms]))
    if (review_directory is None) != (review_digest is None):
        raise ValueError("incomplete_omission_review")
    heads = None if review_directory is None else _load_review(review_directory, review_digest)
    if heads is not None:
        fingerprint = sha(encoded([fingerprint, "omission", review_digest]))
    ask = bind_room(candidate, base_digest=base_digest, head=head, score=score)

    def propose(text):
        answer = ask(room, text)
        decision = home.Decision(answer["route"], answer["steps"], answer["preserve"])
        binding = sha(encoded([fingerprint, answer["binding"], astuple(decision)]))
        advice = site._proposal(
            room, text, decision, answer["inference_ms"], registered_rooms, VERSION, binding
        )
        if heads is not None and advice["route"] == "write":
            checked = _review(room, text, registered_rooms, decision, heads)
            if checked != decision:
                advice.update(route="stop", steps=[], preserve=[], abstained="possible_unregistered_target")
            advice["request_binding"] = sha(encoded([binding, astuple(checked)]))
        return dict(advice, scheduled=False, cloud=False)

    return propose
