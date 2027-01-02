"""One local 9B, a verified Yeelight catalog and an advice-only room socket.

The model package, original / updated omission models and site catalog come
from the local launcher. Clients send only text with a bound request ID.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import home_base_handoff_release as prior
import home_base_mixed_release as mixed
import home_base_omission_update as omission
import home_base_registered_lamp as registered
import home_base_room_service as service
import home_base_turn as turn
import torch
from home_base_prepare import encoded, sha

from ldm import home_base as home
from ldm import home_base_scope
from ldm import home_base_yeelight as site

VERSION = "home.offline.registered-room.v1"
FLAGS = dict(registered_names=True, lamp_sets=True, room_options=True)


def _sources():
    # Bind the code added on top of the verified mixed release.
    import home_base_address_review
    import home_base_lamp_equivalence
    import home_base_lamp_members
    import home_base_matched_routes
    import home_base_name_context
    import home_base_plan_frames
    import home_base_room_spans
    import home_base_shadow
    import home_base_span_replay
    import home_base_speaker

    modules = (
        home,
        home_base_scope,
        site,
        service,
        turn,
        omission,
        registered,
        registered.plans,
        home_base_address_review,
        home_base_lamp_equivalence,
        home_base_lamp_members,
        home_base_matched_routes,
        home_base_name_context,
        home_base_plan_frames,
        home_base_room_spans,
        home_base_shadow,
        home_base_span_replay,
        home_base_speaker,
    )
    return [sha(Path(__file__).read_bytes()), *[sha(Path(m.__file__).read_bytes()) for m in modules]]


def _planner(named, general, review, digest, *, lamp_only=None):
    def propose(source, record):
        room = site.from_snapshot(
            record["room"], record["snapshot"], registered_scenes=tuple(record.get("registered_scenes", ()))
        )
        registry = tuple(record["registered_rooms"])
        text = record["text"]
        mentions = home._reference_spans(room.devices, text)
        names = [d.name for _, _, d in mentions]
        if (
            not 1 <= len(names) <= 2
            or len(set(names)) != len(names)
            or any(device.kind in ("panel", "relay") for _, _, device in mentions)
        ):
            # Keep contacts, whole-room, repeated and larger requests on the
            # original planner. Never ask for a second opinion after a refusal.
            plan, batches, scopes = general(source, record)
            service._advice(plan)
            binding = sha(encoded([digest, "general", plan["request_binding"]]))
            return dict(plan, request_binding=binding), batches, scopes

        # Select the readouts before inference. The lamp fit uses shared
        # features but has no examples of curtains or mixed-device requests.
        scorer = named
        if lamp_only is not None and all(d.kind == "lamp" for _, _, d in mentions):
            scorer = lamp_only
        answer = scorer(room, text)
        if (
            answer["mode"] != "advice"
            or any(answer[k] is not False for k in ("executed", "scheduled", "cloud"))
            or answer["schema"] not in (registered.shadow.VERSION, registered.VERSION)
        ):
            raise ValueError("expected_offline_advice")
        action = home.Decision(answer["route"], answer["steps"], answer["preserve"])
        binding = sha(encoded([digest, "named", answer["binding"], registry, record, source]))
        plan = site._proposal(room, text, action, answer["inference_ms"], registry, turn.VERSION, binding)
        if plan["route"] == "write" and review.alerts(room, text, registry):
            plan.update(route="stop", steps=[], preserve=[], abstained="possible_unregistered_target")
            plan["request_binding"] = sha(encoded([binding, "possible_unregistered_target"]))
        service._advice(plan)
        return plan, 1, 0

    return propose


@dataclass(frozen=True, repr=False)
class Package:
    model: Path
    adapter: Path
    training: dict
    factory: object
    candidate: registered.shadow.Candidate
    review: omission.Review
    digest: str
    lamp_candidate: registered.shadow.Candidate | None = None

    def start(self, digest):
        if self.digest != digest:
            raise ValueError("wrong_registered_room_digest")
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
        from swift.model.decision_head import get_scoring_head, maybe_load_trained_scoring_head

        replay = mixed.reviewed.named.update.contact.base.replay
        replay.checked_adapter(self.adapter, self.training)
        engine = replay.load_engine(self.model, self.adapter)
        if not maybe_load_trained_scoring_head(engine.model, str(self.adapter)):
            raise RuntimeError("missing_trained_scoring_head")
        head = get_scoring_head(engine.model)
        if head is None:
            raise RuntimeError("missing_bound_scoring_head")
        engine.max_batch_size = 4
        engine.template.truncation_strategy = "raise"
        replay.checked_adapter(self.adapter, self.training)

        def score(rows):
            responses, elapsed = replay.score_option_rows(engine, rows)
            return [replay.option_probabilities(r) for r in responses], round(elapsed)

        named = registered.bind_room(
            self.candidate, base_digest=self.candidate.keys.base, head=head, score=score
        )
        lamp_only = None
        if self.lamp_candidate is not None:
            lamp_only = registered.bind_room(
                self.lamp_candidate, base_digest=self.candidate.keys.base, head=head, score=score
            )
        propose = _planner(named, self.factory(score, head), self.review, digest, lamp_only=lamp_only)
        return prior._local_handoffs(propose, digest)


def _lamp_candidate(parent, directory, pin):
    if directory is None and pin is None:
        return None
    if directory is None or pin is None:
        raise ValueError("incomplete_lamp_update")
    child = registered.shadow.load(directory, digest=pin, base_digest=parent.keys.base)
    if child.keys.lamps != parent.keys.lamps or any(
        getattr(child.keys, k) == getattr(parent.keys, k) for k in ("plan", "purpose", "scope", "speech")
    ):
        raise ValueError("wrong_lamp_update_keys")
    for i, role, _, _ in registered.shadow._schema(child.keys):
        old, new = parent.banks[i][role], child.banks[i][role]
        if (
            not torch.equal(old.center, new.center)
            or old.intercept != new.intercept
            or (i in (0, 5) and not torch.equal(old.weight, new.weight))
        ):
            raise ValueError("wrong_lamp_update_parent")
    return child


def prepare(
    model,
    release,
    *,
    base,
    base_pin,
    handoff,
    handoff_pin,
    shadow,
    shadow_pin,
    original,
    original_pin,
    update,
    update_pin,
    lamp_update=None,
    lamp_update_pin=None,
):
    raw = mixed._read(handoff / "handoff.json", mixed._pin(handoff_pin), limit=16384)
    doc = json.loads(raw, object_pairs_hook=service.wire._unique)
    if type(doc) is not dict or doc.get("parent") != mixed._pin(base_pin):
        raise ValueError("wrong_handoff_parent")
    training, factory = prior.prepare(model, release, base, handoff, handoff_pin)
    candidate = registered.shadow.load(shadow, digest=shadow_pin, base_digest=base_pin)
    lamps = _lamp_candidate(candidate, lamp_update, lamp_update_pin)
    review = omission.load(original, original_pin, update, update_pin)
    digest = sha(
        encoded([VERSION, _sources(), FLAGS, base_pin, handoff_pin, candidate.digest, review.binding])
    )
    if lamps is not None:
        digest = sha(encoded([digest, "lamp-only", lamps.digest]))
    adapter = release / "room" / "request" / "planner" / "core" / "adapter"
    return Package(model, adapter, training, factory, candidate, review, digest, lamps)


def serve(package, digest, directory, catalog, catalog_pin, *, seconds, requests):
    import home_base_preview_worker as worker

    if (
        type(seconds) is not int
        or type(requests) is not int
        or not 1 <= seconds <= 86400
        or not 1 <= requests <= 10000
    ):
        raise ValueError("bounded_trial_required")
    key = service.session_key(digest, catalog_pin, **FLAGS)
    service.wire.check_owner(directory, directory=True)
    service._registered_names(service.catalog(catalog, catalog_pin))
    handler = service.handler(
        key, catalog, catalog_pin, package.start(digest), registered_names=True, lamp_sets=True
    )
    worker.listen(directory, key, handler, seconds=seconds, requests=requests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "serve"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    keys = ("base", "handoff", "shadow", "original", "update")
    for name in keys:
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-pin", required=True)
    parser.add_argument("--lamp-update", type=Path)
    parser.add_argument("--lamp-update-pin")
    parser.add_argument("--digest")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--catalog-sha256")
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--requests", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    try:
        settings = {k: getattr(args, k) for name in keys for k in (name, name + "_pin")}
        package = prepare(
            args.model,
            args.release,
            **settings,
            lamp_update=args.lamp_update,
            lamp_update_pin=args.lamp_update_pin,
        )
        if args.mode == "verify":
            if args.digest is not None and args.digest != package.digest:
                raise ValueError("wrong_registered_room_digest")
            print(json.dumps(dict(verified=True, version=VERSION, digest=package.digest)))
            return
        serve(
            package,
            args.digest,
            args.directory,
            args.catalog,
            args.catalog_sha256,
            seconds=args.seconds,
            requests=args.requests,
        )
    except Exception:
        parser.error("Cannot verify or serve this local room planning package.")


if __name__ == "__main__":
    main()
