"""Model side of the bounded synthetic employee exercise. No production RPC or device access."""

from dataclasses import replace

import home_base_room_service as svc


def member_advice(protocol, score, raw, frame):
    """Use the original scene questions with the already verified local 9B engine."""
    protocol.validate_scene_steps(frame)
    specs = protocol.scene_step_options(raw, frame)
    rows = [
        (state, {"question": question, "options": list(options.values())})
        for state, question, options in specs
    ]
    probs, ms = score(rows)
    votes = []
    for step, (_, _, options), values in zip(frame["steps"], specs, probs, strict=True):
        if (
            len(values) != len(options)
            or not all(type(v) in (int, float) and 0 <= v <= 1 for v in values)
            or abs(sum(values) - 1) > 1e-4
        ):
            raise ValueError("invalid_member_probabilities")
        best = max(values)
        if values.count(best) != 1:
            raise ValueError("tied_member_vote")
        votes.append(dict(step, action=list(options)[values.index(best)]))
    return dict(
        mode="advice",
        model="home-decision-9b",
        executed=False,
        revision=frame["revision"],
        scene_id=frame["scene"]["id"],
        observed_at=frame["observed_at"],
        inference_ms=ms,
        steps=votes,
    )


def start(package, digest):
    """Share the same verified inference function with the independent member questions."""
    evaluators = []

    def capture(score, head):
        evaluators.append(score)
        return package.factory(score, head)

    propose = replace(package, factory=capture).start(digest)
    (score,) = evaluators
    return propose, score


class Round:
    """Pair at most one member ballot with the immediately preceding scene nomination."""

    def __init__(self, respond, protocol, score, texts):
        self.respond = respond
        self.protocol = protocol
        self.score = score
        self.texts = tuple(texts)
        self.seen = set()
        self.pending = None
        self.trace = []

    def answer(self, packet):
        original, self.pending = self.pending, None
        if set(packet) == {"id", "steps"}:
            if original is None or packet["id"] != original[0]:
                raise ValueError("unmatched_scene_ballot")
            _, text, scene = original
            frame = packet["steps"]
            if frame["scene"]["name"] != scene or not 1 <= len(frame["steps"]) <= 15:
                raise ValueError("different_scene_ballot")
            votes = member_advice(self.protocol, self.score, text, frame)
            result = dict(votes=votes, binding=svc.wire.digest([packet, votes]))
        else:
            if (
                len(self.seen) >= len(self.texts)
                or packet["id"] in self.seen
                or packet["text"] != self.texts[len(self.seen)]
            ):
                raise ValueError("unexpected_synthetic_turn")
            result = svc.unpack(packet, self.respond(packet))
            self.seen.add(packet["id"])
            plan = result["plan"]
            if (
                plan["route"] == "write"
                and not plan["preserve"]
                and not result["scope_batches"]
                and len(plan["steps"]) == 1
                and plan["steps"][0]["operation"] == "run"
            ):
                self.pending = (packet["id"], packet["text"], plan["steps"][0]["device"])
        self.trace.append(svc.wire.digest([packet, result]))
        return result
