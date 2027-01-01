"""Offline-only single-lamp veto for the reviewed room planner.

This layer can only stop an existing proposal. It never turns an ordered
draft into a write or changes which devices the room planner selected.
"""

import json
from time import monotonic_ns

import home_base_lamp_sequence as seq
import home_base_light_intent as light
import home_base_room_service as service
import home_base_speech_runtime as runtime
import torch
from home_base_prepare import encoded, sha

from ldm import home_base as home
from ldm.home_base_yeelight import from_snapshot

LIMIT = 20 * 1024 * 1024
VERSION = "home.offline.sequence-veto.v1"


def load(path, *, kit, digest, training):
    """Read only the extended, unit-penalty fit with an out-of-scope class."""
    from safetensors.torch import load as unpack

    light.metadata(kit, training)
    if path.is_symlink() or not path.is_file() or not 8 < path.stat().st_size <= LIMIT:
        raise ValueError("invalid_sequence_file")
    with path.open("rb") as handle:
        data = handle.read(LIMIT + 1)
    if len(data) > LIMIT or sha(data) != digest:
        raise ValueError("wrong_sequence_digest")
    size = int.from_bytes(data[:8], "little")
    if not 0 < size <= min(len(data) - 8, 32768):
        raise ValueError("invalid_sequence_header")
    header = json.loads(data[8 : 8 + size], object_pairs_hook=service.wire._unique)
    expected = dict(kit=kit, training=training, version=seq.VERSION, direction_penalty="1.0")
    if type(header) is not dict or header.get("__metadata__") != expected:
        raise ValueError("wrong_sequence_metadata")
    tensors = unpack(data)
    blocks = []
    width = None
    for i, classes in enumerate((11, 5, 2, 2, 2)):
        block = []
        for j in range(9):
            triple = tuple(tensors.pop(f"{i}_{j}_{k}", None) for k in range(3))
            center, weight, bias = triple
            if (
                any(t is None or t.dtype != torch.float64 or not t.isfinite().all() for t in triple)
                or center.ndim != 1
                or not 1 <= center.numel() <= seq.linear.MAX_WIDTH
                or width not in (None, center.numel())
                or weight.shape != (center.numel(), classes)
                or bias.shape != (classes,)
                or not weight.any()
            ):
                raise ValueError("invalid_sequence_tensors")
            width = center.numel()
            block.append(triple)
        blocks.append(tuple(block))
    if tensors:
        raise ValueError("unexpected_sequence_tensors")
    return seq.Study(kit, training, tuple(blocks))


def classify(study, engine, head, score, room, text):
    """Separate language forward. Do not include the preceding plan in the question."""
    features = runtime.observation(engine, head, score, text)
    (result,) = study.predict(room, [text], features, kit=study.kit, observed=[sha(encoded(text))])
    return result


def wrap(propose, classify_text, pin):
    """Wrap the room callback before canonicalization and reply binding."""
    seq.speech.contract(pin)

    def review(source, record):
        text = record["text"]
        plan, batches, scopes = propose(source, record)
        service._advice(plan)
        if (
            scopes
            or plan["route"] != "write"
            or len(plan["steps"]) != 1
            or len(plan["preserve"]) != 1
            or plan["steps"][0]["operation"] not in ("on", "off")
        ):
            return plan, batches, scopes
        if record["text"] != text:
            raise ValueError("changed_sequence_input")
        start = monotonic_ns()
        room = from_snapshot(
            record["room"], record["snapshot"], registered_scenes=tuple(record.get("registered_scenes", []))
        )
        step = plan["steps"][0]
        expected = seq.Draft("single", step["device"], plan["preserve"][0], (step["operation"],))
        refs = home._references(room, text)
        reason = "sequence_scope"
        if (
            len(refs) == 2
            and all(d.kind == "lamp" for d in refs)
            and {d.name for d in refs} == {expected.target, expected.preserve}
        ):
            answer = classify_text(room, text)
            if type(answer) is not seq.Comparison:
                raise ValueError("invalid_sequence_comparison")
            reason = (
                None if answer.joint == answer.factored == answer.agreed == expected else "sequence_conflict"
            )
        bound = sha(encoded([VERSION, pin, plan["request_binding"], text, reason]))
        ms = round((monotonic_ns() - start) / 1e6)
        out = dict(plan, request_binding=bound, inference_ms=plan["inference_ms"] + ms)
        if reason:
            out.update(route="stop", steps=[], preserve=[], abstained=reason)
        service._advice(out)
        return out, batches, scopes

    return review
