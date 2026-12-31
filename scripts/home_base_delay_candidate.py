"""Local comparison for a one-off delay proposal on a pinned Yeelight catalog.

This path is intentionally separate from the room service and scheduler.
Use catalog-owned aliases and translate the answer back to canonical names.
No runtime runner from a model directory is ever imported.
"""

from __future__ import annotations

import re
from pathlib import Path

import home_base_delay_roles as roles
import home_base_readout_pack as pack
import home_base_room_service as rooms
from home_base_prepare import encoded, private_path, sha

from ldm import home_base as home
from ldm.home_base_yeelight import from_snapshot


def release(parent, training, face, pins):
    if type(pins) is not dict or set(pins) != set(roles.HEADS):
        raise ValueError("missing_role_file")
    manifest = []
    for key in roles.HEADS:
        model_pin = pins[key]
        if type(model_pin) is not str or not re.fullmatch("[0-9a-f]{64}", model_pin):
            raise ValueError("invalid_role_file")
        manifest.append([key, roles.contract(parent, training, face, key), model_pin])
    return sha(encoded([roles.VERSION, manifest]))


def restore(directory: Path, pin, *, parent, training, face, pins):
    if (
        release(parent, training, face, pins) != pin
        or private_path(directory).is_symlink()
        or not directory.is_dir()
    ):
        raise ValueError("wrong_role_release")
    return {
        key: pack.restore(
            directory / (key + "-" + face + ".private.safetensors"),
            pins[key],
            roles.contract(parent, training, face, key),
        )
        for key in roles.HEADS
    }


def build(path, catalog_pin, *, directory, release_pin, parent, training, face, pins, head, score):
    """Bind the private detector files and immutable discovery data once for a serial replay."""
    config = dict(parent=parent, training=training, face=face)
    models = restore(directory, release_pin, pins=pins, **config)
    source = rooms.catalog(path, catalog_pin)
    registry = rooms._registered_names(source)

    def compare(text, *, paired=False):
        if type(paired) is not bool:
            raise ValueError("invalid_comparison")
        home._text(text, 300)
        rooms._current(path, catalog_pin)
        record, reverse = rooms._view(source, text, registry)
        room = from_snapshot(
            record["room"], record["snapshot"], registered_scenes=tuple(record.get("registered_scenes", []))
        )
        frame, raw = roles.collect(room, text, head, score)
        (vote,) = roles.predict(models, [frame], **config)
        registered = tuple(record["registered_rooms"])
        binding = [release_pin, catalog_pin, frame.binding, raw["h"]]
        base = roles.advice(room, text, vote, registered_rooms=registered)
        result = receipt(base, reverse, binding, raw["ms"])
        if paired:
            actions = tuple(code for code, _ in raw["votes"][1:-1])
            alternate = roles.advice(room, text, vote, registered_rooms=registered, member_actions=actions)
            result = {
                "readout": result,
                "device": receipt(alternate, reverse, [*binding, "device-v1"], raw["ms"]),
            }
        rooms._current(path, catalog_pin)
        return result

    def receipt(decision, reverse, binding, ms):
        steps = []
        preserve = []
        if decision is not None:
            (step,) = decision.steps
            steps = [
                dict(device=reverse.get(step.target, step.target), operation=step.action, seconds=step.value)
            ]
            preserve = [reverse.get(name, name) for name in decision.preserve]
            if steps[0]["device"] in preserve:
                raise ValueError("conflicting_delay_targets")
        return dict(
            schema=roles.VERSION,
            mode="advice",
            executed=False,
            scheduled=False,
            cloud=False,
            steps=steps,
            preserve=preserve,
            route="delay" if steps else "decline",
            request_binding=sha(encoded(binding)),
            inference_ms=ms,
        )

    return compare
