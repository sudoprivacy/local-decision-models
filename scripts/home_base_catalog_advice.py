"""Compose one pinned 9B and its local reviews for a synthetic MossWork preview.

Keep the original room reply private and unmodified. No timer, device client,
remote teacher or fallback. The caller supplies the verified scene package.
"""

from __future__ import annotations

import hashlib
import json
import time
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path

import home_base_catalog_constraints as constraints
import home_base_delay_handoff as handoff
import home_base_delay_semantics as semantic
import home_base_delay_trace as trace
import home_base_duration as duration
import home_base_scene_release as scene
from home_base_prepare import encoded, private_path, sha

from ldm import home_base as home
from ldm.mentor import room_catalog_preview as ui

room = scene.registered.service
FLAGS = scene.registered.FLAGS
VERSION = "home.offline.catalog-advice.v3"
CORE = ("adapter_config.json", "adapter_model.safetensors", "scoring_head.safetensors")


def _core(adapter):
    hashes = []
    for name in CORE:
        path = adapter / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing_delay_backbone")
        with path.open("rb") as stream:
            hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
    return hashes


@dataclass(frozen=True, repr=False)
class Reviews:
    source: trace.Source
    weights: Path
    reference: semantic.Review
    candidate: semantic.Review
    assess: object

    def bind(self, path, kit, score, head):
        source = self.source
        compare = semantic.paired(
            path,
            source.catalog_pin,
            reference=self.reference,
            candidate=self.candidate,
            weights=self.weights,
            digest=source.digest,
            parent=source.parent,
            training=source.training,
            face="dual",
            contrast=True,
            score=score,
            head=head,
            split_projection=True,
        )
        return handoff.bind(
            path,
            kit=kit,
            source=source,
            checkpoint=(self.candidate.pin, self.candidate.digest),
            compare=compare,
        )


def load(directory, pin, adapter, catalog_pin):
    """The training parent stays distinct from the active release sharing its core."""
    private_path(directory)
    manifest = directory / "manifest.json"
    if (
        directory.is_symlink()
        or manifest.is_symlink()
        or not manifest.is_file()
        or manifest.stat().st_size > 131072
    ):
        raise ValueError("invalid_delay_manifest")
    raw = manifest.read_bytes()
    if sha(raw) != scene.review._pin(pin):
        raise ValueError("wrong_delay_manifest")
    doc = json.loads(raw, object_pairs_hook=room.wire._unique)
    if (
        type(doc) is not dict
        or set(doc) != {"version", "core", "parent", "training", "scope", "reviews", "constraints", "purpose"}
        or doc["version"] != VERSION
        or doc["core"] != _core(adapter)
        or type(doc["reviews"]) is not list
        or len(doc["reviews"]) != 2
    ):
        raise ValueError("incompatible_delay_manifest")
    source = trace.Source(
        *(scene.review._pin(doc[k]) for k in ("parent", "training", "scope")),
        scene.review._pin(catalog_pin),
        True,
    )
    heads = []
    for i, entry in enumerate(doc["reviews"]):
        if type(entry) is not list or len(entry) != 3 or type(entry[2]) is not list:
            raise ValueError("invalid_delay_head")
        digest, design, chars = entry
        heads.append(
            semantic.Review(
                directory / f"{i}.safetensors",
                scene.review._pin(digest),
                scene.review._pin(design),
                tuple(chars),
            )
        )
    scope = constraints.load(directory / "constraints.safetensors", doc["constraints"])
    intent = constraints.load(
        directory / "purpose.safetensors", doc["purpose"], version=constraints.NONACTION
    )

    def assess(view, text):
        signal = scope(view, text)
        # A room conflict already precludes acting, including for queries.
        if signal == "elsewhere":
            return signal
        purpose = intent(view, text)
        return signal if purpose == "neutral" else purpose

    return Reviews(source, directory / "scope.safetensors", *heads, assess)


def _has_duration(text, spellings):
    # An immediate step has no field for a duration. Exclude digits and units
    # inside catalog names and never turn a quantity into a new action.
    cursor = 0
    parts = []
    for start, end, _ in home._reference_spans(spellings, text):
        parts.append(text[cursor:start])
        cursor = end
    parts.append(text[cursor:])
    return bool(duration._DURATION.search(unicodedata.normalize("NFKC", " ".join(parts))))


def _delayed(extra, answer, display):
    if (
        extra["schema"] != handoff.VERSION
        or extra["room_binding"] != answer["binding"]
        or extra["mode"] != "advice"
        or extra["executed"] is not False
        or extra["scheduled"] is not False
        or extra["cloud"] is not False
    ):
        raise ValueError("unbound_delay_advice")
    target, action, seconds, *held = handoff.audit._plan(extra["proposal"])
    lamps = {d.name for d in display.devices if d.kind == "lamp"}
    if not {target, *held} <= lamps:
        raise ValueError("unregistered_delay_lamp")
    verb = {"delay_on": "打开", "delay_off": "关闭"}[action]
    keep = "".join(f"，{name}保持不变" for name in held)
    return f"计划在 {seconds} 秒后{verb}{target}{keep}。本次仅预览，未开始计时。"


def _preview(path, pin, kit, propose, assess, follow):
    display = ui.catalog_room(path, pin)
    catalog = room.catalog(path, pin)
    registry = room._registered_names(catalog)
    spellings, _ = registry
    key = room.session_key(kit, pin, **FLAGS)
    respond = room.responder(key, path, pin, propose, registered_names=True, lamp_sets=True)

    def preview(text):
        request = room.packet(kit, pin, text, **FLAGS)
        answer = room.unpack(request, respond(request))
        before = encoded([request, answer])
        plan = answer["plan"]
        route = plan["route"]
        start = time.monotonic_ns()
        record, _ = room._view(catalog, text, registry)
        signal = assess(trace.local._room(record), text)
        if signal not in (*constraints.LABELS, *constraints.PURPOSES, "uncertain"):
            raise ValueError("invalid_constraint_review")
        outside = signal == "elsewhere" or plan.get("abstained") == "room_conflict"
        timed = _has_duration(text, spellings)
        note = None
        if signal in ("hold", "discussion") and route in ("write", "mentor", "stop"):
            note = "本次未生成设备操作计划，也未更改已有预约。"
        elif (route == "write" and (timed or signal == "lasting")) or (
            route == "mentor" and timed and signal in ("lasting", "uncertain")
        ):
            note = "未能保留完整的时间要求。请说明要等多久再操作，还是要维持多久后恢复。"
        elif outside and route in ("read", "write", "mentor", "stop"):
            note = f"当前只预览「{display.name}」的设备。如需操作或查询，请确认目标房间和设备名称，以免选到同名设备。"
        elif signal == "uncertain" and route in ("write", "read"):
            note = "未能核实这份计划的范围。请说明房间、设备和操作要求。"
        elif route == "mentor" and signal == "neutral":
            extra = follow(request, answer)
            if extra is not None:
                note = _delayed(extra, answer, display)
        elapsed = round((time.monotonic_ns() - start) / 1e6)
        if before != encoded([request, answer]):
            raise ValueError("changed_room_advice")
        room._current(path, pin)
        return ui.render(display, answer, clarification=note, extra_ms=elapsed if elapsed or note else None)

    return preview


def start(trial, *, kit, catalog, catalog_pin, directory, manifest_pin):
    """Bind a trusted, opt-in offline trial to the four-field synthetic preview interface."""
    if type(trial) is not scene.Trial or trial.digest != scene.review._pin(kit):
        raise ValueError("wrong_scene_trial")
    ui.catalog_room(catalog, catalog_pin)
    if not 1 <= len(room.catalog(catalog, catalog_pin).get("registered_scenes", [])) <= 19:
        raise ValueError("invalid_scene_count")
    reviews = load(directory, manifest_pin, trial.parent.adapter, catalog_pin)
    shared = []

    def capture(score, head):
        shared.append((score, head))
        return trial.parent.factory(score, head)

    propose = replace(trial, parent=replace(trial.parent, factory=capture)).start(kit)
    ((score, head),) = shared
    follow = reviews.bind(catalog, kit, score, head)
    return _preview(catalog, catalog_pin, kit, propose, reviews.assess, follow)
