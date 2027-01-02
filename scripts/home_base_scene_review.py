"""Offline corroboration of omission alerts for one catalog-bound scene.

No command grammar, site permissions or executable endpoints are stored here.
Compare both private taggers against the complete unedited input. An unknown
character, uncertain context or missing agreement keeps an existing alert.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

import home_base_omission_update as original
import home_base_scene_selection as scenes
import home_base_span_replay as archive
import home_base_target_spans as spans
import torch
from home_base_prepare import encoded, private_path, sha

from ldm import home_base as home

VERSION = "home.offline.scene-omissions.v2"
FORMAT = "home.scene-scope.v1"
PLAIN_MIN = 0.995
EXTRA_MIN = 0.98


def _pin(value):
    if type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("invalid_scene_review_pin")
    return value


def digest(parent, manifest):
    return sha(
        encoded([VERSION, scenes.digest(_pin(parent)), _pin(manifest), sha(Path(__file__).read_bytes())])
    )


def _load(directory, pin):
    private_path(directory)
    path = directory / "manifest.json"
    if directory.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_size > 131072:
        raise ValueError("invalid_scene_review_directory")
    raw = path.read_bytes()
    if sha(raw) != _pin(pin):
        raise ValueError("wrong_scene_manifest")
    doc = json.loads(raw)
    if type(doc) is not dict or set(doc) != {"version", "heads"} or doc["version"] != FORMAT:
        raise ValueError("invalid_scene_scope_manifest")
    entries = doc["heads"]
    if (
        type(entries) is not list
        or len(entries) != 2
        or any(type(e) is not list or len(e) != 3 or type(e[2]) is not list for e in entries)
    ):
        raise ValueError("invalid_scene_heads")
    if entries[0][0] == entries[1][0] or entries[0][1:] != entries[1][1:]:
        raise ValueError("incompatible_scene_heads")
    heads = tuple(
        archive.restore(
            directory / f"{i}.safetensors", digest=_pin(checksum), design=_pin(design), chars=tuple(chars)
        )
        for i, (checksum, design, chars) in enumerate(entries)
    )
    if all(torch.equal(value, heads[1].state_dict()[name]) for name, value in heads[0].state_dict().items()):
        raise ValueError("duplicate_scene_weights")
    return heads


def _combine(row, previous, lookup, probs):
    n = len(row.symbols)
    if (
        probs.shape != (2, n, 3)
        or not probs.is_floating_point()
        or not torch.isfinite(probs).all()
        or (probs < 0).any()
        or (probs > 1).any()
        or not torch.allclose(probs.sum(-1), torch.ones_like(probs[:, :, 0]), atol=1e-5)
    ):
        raise ValueError("invalid_scene_span_probabilities")
    # The position of the scene encodes the scope of the whole utterance.
    # A whole-utterance warning must not be reported as a localized device.
    markers = [i for i, token in enumerate(row.symbols) if spans._known(token)]
    if len(markers) != 1 or row.symbols[markers[0]] != 5 + spans._KINDS.index("scene"):
        raise ValueError("single_scene_required")
    scope = probs[:, markers[0], :]
    if bool((scope[:, spans.EXTRA] >= 0.5).all()):
        return ((0, row.offsets[-1][1]),)
    extra = (probs[:, :, spans.EXTRA].amin(dim=0) > EXTRA_MIN).double().tolist()
    additions = spans.segments(row, extra)
    # Do not infer safety from a prediction about a single letter. Every
    # non-reference position must be familiar and classified as plain text.
    eligible = [i for i, c in enumerate(row.symbols) if not spans._known(c)]
    if (
        previous
        and eligible
        and not additions
        and all(type(c) is not str or c in lookup for c in row.symbols)
        and bool((probs[:, eligible, spans.PLAIN] >= PLAIN_MIN).all())
    ):
        return ()
    return original._retain(previous, additions, set())


@dataclass(frozen=True, repr=False)
class Review:
    parent: object
    heads: tuple

    @torch.inference_mode()
    def alerts(self, room, text, registry):
        previous = self.parent.alerts(room, text, registry)
        refs = home._reference_spans(room.devices, text)
        if len(refs) != 1 or refs[0][2].kind != "scene":
            return previous
        row = spans.encode(room, text)
        a, b = self.heads
        if a.training or b.training or a.lookup != b.lookup:
            raise ValueError("incompatible_scene_heads")
        ids, lengths = spans.batch([row], a.lookup)
        probs = torch.cat([m(ids, lengths).softmax(-1) for m in self.heads])
        return _combine(row, previous, a.lookup, probs)


def start(package, pin, directory, manifest):
    """Select and verify the scene review before starting the local 9B."""
    if pin != digest(package.digest, manifest):
        raise ValueError("wrong_scene_review_package")
    review = Review(package.review, _load(directory, manifest))
    evaluators = []

    def capture(score, head):
        evaluators.append(score)
        return package.factory(score, head)

    # Keep the ordinary parent immutable, with its own original review.
    parent = replace(package, factory=capture).start(package.digest)
    (score,) = evaluators
    return scenes._planner(parent, review, score, pin), score
