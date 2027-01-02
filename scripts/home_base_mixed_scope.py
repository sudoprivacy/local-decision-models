"""Offline mixed lighting scope. Choose a frozen panel from the catalog before scoring.

No model score, proposed action, or expected answer participates in selection.
The original comparison, count, location and withdrawal checks still run.
"""

from itertools import combinations

import home_base_contrast_preview as contrast
import home_base_reviewed_room as reviewed
from home_base_pair_review import _restore
from home_base_prepare import encoded, sha

from ldm import home_base as home

VERSION = "home.mixed.scope.v1"


def eligible(room, text):
    """Only a single lamp and one distinct panel or relay, each mentioned once."""
    refs = home._reference_spans(room.devices, text)
    return len(refs) == 2 and {item.kind for _, _, item in refs} in ({"lamp", "panel"}, {"lamp", "relay"})


def options(opts, weights):
    if type(weights) is not tuple or len(weights) != 2 or weights[0][1] == weights[1][1]:
        raise ValueError("expected_two_mixed_models")
    models = opts["models"]
    if models.get("check_count") is not True:
        raise ValueError("count_check_required")
    first, broad, last = models["scope"]
    left, right = _restore(first, *weights[0]), _restore(last, *weights[1])
    for a, b in combinations((first, broad, last, left, right), 2):
        contrast._check_models(a, b)
    return dict(opts, models=dict(models, scope=(left, broad, right)))


def select(ordinary, specialised):
    """No second attempt. Called by the verified individual (non-group) path."""

    def factory(score):
        normal = ordinary(score)
        joint = specialised(score)

        def review(record):
            room = reviewed.named.update.kit.amounts._input(record)
            chosen = joint if eligible(room, record["text"]) else normal
            return chosen(record)

        return review

    return factory


def prepare(model, root, directory, pin, weights, *, window=None, omission_panel=None):
    """Pin the extra weights to an intact, already verified full-room release."""
    doc = reviewed._read_manifest(directory, pin)
    update, head = reviewed.named._restore(
        directory / "recipe.json", doc["recipe"], directory / "address.safetensors"
    )
    prepared = reviewed.named.update._prepare(model, root, update, directory / "update.safetensors")
    parent, training, choose, opts, edits, purpose, guard = prepared
    mixed = options(opts, weights)
    if window is not None:
        import home_base_mixed_window as local

        if type(window) is not tuple or len(window) != 2:
            raise ValueError("expected_mixed_window_checkpoint")
        models = mixed["models"]
        heads = models["heads"]
        detector = local.restore(heads["omission"], *window)
        mixed = dict(mixed, models=dict(models, heads=dict(heads, omission=detector)))
    ordinary_config = prepared
    if omission_panel is not None:
        ordinary_config = (
            parent,
            training,
            choose,
            opts,
            dict(edits, power_omission=omission_panel),
            purpose,
            guard,
        )
    _, ordinary = reviewed._individual(directory, doc, head, ordinary_config)
    _, specialised = reviewed._individual(
        directory, doc, head, (parent, training, choose, mixed, edits, purpose, guard)
    )
    individual = select(ordinary, specialised)
    bound = sha(encoded([VERSION, pin, parent, [digest for _, digest in weights]]))
    if window is not None:
        bound = sha(encoded([local.VERSION, bound, window[1]]))
    if omission_panel is not None:
        bound = sha(encoded([bound, "omission", [m.withdrawal_design for m in omission_panel]]))

    def group(call):
        return reviewed.named.update.kit._reviewer(parent, call, opts, edits, purpose, guard)

    def build(score):
        return reviewed.named.update.groups.build(
            group, score, room_options=True, individual_factory=individual
        )

    return training, build, bound
