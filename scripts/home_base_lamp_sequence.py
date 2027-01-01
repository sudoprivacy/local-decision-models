"""Offline diagnostics for keeping intermediate lamp states in the plan.

An ordered draft is deliberately incompatible with home.plan.v1. Never coerce
it into an immediate write, even if the desired final state looks unambiguous.
No device, cloud, scheduling or approval interfaces are present.
"""

from dataclasses import dataclass

import home_base_light_intent as light
import home_base_readout as linear
import home_base_speech_layers as layers
import home_base_speech_vote as speech
import torch
from home_base_prepare import encoded, sha

from ldm import home_base as home

VERSION = "home.offline.lamp-sequence.v1"
KINDS = ("single", "ordered", "uncertain", "withdrawn", "other")
DIRECTIONS = (("on",), ("off",), ("on", "off"), ("off", "on"))


@dataclass(frozen=True, repr=False)
class Draft:
    kind: str
    target: str | None = None
    preserve: str | None = None
    states: tuple[str, ...] = ()

    def __post_init__(self):
        if self.kind not in KINDS or type(self.states) is not tuple:
            raise ValueError("invalid_sequence_kind")
        if self.kind in KINDS[2:]:
            if self.target is not None or self.preserve is not None or self.states:
                raise ValueError("unexpected_sequence_goal")
            return
        for name in (self.target, self.preserve):
            home._text(name, 40)
        if (
            self.target == self.preserve
            or self.states not in DIRECTIONS
            or len(self.states) != (1 if self.kind == "single" else 2)
        ):
            raise ValueError("invalid_sequence_goal")


def _names(room, text):
    speech.question(text)
    if type(room) is not home.Room:
        raise ValueError("expected_catalog")
    pair = home._references(room, text)
    if len(pair) != 2 or any(item.kind != "lamp" for item in pair):
        raise ValueError("expected_two_lamps")
    return tuple(item.name for item in pair)


def _label(names, draft):
    if type(draft) is not Draft:
        raise ValueError("invalid_sequence_example")
    if not draft.states:
        return KINDS.index(draft.kind), None, None
    if {draft.target, draft.preserve} != set(names):
        raise ValueError("wrong_sequence_entities")
    return KINDS.index(draft.kind), names.index(draft.target), DIRECTIONS.index(draft.states)


def training_pin(room, examples, kit):
    """Bind roles, full order and exact text before reading model observations."""
    speech.contract(kit)
    if not 1 <= len(examples) <= linear.MAX_TRAIN:
        raise ValueError("invalid_sequence_training_size")
    data = []
    seen = set()
    for text, draft in examples:
        pair = _names(room, text)
        if text in seen:
            raise ValueError("duplicate_sequence_example")
        seen.add(text)
        data.append([sha(encoded(text)), pair, _label(pair, draft)])
    return sha(encoded([VERSION, layers.VERSION, speech.contract(kit), data]))


def _fit(x, labels, count, penalty=1.0):
    """Class-balanced multiclass ridge with an unpenalized intercept."""
    rows = linear._matrix(x, linear.MAX_TRAIN)
    if len(labels) != len(rows) or set(labels) != set(range(count)):
        raise ValueError("missing_sequence_class")
    center = rows.mean(dim=0)
    unit = linear._normalize(rows, center)
    target = torch.nn.functional.one_hot(torch.tensor(labels), count).double()
    scale = (target @ (len(rows) / (count * target.sum(0)))).unsqueeze(1)
    x_mean = (unit * scale).sum(0) / scale.sum()
    y_mean = (target * scale).sum(0) / scale.sum()
    a = (unit - x_mean) * scale.sqrt()
    b = (target - y_mean) * scale.sqrt()
    gram = a @ a.T
    gram.diagonal().add_(penalty)
    weight = a.T @ torch.linalg.solve(gram, b)
    bias = y_mean - x_mean @ weight
    if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
        raise ValueError("invalid_sequence_fit")
    return center, weight, bias


def _score(models, views):
    scores = []
    for (center, weight, bias), x in zip(models, views, strict=True):
        row = linear._matrix(x, linear.MAX_ROWS, width=len(center))
        scores.append(linear._normalize(row, center) @ weight + bias)
    combined = torch.stack(scores)
    if len(scores) != 9 or not torch.isfinite(combined).all():
        raise ValueError("invalid_sequence_scores")
    result = combined.unflatten(0, (3, 3)).median(1).values.median(0).values
    best, index = result.topk(2, dim=1)
    return [int(i[0]) if v[0] > v[1] else None for i, v in zip(index, best, strict=True)]


def _joint(label):
    # Keep the original ten labels stable. An optional out-of-scope class is last.
    kind, slot, direction = label
    if kind == 4:
        return 10
    return kind - 2 if slot is None else 2 + 4 * slot + direction


def _decode(names, kind, slot=None, direction=None):
    if kind is None or kind >= 2:
        return Draft("uncertain" if kind is None else KINDS[kind])
    if slot is None or direction is None:
        return Draft("uncertain")
    return Draft(KINDS[kind], names[slot], names[1 - slot], DIRECTIONS[direction])


@dataclass(frozen=True, repr=False)
class Comparison:
    joint: Draft
    factored: Draft
    agreed: Draft | None


@dataclass(frozen=True, repr=False)
class Study:
    kit: str
    training: str
    models: tuple
    direction_penalty: float = 1.0

    def predict(self, room, texts, features, *, kit, observed):
        if kit != self.kit or list(observed) != [sha(encoded(t)) for t in texts]:
            raise ValueError("wrong_sequence_observations")
        pairs = [_names(room, t) for t in texts]
        views = [x for x, _ in layers._columns(features, kit)]
        if len(views[0]) != len(pairs):
            raise ValueError("misaligned_sequence_features")
        columns = [_score(block, views) for block in self.models]
        replies = []
        for pair, direct, kind, slot, first, both in zip(pairs, *columns, strict=True):
            if direct == 10:
                joint = Draft("other")
            elif direct is None or direct < 2:
                joint = _decode(pair, None if direct is None else direct + 2)
            else:
                target, direction = divmod(direct - 2, 4)
                joint = _decode(pair, int(direction >= 2), target, direction)
            op = first if kind == 0 else (None if both is None else 2 + both)
            factored = _decode(pair, kind, slot, op)
            replies.append(Comparison(joint, factored, joint if joint == factored else None))
        return replies


def fit(room, examples, features, *, observed, held, kit, training, direction_penalty=1.0):
    """Training split only. Order is not shared with the feature extractor."""
    if type(direction_penalty) is not float or direction_penalty not in (1.0, 0.01):
        raise ValueError("invalid_direction_penalty")
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if training_pin(room, examples, kit) != training:
        raise ValueError("wrong_sequence_training")
    texts = [t for t, _ in examples]
    light.check_split(texts, held, [d.name for d in room.devices if d.kind == "lamp"])
    keys = [sha(encoded(t)) for t in texts]
    index = {key: i for i, key in enumerate(observed)}
    views = [x for x, _ in layers._columns(features, kit)]
    if len(views[0]) != len(keys) or len(observed) != len(keys) or set(index) != set(keys):
        raise ValueError("wrong_sequence_observations")
    targets = [_label(_names(room, text), draft) for text, draft in examples]
    extended = int(any(k == 4 for k, _, _ in targets))
    roles = (
        (10 + extended, [_joint(z) for z in targets]),
        (4 + extended, [k for k, _, _ in targets]),
        (2, [n for _, n, _ in targets]),
        (2, [v if k == 0 else None for k, _, v in targets]),
        (2, [v - 2 if k == 1 else None for k, _, v in targets]),
    )
    blocks = []
    for i, (n, labels) in enumerate(roles):
        positions = [index[h] for h, y in zip(keys, labels, strict=True) if y is not None]
        chosen = [y for y in labels if y is not None]
        penalty = direction_penalty if i in (3, 4) else 1.0
        blocks.append(tuple(_fit(x[positions], chosen, n, penalty) for x in views))
    return Study(kit, training, tuple(blocks), direction_penalty)
