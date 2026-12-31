"""Offline classifier for the semantics of a *proposed* one-shot lamp delay.

No action is derived here. A reviewer can only withhold an existing proposal.
The 9B still sees the actual utterance. The reviewer's observations are invariant
to registered lamp spelling and to the spelling of the one bound duration.
"""

from __future__ import annotations

import random
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import home_base_delay_roles as roles
import home_base_delay_scope as scope
import home_base_request_purpose as purpose
import home_base_span_replay as weights
import home_base_target_spans as spans
import torch
from home_base_prepare import encoded, private_path, sha
from safetensors import safe_open
from safetensors.torch import save
from torch import nn

from ldm.mentor import preview

VERSION = "home.delay.semantics.v1"
CLASSES = ("once", "attribute", "timing", "repeat", "other")


def encode(room, text):
    """Preserve clause order, lamp coreference and surrounding timing qualifiers."""
    bound = roles.seconds(room, text)
    if bound is None:
        raise ValueError("missing_single_delay")
    masked = scope.view(room, text)
    clean = preview._local_amount_text(masked.text, lamps=())
    amounts = list(preview._AMOUNTS.finditer(clean))
    if len(amounts) != 1:
        raise ValueError("invalid_delay_span")
    (match,) = amounts
    if match[2] not in ("秒", "分钟") or int(match[1]) * (60 if match[2] == "分钟" else 1) != bound:
        raise ValueError("invalid_delay_span")
    # The numeric token is inserted directly, never interpreted as user text.
    start, end = match.span()
    symbols = [spans._symbol(ch) for ch in clean[:start]]
    symbols.append(spans.DIGIT)
    symbols.extend(spans._symbol(ch) for ch in clean[end:])
    return tuple(t for t in symbols if t not in (spans.PUNCT, spans.SPACE))


def _row(symbols):
    if (
        type(symbols) is not tuple
        or not 1 <= len(symbols) <= 300
        or not any(type(v) is int and v == spans.DIGIT for v in symbols)
        or any(
            not (type(v) is int and v == spans.DIGIT)
            and not (type(v) is str and len(v) == 1 and spans._symbol(v) == v)
            for v in symbols
        )
    ):
        raise ValueError("invalid_delay_symbols")
    return spans.Row(symbols, ())


class Classifier(purpose.Purpose):
    """Reuse the small CPU encoder, with a separate label space and checkpoint."""

    def __init__(self, chars):
        super().__init__(chars)
        self.output = nn.Linear(self.output.in_features, len(CLASSES), device="cpu")

    @torch.inference_mode()
    def predict(self, samples):
        if self.training:
            raise ValueError("evaluation_mode_required")
        out = self(*spans.batch([_row(s) for s in samples], self.lookup))
        if not out.isfinite().all().item():
            raise ValueError("nonfinite_semantics")
        return [CLASSES[v.index(max(v))] if v.count(max(v)) == 1 else "undecided" for v in out.tolist()]


def design(samples, *, seed, steps, size):
    return sha(encoded([VERSION, scope.signature(), CLASSES, seed, steps, size, samples]))


def fit(samples, *, held, seed, steps, size, seconds):
    """Each pair contrasts one complete delayed power request with a different intent."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if (
        any(type(v) is not int for v in (seed, steps, size, seconds))
        or not 0 <= seed < 2**31
        or not 1 <= steps <= 1200
        or not 2 <= size <= spans.MAX_BATCH
        or size % 2
        or not 1 <= seconds <= 300
        or not 1 <= len(samples) <= spans.MAX_ROWS // 2
        or not held
    ):
        raise ValueError("invalid_semantic_limits")
    deadline = monotonic() + seconds
    seen = {_row(row).symbols for row in held}
    rows, labels = [], []
    for positive, negative, reason in samples:
        if reason not in CLASSES[1:]:
            raise ValueError("invalid_contrast_class")
        for item, label in ((positive, 0), (negative, CLASSES.index(reason))):
            row = _row(item)
            if item in seen:
                raise ValueError("duplicate_or_held_semantics")
            seen.add(item)
            rows.append(row)
            labels.append(label)
    if set(labels) != set(range(len(CLASSES))):
        raise ValueError("missing_semantic_class")
    chars = spans.vocabulary(rows)
    rng = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = Classifier(chars)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
        for _ in range(steps):
            if monotonic() >= deadline:
                raise TimeoutError("semantic_deadline")
            pairs = rng.choices(range(len(samples)), k=size // 2)
            ids = [2 * i + offset for i in pairs for offset in (0, 1)]
            x, lens = spans.batch([rows[i] for i in ids], net.lookup)
            x.masked_fill_((x >= spans.FIRST) & (torch.rand(x.shape, device="cpu") < 0.08), spans.UNKNOWN)
            y = torch.tensor([labels[i] for i in ids], device="cpu")
            loss = nn.functional.cross_entropy(net(x, lens), y)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite_semantic_loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        if monotonic() >= deadline:
            raise TimeoutError("semantic_deadline")
    return net.eval().requires_grad_(False), chars


def _metadata(pin, chars):
    return dict(weights._metadata(pin, chars), version=VERSION, classes=sha(encoded(CLASSES)))


def _checked(state, chars):
    with torch.random.fork_rng(devices=[]):
        net = Classifier(chars)
    reference = net.state_dict()
    if reference.keys() != state.keys() or any(
        t.device.type != "cpu"
        or t.dtype != torch.float32
        or t.shape != reference[k].shape
        or not torch.isfinite(t).all()
        for k, t in state.items()
    ):
        raise ValueError("invalid_semantic_weights")
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False)


def serialize(net, *, pin, chars):
    if type(net) is not Classifier or net.training or net.lookup != spans.table(chars):
        raise ValueError("invalid_semantic_model")
    state = net.state_dict()
    _checked(state, chars)
    return save(state, metadata=_metadata(pin, chars))


@dataclass(frozen=True, repr=False)
class Review:
    path: Path
    digest: str
    pin: str
    chars: tuple[str, ...]

    def load(self):
        path = private_path(Path(self.path))
        if type(self.digest) is not str or not re.fullmatch("[0-9a-f]{64}", self.digest):
            raise ValueError("invalid_semantic_digest")
        weights._verify(path, self.digest)
        with safe_open(path, framework="pt", device="cpu") as f:
            if f.metadata() != _metadata(self.pin, self.chars):
                raise ValueError("wrong_semantic_design")
            net = _checked({k: f.get_tensor(k) for k in f.keys()}, self.chars)
        weights._verify(path, self.digest)
        return net


SCHEMA = "home.delay.reviewed.v1"


def build(path, catalog_pin, *, review, **options):
    """Score once with the pinned 9B. Only review proposals that survived binding."""
    evaluate = _bind(path, catalog_pin, (review,), options)

    def compare(text):
        _, result = evaluate(text)
        return result

    return compare


def paired(path, catalog_pin, *, reference, candidate, **options):
    """Collect the source and two independent reviews of that exact forward."""
    return _bind(path, catalog_pin, (reference, candidate), options)


def _bind(path, catalog_pin, reviews, options):
    import home_base_delay_local as local
    import home_base_room_service as rooms

    if any(type(review) is not Review for review in reviews):
        raise ValueError("missing_semantic_review")
    if len(reviews) == 2 and (reviews[0].pin == reviews[1].pin or reviews[0].digest == reviews[1].digest):
        raise ValueError("duplicate_semantic_review")
    loaded = tuple((review, review.load()) for review in reviews)
    source = rooms.catalog(path, catalog_pin)
    names = rooms._registered_names(source)
    original = local.build(path, catalog_pin, **options)

    def apply(text, result, review, net):
        prior = result["request_binding"]
        plans = deepcopy(result["proposals"])
        reason = "not_applicable"
        elapsed = 0.0
        if any(p["steps"] for p in plans.values()):
            start = monotonic()
            a, b = local.spellings(source, names, text)
            symbols = encode(a.room, a.text)
            if symbols != encode(b.room, b.text):
                raise ValueError("inconsistent_delay_spelling")
            (reason,) = net.predict([symbols])
            if reason != "once":
                plans = {k: dict(route="decline", steps=[], preserve=[]) for k in plans}
            elapsed = (monotonic() - start) * 1000
        binding = sha(encoded([SCHEMA, prior, review.pin, review.digest, reason, plans]))
        # Eligibility described the upstream scope check. Keep it separate
        # from the final decision to avoid suggesting a vetoed plan survived.
        return dict(
            schema=SCHEMA,
            request_binding=binding,
            source_binding=prior,
            mode="advice",
            inference_ms=result["inference_ms"],
            review_ms=elapsed,
            review=reason,
            scope_eligible=result["eligible"],
            proposals=plans,
            executed=False,
            scheduled=False,
            cloud=False,
        )

    def compare(text):
        result = original(text)
        results = tuple(apply(text, result, review, net) for review, net in loaded)
        rooms._current(path, catalog_pin)
        return (result, *results)

    return compare
