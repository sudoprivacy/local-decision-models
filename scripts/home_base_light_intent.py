"""Train an offline veto for immediate, single-stage lighting requests.

Use paired contrasts, frozen 9B observations and an independently pinned split.
A positive margin is a language judgement only. No device or planner access.
"""

import re
import unicodedata
from dataclasses import dataclass

import home_base_pair_readout as paired
import home_base_speech_layers as layers
import home_base_speech_runtime as runtime
import home_base_speech_vote as speech
import torch
from home_base_prepare import encoded, sha

VERSION = "home.offline.light-intent.v1"


def _key(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def check_split(train, held, names):
    """Reject duplicates and renamed templates before any fitting.

    A caller still needs to group semantic paraphrases before making the split.
    Canonicalization is confined to this audit, never used for inference.
    """
    if (
        not isinstance(names, (tuple, list))
        or not names
        or any(type(n) is not str or not n.strip() for n in names)
    ):
        raise ValueError("expected_registered_names")
    literals = sorted({_key(n) for n in names}, key=len, reverse=True)
    device = re.compile("|".join(map(re.escape, literals)))

    def patterns(rows):
        if not isinstance(rows, (list, tuple)) or not rows:
            raise ValueError("empty_intent_split")
        forms = set()
        for text in rows:
            speech.question(text)
            masked = device.sub("\x00", _key(text))
            form = re.sub(r"\d+", "#", "".join(c for c in masked if c.isalnum() or c == "\x00"))
            if not form:
                raise ValueError("empty_intent_template")
            forms.add(form)
        if len(set(rows)) != len(rows):
            raise ValueError("duplicate_intent_text")
        return forms

    if patterns(train) & patterns(held):
        raise ValueError("shared_intent_template")


def training_pin(rows, labels):
    """Bind every label to its original text, including ordered pair boundaries."""
    if (
        not isinstance(rows, (tuple, list))
        or not isinstance(labels, (tuple, list))
        or len(rows) != len(labels)
        or len(rows) % 2
        or not 2 * paired.FOLDS <= len(rows) <= 2 * paired.MAX_PAIRS
        or any(type(x) is not int or x not in (0, 1) for x in labels)
        or any(a == b for a, b in zip(labels[::2], labels[1::2], strict=True))
    ):
        raise ValueError("invalid_intent_contrasts")
    for text in rows:
        speech.question(text)
    if len(set(rows)) != len(rows):
        raise ValueError("duplicate_intent_text")
    return sha(encoded([[sha(encoded(t)), y] for t, y in zip(rows, labels, strict=True)]))


def metadata(kit, training):
    speech.contract(kit)
    if type(training) is not str or not re.fullmatch("[0-9a-f]{64}", training):
        raise ValueError("invalid_intent_digest")
    return {"version": VERSION, "kit": kit, "train": training}


def fit(features, rows, labels, *, kit, training, held, names, observed):
    """Match each observed row digest to the frozen contrasts before fitting."""
    from safetensors.torch import save

    spec = metadata(kit, training)
    if training_pin(rows, labels) != training:
        raise ValueError("different_intent_training")
    check_split(rows, held, names)
    if (
        not isinstance(observed, (tuple, list))
        or not isinstance(features, torch.Tensor)
        or features.ndim != 4
        or features.shape[0] != len(rows)
        or len(observed) != len(rows)
        or any(type(k) is not str for k in observed)
    ):
        raise ValueError("invalid_intent_observations")
    positions = {key: i for i, key in enumerate(observed)}
    expected = [sha(encoded(t)) for t in rows]
    if set(positions) != set(expected):
        raise ValueError("mismatched_intent_observations")
    models = layers.fit(features[[positions[k] for k in expected]], labels, kit=kit)
    tensors = {}
    for model, (block, view) in zip(
        models, ((i, v) for i in (*layers.LAYERS, "final") for v in layers.VIEWS), strict=True
    ):
        for name in ("center", "weight", "intercept"):
            tensors[f"{block}_{view}_{name}"] = (
                torch.as_tensor(getattr(model, name), dtype=torch.float64).contiguous().clone()
            )
    return save(tensors, metadata=spec)


@dataclass(frozen=True, repr=False)
class Intent:
    kit: str
    models: tuple
    training: str

    @classmethod
    def load(cls, path, *, digest, kit, training):
        """Only accept a lighting head trained on the specified contrasts and model."""
        spec = metadata(kit, training)
        return cls(kit, runtime._readouts(path, digest, kit, spec), training)

    def classify(self, engine, head, score, text):
        """One unmodified utterance per call. No prediction on an invalid forward."""
        return runtime.classify(engine, head, score, self.models, self.kit, text)

    def margins(self, features):
        return layers.margins(self.models, features, kit=self.kit)


def compare_order(engine, head, score, text, *, general, order):
    """Private diagnostic only. Compare the general and sequence votes on one pass."""
    if (
        not isinstance(general, Intent)
        or not isinstance(order, Intent)
        or general.kit != order.kit
        or general.training == order.training
        or general.models is order.models
    ):
        raise ValueError("expected_distinct_compatible_readouts")
    features = runtime.observation(engine, head, score, text)
    (general_margin,) = general.margins(features)
    (order_margin,) = order.margins(features)
    return general_margin > 0, order_margin > 0


def shadow_counts(turns):
    """Compare vetoes against validated synthetic room advice, never produce actions.

    Each row supplies the original text, unpacked advice and both language votes.
    The caller separately grades exact goals against the frozen fixture.
    """
    import home_base_room_service as service

    from ldm.mentor.keep_overlap import _candidate

    names = ("original", "general", "unrestricted_order", "scoped_order")
    counts = dict.fromkeys(names, 0)
    seen = set()
    for text, checked, general, order in turns:
        speech.question(text)
        if text in seen or type(general) is not bool or type(order) is not bool:
            raise ValueError("invalid_order_observation")
        seen.add(text)
        if (
            type(checked) is not dict
            or checked.get("cloud") is not False
            or checked.get("scheduled") is not False
            or type(checked.get("scope_batches")) is not int
            or checked["scope_batches"] not in (0, 1)
        ):
            raise ValueError("invalid_order_advice")
        plan = checked.get("plan")
        service._advice(plan)
        if plan["route"] != "write":
            continue
        applicable = _candidate({"text": text}, checked)
        counts["original"] += 1
        counts["general"] += general
        counts["unrestricted_order"] += general and order
        counts["scoped_order"] += general and (not applicable or order)
    return counts
