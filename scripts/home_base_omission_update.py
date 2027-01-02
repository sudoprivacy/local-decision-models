"""Validate and apply a vocabulary-only update to offline omission review.

No text is rewritten. A bidirectional tagger may change its score on an earlier
word when a new symbol appears later. Keep every old alert on a position outside
the vocabulary update, as well as every alert from the new model.
"""

from dataclasses import dataclass

import home_base_address_review as address
import home_base_registered_lamp as registered
import torch

spans = address.spans
VERSION = "home.catalog.omission-update.v1"


def _identical(first, second):
    return first.lookup == second.lookup and all(
        torch.equal(v, second.state_dict()[name]) for name, v in first.state_dict().items()
    )


def _extension(original, updated):
    if not original.lookup.keys() < updated.lookup.keys():
        raise ValueError("expected_larger_omission_vocabulary")
    for model in (original, updated):
        if model.lookup != spans.table(tuple(sorted(model.lookup))):
            raise ValueError("unexpected_embedding_order")
    indices = list(range(spans.FIRST)) + [updated.lookup[c] for c in sorted(original.lookup)]
    for name, value in updated.state_dict().items():
        previous = original.state_dict()[name]
        if not torch.equal(previous, value[indices] if name == "embed.weight" else value):
            raise ValueError("changed_original_omission_parameters")
    return frozenset(updated.lookup.keys() - original.lookup.keys())


def _retain(previous, current, added):
    """Half-open codepoint intervals. A straddling old interval survives intact."""
    keep = [span for span in previous if not all(i in added for i in range(*span))]
    merged = []
    for lo, hi in sorted(keep + list(current)):
        if not merged or merged[-1][1] < lo:
            merged.append((lo, hi))
        else:
            merged[-1] = merged[-1][0], max(hi, merged[-1][1])
    return tuple(merged)


@dataclass(frozen=True, repr=False)
class Review:
    previous: spans.Tagger
    current: spans.Tagger
    contextual: spans.Tagger
    added: frozenset[str]
    binding: str

    def alerts(self, room, text, registry):
        row = spans.encode(room, text)
        positions = {
            start for sym, (start, _) in zip(row.symbols, row.offsets, strict=True) if sym in self.added
        }

        def detect(model):
            bound = address.bind(model, self.contextual, room, text, registry)
            return address._alerts(bound, row)

        prior = detect(self.previous)
        if not positions:
            return prior
        return _retain(prior, detect(self.current), positions)


def load(original, original_digest, update, update_digest):
    """Verify both complete private releases, including the unchanged room specialist."""
    previous, contextual = registered._load_review(original, original_digest)
    current, other = registered._load_review(update, update_digest)
    if not _identical(contextual, other):
        raise ValueError("changed_room_specialist")
    added = _extension(previous, current)
    key = registered.sha(registered.encoded([VERSION, original_digest, update_digest]))
    return Review(previous, current, contextual, added, key)
