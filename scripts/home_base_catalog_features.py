"""Local features for an offline coverage classifier alongside the frozen 9B head.

Names that were matched by the ordinary binder are collapsed to typed markers.
Unmatched text remains private. A vector is not a redacted or exportable text.
No routing choices, list of verbs, or device commands live here.
"""

from __future__ import annotations

import hashlib
import unicodedata
from types import SimpleNamespace

import torch
from home_base_features import _check_review
from home_base_readout import MAX_ROWS, MAX_TRAIN, _matrix

from ldm import home_base as h

WIDTH = 4096
VERSION = "home.coverage.grams.v1"


def _literal(text):
    for ch in unicodedata.normalize("NFKC", text).casefold():
        if not ch.isspace() and not unicodedata.category(ch).startswith("P"):
            yield "N" if ch.isdecimal() else "C" + ch


def tokens(question):
    """Encode the existing review input without changing any model question."""
    _check_review(question)
    state = question["state"]
    words = state["用户原话"]
    names = state["点名对象"]
    h._text(words, 300)
    h._text(state["房间"], 40)
    if type(names) is not dict or len(names) > 64:
        raise ValueError("invalid_name_list")
    for name, kind in names.items():
        h._text(name, 40)
        if name != name.strip() or kind not in h.KINDS.values():
            raise ValueError("invalid_binding")
    spans = h._reference_spans([SimpleNamespace(name=n) for n in names], words)
    if list(dict.fromkeys(item.name for _, _, item in spans)) != list(names):
        raise ValueError("invalid_name_order")
    result = ["B"]
    cursor = 0
    indices = {name: i for i, name in enumerate(names)}
    for start, end, item in spans:
        result.extend(_literal(words[cursor:start]))
        result.append(f"D{indices[item.name]}/{names[item.name]}")
        cursor = end
    result.extend(_literal(words[cursor:]))
    result.append("E")
    return tuple(result)


def _project(row):
    terms = tokens(row)
    # Signed hashing fixes the vocabulary before any data is seen. The selection
    # of positions is independent of the command's language and the labels.
    counts = {}
    for size in (1, 2, 3):
        for i in range(len(terms) + 1 - size):
            key = "\0".join(terms[i : i + size]).encode()
            index = int.from_bytes(hashlib.blake2s(key, digest_size=4).digest(), "big")
            slot = index % WIDTH
            counts[slot] = counts.get(slot, 0) + (1 if index & WIDTH else -1)
    return counts


def project(questions):
    if type(questions) not in (list, tuple) or not 1 <= len(questions) <= MAX_ROWS:
        raise ValueError("invalid_questions")
    out = torch.zeros(len(questions), WIDTH, dtype=torch.float32, device="cpu")
    rows, cols, values = [], [], []
    for j, q in enumerate(questions):
        for index, count in _project(q).items():
            rows.append(j)
            cols.append(index)
            values.append(count)
    out[rows, cols] = torch.tensor(values, dtype=out.dtype, device="cpu")
    return out


def _unit(matrix):
    lengths = torch.linalg.vector_norm(matrix, dim=1, keepdim=True)
    if not lengths.isfinite().all().item() or (lengths <= 1e-12).any().item():
        raise ValueError("invalid_row_norm")
    return matrix / lengths


def joint(features, questions):
    """Each modality contributes unit length per request. No held-out statistics."""
    x = _matrix(features, MAX_ROWS, width=WIDTH)
    if len(x) != len(questions):
        raise ValueError("unaligned_features")
    return torch.cat((_unit(x), _unit(project(questions).double())), dim=1)


def training_centers(features, questions):
    """Two rows fitted only to the same training inputs as the readout."""
    x = _matrix(features, MAX_TRAIN, width=WIDTH)
    if len(x) != len(questions) or len(x) < 2:
        raise ValueError("invalid_training_pairs")
    y = project(questions).double()
    return torch.stack((x.mean(dim=0), y.mean(dim=0)))


def centered(features, questions, centers):
    """Center modalities separately before giving each one the same norm."""
    x = _matrix(features, MAX_ROWS, width=WIDTH)
    means = _matrix(centers, 2, width=WIDTH)
    if len(x) != len(questions) or len(means) != 2:
        raise ValueError("unaligned_features")
    y = project(questions).double()
    return torch.cat((_unit(x - means[0]), _unit(y - means[1])), dim=1)
