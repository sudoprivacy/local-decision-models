"""Catalog-only lamp families shared by the scorer and the native review host."""

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

from ldm import home_base as h

_SUFFIX = re.compile(r"(.+?)([0-9]+)$")
_NUMBER = r"[\d〇零一二两三四五六七八九十百]+"
_COUNT = re.compile(rf"(每\s*|第\s*)?({_NUMBER})\s*(?:盏|条|个|只|根)(?!房间)")
_SELECTOR = re.compile(rf"[\s#第号编号\-]*(?:{_NUMBER}|[A-Za-z])")
_COUNTS = {c: i for i, c in enumerate("零一二三四五六七八九十")} | {"两": 2}


@dataclass(frozen=True, repr=False)
class Family:
    alias: str
    members: tuple[str, ...]


def _norm(text):
    return unicodedata.normalize("NFKC", text).casefold()


def _candidates(room, *, shared_endings=False):
    groups = defaultdict(list)
    endings = defaultdict(list)
    for d in room.devices:
        if d.kind != "lamp":
            continue
        m = _SUFFIX.fullmatch(d.name)
        if m and len(m[1]) >= 2 and m[1].strip() == m[1]:
            groups[m[1]].append((int(m[2]), d.name))
        if shared_endings:
            # A common noun can be a candidate, never proof of membership.
            # Exclude one-character endings and the full fixture name.
            for start in range(1, len(d.name) - 1):
                ending = d.name[start:]
                if re.fullmatch(r"[\u4e00-\u9fff]+", ending):
                    endings[ending].append(d.name)
    for stem, items in groups.items():
        if len(items) >= 2:
            yield Family(stem, tuple(name for _, name in sorted(items)))
    for alias, members in endings.items():
        if len(members) >= 2:
            yield Family(alias, tuple(sorted(members)))


def _find(room, text, site, *, shared_endings=False):
    candidates = {f.alias: f for f in _candidates(room, shared_endings=shared_endings)}
    # Longest exact name wins. An existing plain device name cannot be
    # reinterpreted as an alias for other devices.
    virtual = tuple(h.Device(n, "lamp") for n in candidates)
    spans = h._reference_spans(room.devices + virtual, text)
    hits = [(start, end, candidates[d.name]) for start, end, d in spans if d.name in candidates]
    if not hits:
        return None
    if len(hits) != 1:
        raise ValueError("ambiguous_lamp_set")
    _, end, family = hits[0]
    alias = family.alias
    suffix = _norm(text[end:])
    if _SELECTOR.match(suffix) and not suffix.startswith(("一起", "一并", "一律", "一下")):
        raise ValueError("unknown_lamp_member")
    # Mixed series, other devices or scenes sharing the same words, and
    # explicit member exceptions must not silently widen the candidate set.
    ending = shared_endings and all(n.endswith(alias) for n in family.members)
    ungrouped = [_norm(d.name) for d in room.devices if d.name not in family.members]
    if (
        (not ending and family.members != tuple(alias + str(i + 1) for i in range(len(family.members))))
        or any((_norm(alias) in n if shared_endings else n.startswith(_norm(alias))) for n in ungrouped)
        or any(_norm(alias) in _norm(n) for n in site)
        or any(d.name in family.members for _, _, d in spans)
    ):
        raise ValueError("ambiguous_lamp_set")
    for ordinal, num in _COUNT.findall(_norm(text)):
        number = int(num) if num.isdecimal() else _COUNTS.get(num)
        if ordinal.strip() == "每" and number == 1:
            continue
        if ordinal or number != len(family.members):
            raise ValueError("ambiguous_lamp_count")
    return family
