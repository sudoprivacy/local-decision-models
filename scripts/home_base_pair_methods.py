"""Pinned local review formats. No field messages, execution, or choice based on answers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable

import home_base_pair_inventory as inventory
import home_base_pair_levels as levels
import home_base_pair_protection as protection
import home_base_pair_targets as targets
import home_base_pair_verdict as verdict

REVISION_VERSION = "home.shadow.dual_lamp.revision.v1"
EXPLAINED_VERSION = "home.shadow.dual_lamp.explained.v1"
EXPLANATION = "\n输出字段“不操作的灯”只能填以下一种。两盏都需要改变时填“都要调整”。两盏都不必改变时填“两盏都不动”。只保留一盏时才填保留的那个灯名。不明确时填“暂不确定”。"


def explained_question(text, names):
    prompt, source, schema, limit = protection.question(text, names)
    return prompt + EXPLANATION, source, schema, limit


@dataclass(frozen=True)
class Reviewer:
    version: str
    question: Callable
    parse: Callable


_METHODS = {
    item.version: item
    for item in (
        Reviewer(verdict.VERSION, verdict.question, verdict.parse),
        Reviewer(REVISION_VERSION, partial(verdict.question, revision=True), verdict.parse),
        Reviewer(protection.VERSION, protection.question, protection.parse),
        Reviewer(EXPLAINED_VERSION, explained_question, protection.parse),
        Reviewer(targets.VERSION, targets.question, targets.parse),
        Reviewer(inventory.VERSION, inventory.question, inventory.parse),
        Reviewer(levels.VERSION, levels.question, levels.parse),
    )
}
VERSIONS = tuple(_METHODS)


def reviewer(version=None, *, revision=False, protect_first=False):
    """Preserve the archived trials' switches, rejecting any combination with a version."""
    if (
        type(revision) is not bool
        or type(protect_first) is not bool
        or (revision and protect_first)
        or (version is not None and (revision or protect_first))
    ):
        raise ValueError("invalid_review_variant")
    if version is None:
        if revision:
            version = REVISION_VERSION
        elif protect_first:
            version = protection.VERSION
        else:
            version = verdict.VERSION
    if type(version) is not str or version not in _METHODS:
        raise ValueError("invalid_shadow_version")
    return _METHODS[version]
