"""Offline review of a missing scene name after the scene intent and subject votes agree."""

from compare_scene_timing import strong_nomination
from home_registered_scene import scene_catalog


def review_title(raw, catalog, route, votes):
    """Leave ties, non-scene turns, and multi-entry catalogs with the original route."""
    registered = scene_catalog(catalog)
    if route != "clarify_scene" or len(registered) != 1:
        return None
    if votes != [("scene_intent", [True]), ("default", [None]), ("default", ["scene"])]:
        return None
    if votes[0][1][0] is not True:
        return None
    title, _ = next(iter(registered.values()))
    return title if raw != title and raw.count(title) == 1 else None


def evidence(raw, title, review, purpose, timing, context):
    """Summarize the limiting factor. All cases remain observations, never actions."""
    if not title or raw.count(title) != 1:
        raise ValueError("A unique nominated name is required")
    suffix = raw.partition(title)[-1]
    if not strong_nomination(review, title) or len(review) != 3 + bool(suffix):
        return "name_or_speaker"
    if timing != "now":
        return "timing"
    if context != ["operate", "now", "yes"]:
        return "context"
    if purpose == "operate":
        return "concordant"
    if purpose in {"rule", "hold"}:
        return "timing_conflict"
    return "other_purpose"
