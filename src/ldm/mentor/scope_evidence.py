"""Strict evidence categories for the offline scope comparison."""

from . import joint_scope, local_teacher, nine_wire, preview_source


def remaining(text, *, complete=local_teacher._complete):
    joint_scope._scene(text, tuple(nine_wire.LAMPS))
    data = preview_source.extract(text, complete=complete)
    span = data["片段"]
    if data["范围"] == "仅限点名" and span == "":
        return False
    if data["范围"] == "全体或剩余" and span.strip() and span in text:
        return True
    return None
