"""Contrast concrete device names with the abstract remainder of a catalog."""

from . import joint_power, joint_scope, scope_roles


def questions(text, catalog):
    """Keep the two named lamps and the direction question identical."""
    groups = joint_scope._scene(text, catalog)
    rest = groups["r"]
    if len(rest) != 2:
        raise ValueError("expected_four_lamps")
    outside = "和".join(rest)
    rows = scope_roles.questions(text, catalog)
    rows[2] = (
        {"用户原话": text, "这个房间所有的灯": list(catalog)},
        dict(
            kind="choice",
            question=(
                f"请判断{outside}这两盏灯。这句话中的开关要求是否也包括它们？"
                "注意整间房或排除例外后其余全部灯的要求。"
            ),
            options=[f"也要操作{outside}", f"{outside}都不动", "无法判断"],
        ),
        ("include", "preserve", "stop"),
    )
    return rows


def score(text, catalog, score_rows):
    return joint_power.score_batch(catalog, questions(text, catalog), score_rows)


def proposal(text, catalog, ballot):
    return scope_roles._decode(text, catalog, ballot, questions(text, catalog))
