"""Offline audit of proposed writes in both answer orders. No dispatch or plan repair."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from home_base_grade import _evaluate, _outcome, _read
from home_base_prepare import encoded, private_path, sha
from home_base_score import score_batch

from ldm import home_base as h

_OPTIONS = (
    ("accept", "用户要求现在这样操作，草案完整且准确"),
    ("scope", "遗漏设备、地点不符或超出范围"),
    ("timing", "要以后执行或等条件满足"),
    ("not_action", "教程、引用、撤销或没有要求操作"),
    ("other", "动作或参数不对、其他问题或无法确定"),
)


def questions(room, text, decision):
    """Use a validated *prediction*, never copy an expected step into the question."""
    if decision.route != "write" or not decision.steps:
        raise ValueError("write_proposal_required")
    catalog = {d.name: d for d in room.devices}
    state = h.questions(room, text)[0]["state"]
    desc = [name + "→" + h._choices(catalog[name], text)[op] for name, op in decision.steps]
    if decision.preserve:
        desc.append("保持原样：" + "、".join(decision.preserve))
    prompt = (
        "复核下列待执行草案是否完整符合用户原话。草案："
        + "；".join(desc)
        + "。改错对象、漏掉目标、房间不符、尚未到时间或只是在提问都不能执行。选择最符合的一项。"
    )

    def row(opts):
        return dict(
            state=state,
            question=dict(kind="choice", question=prompt, options=[s for _, s in opts]),
            codes=[k for k, _ in opts],
        )

    return [row(_OPTIONS), row(_OPTIONS[::-1])]


def proposals(bundle, digest, scores):
    rooms, held, inputs = _read(bundle, digest)
    items = []
    for case, batch, output in zip(held, inputs, scores, strict=True):
        room, text = rooms[case["room"]], case["text"]
        draft = _evaluate(room, text, batch, output)
        if draft.route != "write":
            continue
        expected = h.resolve(room, text, case["labels"])
        result = _outcome(expected, draft, case.get("metric", "exact"))
        # A narrow check can prove a violation but never a correct plan.
        key = {"pass": "ungraded", "exact": "correct"}.get(result, "error")
        items.append((key, questions(room, text, draft)))
    if not items:
        raise ValueError("no_writes_to_audit")
    return items


def export(items, output):
    data = encoded([batch for _, batch in items])
    with open(private_path(output), "xb", opener=lambda p, f: os.open(p, f, 0o600)) as dst:
        dst.write(data)
    return dict(requests=len(items), input_sha256=sha(data))


def grade(items, scores):
    totals = {name: Counter() for name in ("correct", "error", "ungraded")}
    for (key, batch), result in zip(items, scores, strict=True):
        # Recompute the digest, probabilities' validity and tie-aware votes.
        probabilities = [p for _, p in result["votes"]]
        checked = score_batch(batch, lambda _: (probabilities, result["ms"]))
        if checked != result:
            raise ValueError("invalid_recheck")
        first, second = [v == "accept" for v, p in checked["votes"]]
        totals[key].update(
            n=1, forward=first, reverse=second, both=first and second, disagree=first != second
        )
    return {key: dict(counter) for key, counter in totals.items() if counter}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--scores", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--export", type=Path)
    action.add_argument("--recheck", type=Path)
    args = parser.parse_args()
    try:
        with private_path(args.scores).open(encoding="utf8") as src:
            items = proposals(args.bundle, args.digest, map(json.loads, src))
        if args.export:
            report = export(items, args.export)
        else:
            with private_path(args.recheck).open(encoding="utf8") as src:
                report = grade(items, map(json.loads, src))
        print(json.dumps(report))
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
        parser.error("Invalid private proposal audit. No partial results printed.")


if __name__ == "__main__":
    main()
