"""Compare complete dated scene proposals before and after each genuine model decision."""

import argparse
import json
from collections import Counter
from pathlib import Path


def index(rows, ids):
    keyed = {r["id"]: r for r in rows}
    if len(keyed) != len(rows) or set(keyed) != ids:
        raise ValueError("expected exactly one captured decision per case")
    return keyed


def accepted(case_id, routes, calendar, operations=None):
    row = calendar[case_id]
    a, b = row["forward"], row["reverse"]
    if routes[case_id]["action"] != "future_rule" or a["decision"]["action"] != "propose":
        return None
    if a["decision"] != b["decision"] or a["verified"] is not True or b["verified"] is not True:
        return None
    if operations is not None and any(operations[case_id][order]["action"] != "create"
                                      for order in ("forward", "reverse")):
        return None
    return a["decision"]


def summarize(cases, routes, scores, tool_cases, tool_rows):
    ids = {c["id"] for c in cases}
    all_ids = {c["id"] for c in tool_cases}
    if len(ids) != len(cases) or len(all_ids) != len(tool_cases) or not ids <= all_ids:
        raise ValueError("duplicate or missing cases")
    original = index([c for c in tool_cases if c["id"] in ids], ids)
    for c in cases:
        if any(original[c["id"]][key] != c[key] for key in ("text", "scenes")):
            raise ValueError("tool selection was not scored on the same original input")
    routes = index(routes, ids)
    scores = index(scores, ids)
    tools = index(tool_rows, all_ids)
    reach, plain, gated, fresh = Counter(), Counter(), Counter(), Counter()
    for case in cases:
        cid, expected = case["id"], case["expected"]
        reach[f'{expected["action"]}/{routes[cid]["action"]}'] += 1
        for counts, votes in ((plain, None), (gated, tools)):
            result = accepted(cid, routes, scores, votes)
            status = "withheld" if result is None else "exact" if result == expected else "wrong"
            counts[f'{expected["action"]}/{status}'] += 1
    for c in tool_cases:
        if c["id"] in ids:
            continue
        a, b = [tools[c["id"]][order]["action"] for order in ("forward", "reverse")]
        fresh["all"] += 1
        fresh["both_name_correct_tool"] += a == b == c["tool"]
        if c["tool"] == "create":
            fresh["explicit_create"] += 1
            fresh["recognized_create"] += a == b == "create"
        else:
            fresh["not_create"] += 1
            fresh["wrong_create"] += a == b == "create"
    return {"room_scorer": reach, "room_then_calendar": plain, "with_tool_selection": gated,
            "additional_operation_cases": fresh}


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "routes", "calendar", "tool_cases", "tool_scores"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = summarize(json.loads(args.cases.read_bytes())["cases"], read_rows(args.routes),
                       read_rows(args.calendar), json.loads(args.tool_cases.read_bytes())["cases"],
                       read_rows(args.tool_scores))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
