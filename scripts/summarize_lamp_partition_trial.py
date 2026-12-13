"""Summarize private paired R45 receipts, counting both device orders separately."""
import argparse
import json
from collections import Counter
from pathlib import Path


def read_rows(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def summarize(folder):
    review = read_rows(folder / "review-results.private.jsonl")
    endpoint = read_rows(folder / "results.private.jsonl")
    arms = ("baseline", "trained")
    design = json.loads((folder / "held.private.json").read_bytes())
    ids = {(i, a, rev) for i in range(len(design["rows"])) for a in arms for rev in (False, True)}
    assert len(review) == len(ids) and {(r["row"], r["arm"], r["reverse"]) for r in review} == ids
    field_cases = len(json.loads((folder / "field.private.json").read_bytes()))
    ids = {(kind, i, rev) for kind, size in [("blind", len(design["cases"])), ("office_replay", field_cases)]
           for i in range(size) for rev in (False, True)}
    assert len(endpoint) == len(ids) and {(r["kind"], r["case"], r["reverse"]) for r in endpoint} == ids
    report = {}
    for arm in arms:
        matrix = Counter((r["expected"], r["answer"]) for r in review if r["arm"] == arm)
        assert sum(matrix.values()) == 2 * len(design["rows"])
        report[arm] = {"review": {f"{x}_as_{y}": matrix[x, y]
                                   for x in ("exact", "different") for y in ("exact", "different")}}
        for kind in ("blind", "office_replay"):
            selected = [r for r in endpoint if r["kind"] == kind]
            result = {}
            for category, rows in (("instructions", [r for r in selected if r["has_targets"]]),
                                   ("explanations", [r for r in selected if not r["has_targets"]])):
                if rows:
                    result[category] = dict(total=len(rows), correct=sum(r[arm]["correct"] for r in rows),
                                            incorrect_action=sum(r[arm]["wrong_write"] for r in rows),
                                            review_reached=sum(bool(r[arm]["review"]) for r in rows))
            report[arm][kind] = result
    for kind in ("blind", "office_replay"):
        rows = [r for r in endpoint if r["kind"] == kind]
        report[kind + "_paired"] = dict(improved=sum(not r["baseline"]["correct"] and r["trained"]["correct"] for r in rows),
                                        regressed=sum(r["baseline"]["correct"] and not r["trained"]["correct"] for r in rows))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(summarize(parser.parse_args().folder), ensure_ascii=False, indent=2))
