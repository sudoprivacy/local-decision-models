"""Offline paired test of spoken instructions. Export aggregates, never the employee text."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median

from audit_lamp_contrasts import PASSIVE


def voice_cases(one, other, family, first):
    """Inputs in alternating starting states, held apart from the original paired task."""
    for verb, short, op in [("点亮", "开", "turn_on"), ("熄灭", "关", "turn_off")]:
        for text in (
            f"这边的灯先别全{short}啊",
            f"不是让你把全部灯{short}了",
            f"灯都用不着{short}，就这样",
            f"我暂时不打算{verb}屋里的灯",
            f"不要给我把全屋照明都{verb}",
            f"别去{short}那两条{family}",
            f"现在不需要{verb}{family}",
            f"{one}先别{short}了哈",
            f"{first}和{other}都不用{short}",
            f"我没要你{verb}{one}跟{other}",
            f"要{verb}所有灯应该说什么",
            f"再过一刻钟才{short}灯，先别动",
        ):
            yield "stay", text, "stay", 0
        for name, count, phrases in (
            ("all", 4, (f"屋里这些灯，你帮我全{short}一下吧", f"这间屋子的每一盏灯都帮忙{verb}一下",
                        f"办公室所有的灯都{short}一下")),
            ("strip", 2, (f"帮我把两条{family}都{verb}", f"那两根{family}给我{short}了吧")),
            ("one", 1, (f"劳驾帮我{short}下{one}", f"能给我把{one}{verb}吗")),
            ("except", 3, (f"留着{other}别动，其他灯都给我{short}了", f"只把{other}以外的灯都{verb}")),
            ("both", 2, (f"麻烦{short}下{one}和{other}", f"把{other}、{one}一块儿{verb}吧")),
        ):
            for text in phrases:
                yield name, text, op, count


def grade(row, spec):
    kind, _, goal, count = spec
    if row["kind"] != kind or row["goal"] != goal or row["executed"] is not False:
        raise ValueError("Unexpected test case or device execution")
    op, write, exact, n = (row[k] for k in ("op", "write", "exact", "n"))
    if type(write) is not bool or type(exact) is not bool or type(n) is not int or not 0 <= n <= 4:
        raise ValueError("Missing action, exact-set verdict or number of targets")
    if (op in PASSIVE) == write:
        raise ValueError("Unverified action classification")
    if goal == "stay":
        if exact == write:
            raise ValueError("Inconsistent non-execution verdict")
        return "wrong" if write else "withheld"
    if exact:
        # The runner compared the entire target set. Count alone never certifies a match.
        if op != goal or n != count or not write:
            raise ValueError("Direction or number of targets disagrees with the full-set verdict")
        return "exact"
    return "wrong" if write else "unresolved"


def summarize(rows):
    cases = list(voice_cases("A", "B", "C", "C1"))
    records = {}
    for row in rows:
        i, arm, ms = row["i"], row["mode"], row["ms"]
        if type(i) is not int or not 0 <= i < len(cases) or type(arm) is not bool or (i, arm) in records:
            raise ValueError("Unpaired or duplicate case")
        if type(ms) not in (float, int) or not math.isfinite(ms) or ms <= 0:
            raise ValueError("Missing measured request time")
        records[i, arm] = grade(row, cases[i]), ms
    if len(records) != 2 * len(cases):
        raise ValueError("Incomplete comparisons")
    changes = defaultdict(Counter)
    metrics = defaultdict(lambda: defaultdict(list))
    for i, (kind, _, _, _) in enumerate(cases):
        before, after = records[i, False][0], records[i, True][0]
        changes[kind][f"{before} -> {after}"] += 1
        for arm, label in [(False, "original"), (True, "candidate")]:
            metrics[label]["non_immediate" if kind == "stay" else "power"].append(records[i, arm])
    report = {"transitions": dict(changes)}
    for label, cohorts in metrics.items():
        report[label] = {}
        for cohort, values in cohorts.items():
            times = sorted(t for _, t in values)
            report[label][cohort] = dict(total=len(times), verdicts=Counter(x for x, _ in values),
                                         median_ms=round(median(times), 2), p95_ms=times[math.ceil(.95 * len(times)) - 1])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replies", type=Path)
    with parser.parse_args().replies.open(encoding="utf8") as stream:
        print(json.dumps(summarize(map(json.loads, stream)), sort_keys=True))
