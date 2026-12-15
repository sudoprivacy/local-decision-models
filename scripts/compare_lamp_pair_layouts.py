"""Factorial replay of pair membership, recipient order and option order on a target 9B."""

import argparse
import hashlib
import json
from itertools import product
from math import fsum, isfinite, log
from pathlib import Path

from lamp_pair_power import CHOICES, combine, question
from score_lamp_pair_power import winner

PARTITIONS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
PAIRS = tuple(pair for partition in PARTITIONS for pair in partition)
ALL_PLANS = tuple("".join(p) for p in product("+.-", repeat=4))


def score_layout(engine, case, flip, reverse):
    from home_target_score import option_probabilities, score_option_rows

    options = CHOICES[::-1] if reverse else CHOICES
    pairs = [pair[::-1] if flip else pair for pair in PAIRS]
    questions = [question(case["text"], case["names"], pair, options) for pair in pairs]
    replies, elapsed = score_option_rows(engine, questions)
    scores = []
    for raw_pair, reply in zip(pairs, replies, strict=True):
        probs = option_probabilities(reply)
        winner(options, probs)  # Validate the actual model probability vector.
        canon = {
            opt if raw_pair[0] < raw_pair[1] or opt == "outside" else opt[::-1]: prob
            for opt, prob in zip(options, probs, strict=True)
        }
        scores.append(canon)
    return {"scores": scores, "ms": elapsed}


def partition_plans(scores):
    plans = []
    for index, partition in enumerate(PARTITIONS):
        votes = [winner(CHOICES, [row[k] for k in CHOICES]) for row in scores[2 * index : 2 * index + 2]]
        plans.append(combine(partition, votes))
    return plans


def room_log_scores(scores):
    """Combine all six pair scores for each possible complete room assignment."""
    if len(scores) != len(PAIRS):
        raise ValueError("Missing lamp pair")
    log_tables = []
    for row in scores:
        probabilities = [row[k] for k in CHOICES]
        if not all(isfinite(p) and 0 <= p <= 1 for p in probabilities) or abs(sum(probabilities) - 1) > 1e-4:
            raise ValueError("Invalid pair scores")
        log_tables.append({k: log(max(row[k], 1e-12)) for k in CHOICES})
    totals = {"outside": fsum(table["outside"] for table in log_tables)}
    for plan in ALL_PLANS:
        totals[plan] = fsum(table[plan[a] + plan[b]] for (a, b), table in zip(PAIRS, log_tables, strict=True))
    return totals


def best_room_plan(scores):
    """Pick the full room assignment best supported across all six lamp pairs."""
    totals = room_log_scores(scores)
    highest = max(totals.values())
    leaders = [v for v, value in totals.items() if value == highest]
    if len(leaders) == 1 and leaders[0] not in ("outside", "...."):
        return leaders[0]
    return None


def challenge():
    rooms = [("榕厅灯", "影壁灯", "画台灯", "廊尾灯"), ("吊桥灯", "琴房灯", "书格灯", "屏风灯")]
    cases = []
    for i, names in enumerate(rooms):
        a, b, c, d = names
        for text, want, kind in (
            (f"麻烦一亮一灭：{b}亮，{a}灭。", "-+..", "opposite"),
            (f"麻烦一亮一灭：{a}亮，{b}灭。", "+-..", "opposite"),
            (f"把{c}点亮。哦对了，{d}需要熄掉。", "..+-", "opposite"),
            (f"把{c}熄掉。哦对了，{d}需要点亮。", "..-+", "opposite"),
            (f"让{a}跟{c}一起亮，{b}跟{d}都灭。", "+-+-", "opposite"),
            (f"留下{a}不动，{d}给点上，另外两盏熄了吧。", ".--+", "opposite"),
            (f"{c}本来怎样就怎样；{a}、{b}都点亮，最后熄掉{d}。", "++.-", "opposite"),
            (f"我要{b}灭。{c}开起来。{a}也关，{d}不动。", "--+.", "opposite"),
            ("这一屋的灯都熄掉吧。", "----", "uniform"),
            (f"只留下{c}不要碰，剩下都点亮。", "++.+", "uniform"),
            (f"麻烦就{d}这一盏给我熄掉。", "...-", "uniform"),
            (f"给我演示一下该怎么说才能让{a}亮、{b}灭，不要真的动。", None, "quote"),
            (f"备忘里记一下：{a}熄掉，{b}点亮。", None, "quote"),
            (f"周五下午我再来让你开{c}关{d}。", None, "defer"),
            (f"先给窗帘开一半，还要熄掉{a}点亮{c}。", None, "mixed-other"),
            (f"一起打开{b}和楼顶那盏天线灯。", None, "unknown"),
        ):
            order = (0, 1, 2, 3) if i == 0 else (2, 3, 0, 1)
            cases.append(
                dict(
                    text=text,
                    names=[names[j] for j in order],
                    want="".join(want[j] for j in order) if want else None,
                    suite="challenge",
                    kind=kind,
                )
            )
    return cases


def cases(root):
    frozen = (root / "held.private.json").read_bytes()
    if hashlib.sha256(frozen).hexdigest() != json.loads((root / "design.json").read_bytes())["held"]:
        raise ValueError("Original holdout changed")
    held = json.loads(frozen)
    extra = challenge()
    if {r["text"] for r in held} & {r["text"] for r in extra}:
        raise ValueError("Challenge overlaps previous holdout")
    return held + extra


def run(root, arm):
    from home_target_score import load_engine
    from swift.model.decision_head import maybe_load_trained_scoring_head

    manifest = json.loads((root / "training.json").read_bytes())
    adapter = Path("/fixture/adapter") if arm == "reference" else root / manifest["checkpoint"]
    identity = manifest["parent" if arm == "reference" else "candidate"]
    if not all(
        hashlib.sha256((adapter / name).read_bytes()).hexdigest() == digest
        for name, digest in identity.items()
    ):
        raise ValueError("Adapter differs from the previous experiment")
    corpus = cases(root)
    engine = load_engine(root / "nf4", adapter)
    if not maybe_load_trained_scoring_head(engine.model, str(adapter)):
        raise ValueError("Missing scoring head")
    engine.template.truncation_strategy = "raise"
    engine.max_batch_size = len(PAIRS)
    with (root / f"layouts126-{arm}.jsonl").open("x", encoding="utf8") as output:
        for i, case in enumerate(corpus):
            layouts = {
                f"{flip}{reverse}": score_layout(engine, case, flip, reverse)
                for flip, reverse in product(range(2), repeat=2)
            }
            output.write(json.dumps({"i": i, "layouts": layouts}) + "\n")
            output.flush()
    print(json.dumps(dict(arm=arm, cases=len(corpus), questions=len(corpus) * 24)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["reference", "evaluate"])
    parser.add_argument("--root", type=Path, default=Path("/job"))
    args = parser.parse_args()
    run(args.root, args.arm)
