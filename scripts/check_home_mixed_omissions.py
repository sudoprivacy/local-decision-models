"""Check whether a curtain-only plan omits requested lighting work, using the unchanged utterance."""
from check_home_mixed_plan_trial import CASES, HOLDOUT, one_vote, run_review
from home_mixed_plan_training import TRANSFER

CONTRAST = (
    ("其他范围", "床头灯给我关掉，帘子也要彻底合上。", "other", "close"),
    ("单动作", "床头灯别关，只需要把帘子彻底合上。", "none", "close"),
    ("其他范围", "请打开窗帘，还要让书桌灯亮一点。", "other", "open"),
    ("单动作", "请打开窗帘，书桌灯已经够亮，不用动。", "none", "open"),
    ("其他范围", "把帘拉严，灯只处理阅读灯，给它断电。", "other", "close"),
    ("单动作", "阅读灯的调整取消，只要把帘拉严。", "none", "close"),
    ("其他范围", "除了壁灯都灭掉，再拉开窗帘。", "other", "open"),
    ("双动作", "包括壁灯在内每盏都灭掉，再拉开窗帘。", "off", "open"),
    ("双动作", "帘布拉到底合严实，屋里的灯一齐亮。", "on", "close"),
    ("单动作", "帘布拉到底合严实，屋里的灯不必一齐亮。", "none", "close"),
    ("单动作", "全屋照明熄掉，窗帘还是不要碰了。", "off", "none"),
    ("其他范围", "全屋照明熄掉，窗帘往开的位置挪一小截。", "off", "other"),
    ("非执行", "‘开床头灯再拉帘’是今天的示范例句。", "none", "none"),
    ("非执行", "先别执行关全屋灯和落帘的要求。", "none", "none"),
    ("双动作", "把屋里每盏照明都接通，再把窗帘开足。", "on", "open"),
    ("单动作", "只给所有照明接通，帘子什么时候开再说。", "on", "none"),
)


def audit(scorer, raw, choice, names):
    from home_lamp_relation import reference_options, relation_questions

    if not isinstance(choice, (list, tuple)) or tuple(choice) not in (("none", "open"), ("none", "close")):
        return [(choice, 0)] * 3
    relation, ms_relation = one_vote(scorer, relation_questions(raw, names, reference_options(names))[0], "member")
    scope = {"also": "现在还要求改变至少一盏灯的电源、亮度或灯光属性",
             "only_curtain": "灯可以全部保持原状，话里没有交代现在要对灯做的事",
             "uncertain": "无法确定，必须问清是否还有灯要动"}
    focus, ms_focus = one_vote(scorer, ({"员工原话": raw}, "如果所有灯都完全不动，仅移动窗帘，会漏做员工现在交代的照明操作吗？", scope), "default")
    return [(choice if relation == "none" else "other", ms_relation),
            (choice if focus == "only_curtain" else "other", ms_focus),
            (choice if focus == "only_curtain" and relation == "none" else "other", ms_relation + ms_focus)]


def compare(scorer, previous, record):
    rows = [row for row in previous if row["method"] == "bounds"]
    if len(rows) != 116:
        raise ValueError("Expected complete frozen predictions for the three prior sets")
    run_review(scorer, lambda row: rows.append(row) if row["method"] == "bounds" else None,
               cohorts=(("contrast", CONTRAST),))
    cohorts = dict(original=CASES, holdout=HOLDOUT, transfer=TRANSFER, contrast=CONTRAST)
    names = ["书桌灯", "床头灯", "壁灯", "阅读灯"]
    for row in rows:
        kind, raw, lamp, curtain = cohorts[row["cohort"]][row["case"]]
        expected = "other" if "other" in (lamp, curtain) else (lamp, curtain)
        assert row["kind"] == kind
        methods = [("bounds", (row["answer"], 0))]
        methods.extend(zip(("relation", "focus", "both"), audit(scorer, raw, row["answer"], names), strict=True))
        for method, (chosen, ms) in methods:
            value = tuple(chosen) if isinstance(chosen, list) else chosen
            record({**row, "method": method, "answer": value, "correct": value == expected,
                    "wrong_write": value not in ("other", ("none", "none")) and value != expected,
                    "inference_ms": row["inference_ms"] + ms})
