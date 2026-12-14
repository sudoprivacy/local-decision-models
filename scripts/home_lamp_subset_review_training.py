"""Generate paired exact-plan and wrong-plan examples for the final two-column lamp review."""

import json
import random

from compare_lamp_subset_review import proposals, review_question

# All names and utterances here are synthetic. Validation rooms use other names.
TRAIN_NAMES = (
    "壁洗灯",
    "墙脚灯",
    "廊边灯",
    "茶座灯",
    "门沿灯",
    "栏杆灯",
    "台沿灯",
    "柜台灯",
    "剪影灯",
    "顶排灯",
    "天井灯",
    "餐边灯",
)


def generate(held_texts, *, seed=801214, groups=80):
    rng = random.Random(seed)
    seen = set(held_texts)
    rows = []
    for index in range(groups):
        for _ in range(200):
            family, single, another = rng.sample(TRAIN_NAMES, 3)
            names = [family + "1", single, family + "2", another]
            labels = ["L1", "L2", "L3", "L4"]
            order = list(range(4))
            rng.shuffle(order)
            room = {
                "devices": [{"product_type": 3, "label": labels[i], "display_name": names[i]} for i in order]
            }
            if index % 4 == 0:
                active = [0, 2]
                named = family + "这两个"
                kept = single + "、" + another
            elif index % 4 == 1:
                active = [1, 3]
                named = single + "、" + another
                kept = family + "这一组"
            elif index % 4 == 2:
                active = rng.sample(range(4), 2)
                named = "和".join(names[i] for i in active)
                kept = "、".join(names[i] for i in range(4) if i not in active)
            else:
                protect = rng.randrange(4)
                active = [i for i in range(4) if i != protect]
                named = "、".join(names[i] for i in active)
                kept = names[protect]
            verb = rng.choice(("点亮", "开启", "关闭", "熄灭"))
            text1 = f"本次请{verb}{named}，余下的照旧。"
            text2 = f"{kept}留在目前状态，请把其余的{verb}。"
            passive = (
                rng.choice(("明早才执行这项安排：", "只是讨论这句话的含义：", "先把这项操作记在草稿："))
                + text1
            )
            if seen.isdisjoint((text1, text2, passive)):
                break
        else:
            raise ValueError("Could not generate independent synthetic utterances")
        seen.update((text1, text2, passive))
        wanted = {labels[i] for i in active}
        pool = list(proposals(room, wanted, "power"))
        (correct,) = [p for p in pool if p["want"]]
        wrong = [p for p in pool if not p["want"]]
        # Include a one-member omission, extra lamp, swap or opposite set whenever possible.
        target_names = set(correct["names"])
        near = [p for p in wrong if len(set(p["names"]) ^ target_names) == (1 if index % 2 else 2)] or wrong
        for j, (text, plan, valid) in enumerate(
            (
                (text1, correct, True),
                (text2, correct, True),
                (text1, rng.choice(near), False),
                (passive if index % 2 else text2, correct if index % 2 else rng.choice(wrong), False),
            )
        ):
            state, q, opts = review_question(text, plan, "original")
            if rng.getrandbits(1):
                state["将被操作的全部设备"] = list(reversed(state["将被操作的全部设备"]))
                state["其余会保持原状的灯"] = list(reversed(state["其余会保持原状的灯"]))
            choices = list(opts.values())
            if (index + j) % 2:
                choices.reverse()
            key = "exact" if valid else "different"
            rows.append(
                {
                    "state": json.dumps(state, ensure_ascii=False),
                    "questions": [
                        {
                            "kind": "choice",
                            "question": q,
                            "options": choices,
                            "gold": choices.index(opts[key]),
                        }
                    ],
                }
            )
    rng.shuffle(rows)
    return rows
