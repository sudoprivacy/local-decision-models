"""Compare a joint contact-address question with separate device, output, direction and scope questions."""

import argparse
import hashlib
import json
from pathlib import Path

from check_home_contact_request import cases, test_room, wide_cases, wide_room
from home_contact_request import contact_decision, contact_request_questions


def factor_questions(text, devices):
    contacts = [d for d in devices if d["product_type"] in (7, 13)]
    inventory = {
        d["label"]: (d.get("display_name", d["label"]), sorted(map(int, d["state"]["channel_power"])))
        for d in contacts
    }
    if len(inventory) != len(contacts) or not 1 <= len(contacts) <= 13:
        raise ValueError("expected a finite set of unique registered contact devices")
    state = {"员工原话": text, "设备编号、别名和已安装路号": inventory}
    targets = {label: f"{name}（{label}）" for label, (name, _) in inventory.items()}
    targets[None] = "未明确指定一台登记设备"
    channels = {n: f"该设备的第 {n} 路输出" for n in sorted({n for _, ports in inventory.values() for n in ports})}
    channels[None] = "没有唯一指定要动的输出路号"
    directions = {True: "闭合触点，接通这一输出", False: "断开触点，切断这一输出", None: "没有提出明确的即时切换方向"}
    scope = {
        "single": "现在只执行一个明确触点动作，其余设备可以保持不变",
        "multiple": "同时要求改变其他路或其他设备，只动一路会漏掉指令",
        "clarify": "要动哪台、哪一路或往哪个方向还需要确认",
        "other": "当前无需切换触点，包括查询、禁止操作、教程和未来的计划",
    }
    return [
        (state, "原话中要求改变的那台设备是哪台？别名和编号指同一台。", targets),
        (state, "员工要求改变该设备的哪个输出？注意区分要改的路和要求保持原样的路。", channels),
        (state, "员工对该路输出明确要求的目标通断状态是什么？", directions),
        (state, "哪种处理方式完整满足这句原话？", scope),
    ]


def factor_decision(devices, parts):
    device, channel, direction, scope = parts
    if scope != "single":
        return scope if scope in ("multiple", "other", "clarify") else "clarify"
    row = next((r for r in devices if r["label"] == device), None)
    if (row is None or type(channel) is not int or type(direction) is not bool
            or str(channel) not in row["state"]["channel_power"]):
        return "clarify"
    return device, channel, direction


def extra_cases():
    return [
        ("门旁的前门单键，把唯一的输出合上，现在就做。", ("开关面板1", 1, True)),
        ("后门单键的一路断开，会议室那些不用管。", ("开关面板2", 1, False)),
        ("会议双键甲上面那两个触点，只接第二个。", ("开关面板3", 2, True)),
        ("只碰会议双键乙。让它第一路从接通变断开。", ("开关面板4", 1, False)),
        ("机柜输出甲的二号先别动，接通的是一号。", ("双路继电器1", 1, True)),
        ("能帮我把机柜输出乙的第二个输出切断吗？", ("双路继电器2", 2, False)),
        ("把机柜输出的第二个触点打开。", "clarify"),
        ("我没说是哪一个，先给第二路合上。", "clarify"),
        ("会议双键乙，按原样放着。告诉我如果要合第二个该怎么说。", "other"),
        ("把后门单键的第一路切断留作明天的规则。", "other"),
        ("会议双键甲的两个输出，一个接通一个断开。", "multiple"),
        ("请将机柜输出甲二号切断，再把窗帘合上。", "multiple"),
    ]


def main():
    from home_target_score import load_engine, option_probabilities, score_option_rows

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--field-fixture", type=Path, help="Private frozen device rows and scripted requests")
    parser.add_argument("--only-field", action="store_true")
    args = parser.parse_args()
    if args.only_field and args.field_fixture is None:
        parser.error("--only-field requires a frozen --field-fixture")
    engine = load_engine(args.model, args.adapter)
    engine.template.truncation_strategy = "raise"
    engine.max_batch_size = 4
    suite = cases() + wide_cases() + [("additional", text, expected) for text, expected in extra_cases()]
    rooms = {"previous": test_room(), "new": test_room(), "wide": wide_room(), "additional": wide_room()}
    if args.field_fixture:
        field = json.loads(args.field_fixture.read_bytes())
        rooms["field"] = field["devices"]
        if args.only_field:
            suite = []
        suite.extend(("field", raw, tuple(wanted) if isinstance(wanted, list) else wanted)
                     for raw, wanted in field["cases"])
    if len({(split, text) for split, text, _ in suite}) != len(suite):
        raise ValueError("duplicate requests in the frozen evaluation")
    with args.output.open("x", encoding="utf-8") as output:
        for split, text, expected in suite:
            devices = rooms[split]
            for method, questions in (("joint_address", contact_request_questions), ("factors", factor_questions)):
                for reverse in (False, True):
                    specs = questions(text, devices)
                    orders = [list(reversed(opts)) if reverse else list(opts) for _, _, opts in specs]
                    frames = [(state, {"question": q, "options": [opts[k] for k in order]})
                              for (state, q, opts), order in zip(specs, orders, strict=True)]
                    responses, elapsed = score_option_rows(engine, frames)
                    answers = []
                    for order, response in zip(orders, responses, strict=True):
                        probs = option_probabilities(response)
                        if len(probs) != len(order) or abs(sum(probs) - 1) > 1e-4:
                            raise ValueError("incomplete model scores")
                        answers.append(order[probs.index(max(probs))] if probs.count(max(probs)) == 1 else None)
                    if method == "joint_address":
                        actual = contact_decision(*answers) if answers[0] is not None else "clarify"
                    else:
                        actual = factor_decision(devices, answers)
                    record = dict(split=split, case=hashlib.sha256(text.encode()).hexdigest(), method=method,
                                  reverse=reverse, expected=expected, actual=actual, choices=answers, ms=elapsed)
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    output.flush()


if __name__ == "__main__":
    main()
