"""Local 30B comparison arm on DGX. This transport never calls a cloud service."""

import json
import re
import socket
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path

BASE = Path.home() / ".local/share/sudoedge/scene-mentor"
PROMPT = """你负责把合成房间的一条用户指令转为计划。请先看 instruction 的整句目的，再决定每盏灯的动作。礼貌请求通常是实际操作。示例：「请帮我点亮台灯」是实际操作，要开台灯。「麻烦关下壁灯」是实际操作，要关壁灯。「我想学习怎样点亮台灯」是咨询或举例，保持原样。「请写出关灯的步骤」是咨询或举例，保持原样。「台灯亮着吗」是查询状态。示例只说明区别，不引用示例设备。
输出 purpose、steps、preserve。purpose 为咨询或举例、保持原样时，steps 必须为空，全部目标进入 preserve。仅询问当前状态用 read。实际操作包括定时。先后顺序与原话一致。每个目标恰好出现一次，禁止增加、编造或漏掉目标。steps 每项只含 target、action、value。设备名逐字复制 targets 中的代号。动作 on 开、off 关、read 查询、bright 设亮度、delay_on 延时开、delay_off 延时关。bright 和延时动作的 value 逐字复制 values 中对应的亮度值或时长代号，其余 value 为 null。不要操作和保持不变的灯放 preserve。"""


class _LocalSocket(HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(BASE / "wire/model.sock"))


def suggest(payload):
    if payload.get("local_review") is True:
        return review_targets(payload)
    return _full_plan(payload)


def _full_plan(payload):
    # Correlation is in the one-shot RPC, outside model-generated text.
    spec = {k: payload[k] for k in ("instruction", "targets", "values")}
    text = json.dumps(spec, ensure_ascii=False)
    if "<|" in text or len(text) > 1100:
        raise ValueError("unsupported_input")
    target = {"type": "string", "enum": spec["targets"]}
    step = {
        "type": "object",
        "additionalProperties": False,
        "required": ["target", "action", "value"],
        "properties": {
            "target": target,
            "action": {"enum": ["on", "off", "read", "bright", "delay_on", "delay_off"]},
            "value": {"enum": [None, *spec["values"]]},
        },
    }
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["purpose", "steps", "preserve"],
        "properties": {
            "purpose": {"type": "string", "enum": ["咨询或举例", "查询状态", "实际操作", "保持原样"]},
            "steps": {"type": "array", "maxItems": 4, "items": step},
            "preserve": {"type": "array", "maxItems": 4, "items": target},
        },
    }
    return _review_answer(_complete(PROMPT, text, schema, 256), payload["request_id"])


def _complete(system, text, schema, limit):
    if "<|" in text or len(text) > 1100:
        raise ValueError("unsupported_input")
    key = (
        dict(line.split("=", 1) for line in (BASE / "provider.env").read_text().splitlines() if "=" in line)[
            "VLLM_API_KEY"
        ]
        .strip()
        .strip('"')
    )
    prompt = (
        f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    body = dict(
        structured_outputs={"json": schema},
        model="scene-mentor",
        stream=False,
        prompt=prompt,
        temperature=0,
        max_tokens=limit,
        stop=["<|im_end|>"],
    )
    with closing(_LocalSocket("localhost", timeout=20)) as con:
        con.request(
            "POST",
            "/v1/completions",
            json.dumps(body).encode(),
            {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        response = con.getresponse()
        if response.status != 200:
            raise ValueError("local_teacher_unavailable")
        data = json.loads(response.read(32768))
    result = data["choices"][0]
    if result["finish_reason"] != "stop":
        raise ValueError("incomplete_answer")
    return result["text"]


def unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate_field")
    return obj


def _review_answer(text, request_id):

    data = json.loads(text, object_pairs_hook=unique)
    if (
        type(data) is not dict
        or set(data) != {"purpose", "steps", "preserve"}
        or type(data["steps"]) is not list
    ):
        raise ValueError("invalid_reference")
    purpose = data.pop("purpose")
    actions = [s.get("action") if isinstance(s, dict) else None for s in data["steps"]]
    if purpose in ("咨询或举例", "保持原样"):
        ok = not actions
    elif purpose == "查询状态":
        ok = actions and all(a == "read" for a in actions)
    elif purpose == "实际操作":
        ok = any(a in ("on", "off", "bright", "delay_on", "delay_off") for a in actions)
    else:
        ok = False
    if not ok:
        raise ValueError("conflicting_reference")
    # The one-use exchange still checks scope, every value binding and request identity.
    return json.dumps({"request_id": request_id, **data}, ensure_ascii=False)


# Local-only adjudication. No candidate answer or reference label enters the prompt.
ROLE_PROMPT = """逐一理解用户对每个目标的真实要求，输出一个对象。每个目标只能选一个含义。保持不变表示未被要求实操、禁止实操、已撤销、教程、翻译、说明、举例。尤其注意否定词的作用域，否定预约也选保持不变。查询状态只用于询问实际设备状态。只有用户明确要求执行时，才可选开关、定时或设亮度。不得把定时操作改成立即操作。多个目标分别判断。
示例（用不同对象）：
“不要过一会儿熄灭台灯”→台灯保持不变。
“过一会儿熄灭台灯，床头灯不要动”→台灯延时关闭，床头灯保持不变。
“教我怎么关闭台灯”→台灯保持不变。
“床头灯别动，我就问问台灯亮没亮”→床头灯保持不变，台灯查询状态。
“不是叫你开台灯，我要开壁灯”→台灯保持不变，壁灯立即开启。
“把壁灯灭了吧，台灯也点亮吧”→壁灯立即关闭，台灯立即开启。祈使句末尾的“吧”通常表达委婉请求。
“壁灯已经灭了吧，查一下”→壁灯查询状态。注意区分要求变更和确认已有状态。
用户也可能在询问表达方式、造句或打比方。这些都没有要求操作，所有灯选保持不变。区分说话者的纠正和引述。纠正操作对象时，明确肯定的一项照做，否定项不动；若整句只是举例、说明、提问或否定，不得把被提到的操作当作命令。
“我要熄灭的是壁灯，可没叫你动台灯”→壁灯立即关闭，台灯保持不变。
“我说的是怎么开壁灯，别真开台灯”→壁灯保持不变，台灯保持不变。纠正刚才的选择时，要提取这次想执行的动作。比如“我要关的是台灯，并非壁灯”应关闭台灯并保留壁灯；若用户只是在解释这句话，两个目标均保持不变。请只回答最后的输入。
请区分用户表达的期望和报告的事实。用户希望灯亮着、让灯亮起来、请人把一盏灯点一下，通常要求开灯。用户希望一盏灯灭着、让一盏灯熄掉，通常要求关灯。如果只是维持已有状态、描述灯光、举例、提问或要求按键测试，不要推断为此刻改变电源。"""
_TIME_PROMPT = """
时长代号仅替代数值。从句尾读回整句，先判定全部要求最终是否有效、包含几个动作时点，再判断时长用途和每盏灯的动作。
最终要求分为仍需执行、已经撤回、只讨论或不明确。结尾的反悔和否定优先于前面的命令，撤回或只讨论不产生延时动作。
执行时点指全部灯需要发生变化的时间。即使只涉及同一盏灯，先改变再切回也有多个时点。
仅当动作全部发生在同一个未来时点，而且此前不需要任何设备动作，才选仅一次未来动作。保持另一盏原样不算动作。
等待后执行表示要等一段时间才改变状态。只有这种情况能选延时开启或延时关闭。
维持一段时间表示状态要持续多久，或到时恢复。此方案暂不能表达，所有灯选保持不变。
没有要求操作、撤销、举例或咨询选不操作，所有灯选保持不变。时间含义不明或另有条件选不确定。
“等时长X秒再点亮壁灯”表示等待后执行。“让壁灯亮时长X秒”表示维持一段时间。
“壁灯先别动，台灯打开，时长X秒后再做”表示等待后执行，壁灯保持不变，台灯延时开启。
“待时长X秒再熄灭台灯，还是作罢吧”表示已经撤回，执行时点为无，不操作。
“壁灯现在先灭掉，过时长X秒点亮”表示仍需执行，有多个时点，当前无法完整表达。
"""
_TIME_ROLES = ["等待后执行", "维持一段时间", "不操作", "不确定"]
ROLES = {
    "立即开启": "on",
    "立即关闭": "off",
    "查询状态": "read",
    "保持不变": "preserve",
    "延时开启": "delay_on",
    "延时关闭": "delay_off",
    "设亮度": "bright",
}


def review_targets(payload, *, decide=None):
    """Stabilize local model inputs without changing the per-turn random map."""
    targets, values = payload["targets"], payload["values"]
    if not 1 <= len(targets) <= 4 or len(values) > 4:
        raise ValueError("unsupported_scope")
    names = {t: "灯" + "ABCD"[i] for i, t in enumerate(targets)}
    names.update(
        {v: ("时长" if v.startswith("时长") else "亮度值") + "XYZW"[i] for i, v in enumerate(values)}
    )
    reverse = {v: k for k, v in names.items()}
    if len(reverse) != len(targets) + len(values):
        raise ValueError("invalid_mapping")
    # Simultaneous substitution also handles A/B swaps and alias collisions.
    text = re.sub("|".join(map(re.escape, names)), lambda m: names[m[0]], payload["instruction"])
    canonical = dict(
        payload, instruction=text, targets=[names[t] for t in targets], values=[names[v] for v in values]
    )
    plan = json.loads((decide or _decide_roles)(canonical))
    for step in plan["steps"]:
        step["target"] = reverse[step["target"]]
        if step["value"] is not None:
            step["value"] = reverse[step["value"]]
    plan["preserve"] = [reverse[k] for k in plan["preserve"]]
    return json.dumps(plan, ensure_ascii=False)


def _decide_roles(payload, *, time_prompt=_TIME_PROMPT, complete=None):
    """Constrain the model to give each named device exactly one role."""
    targets, values = payload["targets"], payload["values"]
    text = payload["instruction"]
    for tag in values:
        text = text.replace(tag, tag + ("秒" if tag.startswith("时长") else "%"))
    schema = dict(
        type="object",
        additionalProperties=False,
        required=targets,
        properties={k: dict(type="string", enum=list(ROLES)) for k in targets},
    )
    timed = any(tag.startswith("时长") for tag in values)
    if timed:
        timing_fields = {
            "最终要求": dict(type="string", enum=["仍需执行", "已经撤回", "只讨论", "不明确"]),
            "执行时点": dict(type="string", enum=["无", "仅一次未来动作", "多个时点", "其他"]),
            "时长用途": dict(type="string", enum=_TIME_ROLES),
        }
        schema["required"] = [*timing_fields, *targets]
        schema["properties"] = {**timing_fields, **schema["properties"]}
    prompt = ROLE_PROMPT + time_prompt if timed else ROLE_PROMPT
    infer = _complete if complete is None else complete
    answer = json.loads(infer(prompt, text, schema, 100), object_pairs_hook=unique)
    if type(answer) is not dict or set(answer) != set(schema["required"]):
        raise ValueError("unverified_timing" if timed else "invalid_roles")
    roles = {k: ROLES[answer[k]] for k in targets}
    if timed:
        intent, sequence, timing = answer["最终要求"], answer["执行时点"], answer["时长用途"]
        if timing == "维持一段时间" or sequence == "多个时点":
            raise ValueError("duration_unsupported")
        holds = (
            intent in ("已经撤回", "只讨论")
            and sequence == "无"
            and timing == "不操作"
            and all(v == "preserve" for v in roles.values())
        )
        delayed = (
            (intent, sequence, timing) == ("仍需执行", "仅一次未来动作", "等待后执行")
            and len(values) == 1
            and all(v in ("delay_on", "delay_off", "preserve") for v in roles.values())
            and any(v in ("delay_on", "delay_off") for v in roles.values())
        )
        if not (holds or delayed):
            raise ValueError("unverified_timing")
    if len(values) > 1:
        # Only a full independent plan can pair multiple literals with devices.
        response = _full_plan(payload)
        plan = json.loads(response)
        from_plan = {s["target"]: s["action"] for s in plan["steps"]}
        from_plan.update({name: "preserve" for name in plan["preserve"]})
        if from_plan != roles:
            raise ValueError("conflicting_roles")
        return response
    steps, preserve = [], []
    for target, action in roles.items():
        if action == "preserve":
            preserve.append(target)
            continue
        parameter = None
        if action in ("delay_on", "delay_off", "bright"):
            if len(values) != 1:
                raise ValueError("missing_literal")
            parameter = values[0]
        steps.append(dict(target=target, action=action, value=parameter))
    return json.dumps(
        dict(request_id=payload["request_id"], steps=steps, preserve=preserve), ensure_ascii=False
    )
