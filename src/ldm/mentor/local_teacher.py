"""Local 30B comparison arm on DGX. This transport never calls a cloud service."""

import json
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
    # Correlation is in the one-shot RPC, outside model-generated text.
    spec = {k: payload[k] for k in ("instruction", "targets", "values")}
    text = json.dumps(spec, ensure_ascii=False)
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
        f"<|im_start|>system\n{PROMPT}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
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
    body = dict(
        structured_outputs={"json": schema},
        model="scene-mentor",
        stream=False,
        prompt=prompt,
        temperature=0,
        max_tokens=256,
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
    return _review_answer(result["text"], payload["request_id"])


def _review_answer(text, request_id):
    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("duplicate_field")
        return obj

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
