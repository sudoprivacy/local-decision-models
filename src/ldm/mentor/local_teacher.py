"""Local 30B comparison arm on DGX. This transport never calls a cloud service."""

import json
import socket
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path

BASE = Path.home() / ".local/share/sudoedge/scene-mentor"
PROMPT = """按输入中的instruction输出一个计划。只输出一行JSON，格式为{"steps":[{"target":"灯A","action":"on","value":null}],"preserve":[]}。每台设备必须原样引用targets中的代号且只出现一次。动作限定on开、off关、read查询、bright设亮度、delay_on延时开、delay_off延时关。bright或延时动作的value必须原样引用values中相应的亮度值或时长代号，其他动作的value只能为null。保持不变、被否定的设备都列入preserve。只是否定或写说明时steps为空，所有设备放入preserve。不要忽略第二台设备。"""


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
    body = dict(
        model="scene-mentor", stream=False, prompt=prompt, temperature=0, max_tokens=256, stop=["<|im_end|>"]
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
    # Preserve the original JSON, including duplicate keys, for the strict decoder.
    raw = result["text"].strip()
    if not raw.startswith("{") or not raw.endswith("}"):
        raise ValueError("malformed_answer")
    return '{"request_id":' + json.dumps(payload["request_id"]) + "," + raw[1:]
