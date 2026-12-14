"""Replay scheduling utterances through the room scorer. The only destination is its advice socket."""

import argparse
import hashlib
import http.client
import json
import socket
import sys
from pathlib import Path


class ScoreConnection(http.client.HTTPConnection):
    def __init__(self, socket_path):
        super().__init__("local", timeout=55)
        self.socket_path = socket_path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.socket_path)


def score_route(conn, key, room, case):
    scene_data = json.dumps(case["scenes"], ensure_ascii=False, sort_keys=True).encode()
    catalog = {"scenes": case["scenes"], "revision": hashlib.sha256(scene_data).hexdigest()}
    frame = {"room_schema": "v4", "room": room, "catalog": catalog}
    messages = [
        {"role": "system", "content": "residential.room.with_scenes.v1\n" + json.dumps(frame, ensure_ascii=False)},
        {"role": "user", "content": case["text"]},
    ]
    body = {"model": "home-decision-9b", "messages": messages}
    conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                 {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    response = conn.getresponse()
    if response.status != 200:
        raise ValueError(f"room scorer HTTP {response.status}")
    answer = json.load(response)
    advice = json.loads(answer["choices"][0]["message"]["content"])
    if (advice.get("model") != body["model"] or advice.get("mode") != "advice"
            or advice.get("executed") is not False or advice.get("observed_at") != room["observed_at"]
            or not isinstance(advice.get("action"), str) or type(advice.get("inference_ms")) is not int):
        raise ValueError("room advice did not match the submitted frame")
    return {"id": case["id"], "action": advice["action"], "target": advice["target"],
            "inference_ms": advice["inference_ms"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    args = parser.parse_args()
    key = args.key_file.read_text().strip()
    fixture = json.load(sys.stdin)
    for case in fixture["cases"]:
        conn = ScoreConnection(args.socket)
        try:
            print(json.dumps(score_route(conn, key, fixture["room"], case), ensure_ascii=True), flush=True)
        finally:
            conn.close()


if __name__ == "__main__":
    main()
