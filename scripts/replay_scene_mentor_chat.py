"""Replay frozen synthetic scheduling messages against an isolated OpenAI-compatible mentor.

Reads a JSON object with tools and rows (id, messages) from stdin. The server must
be on this container's loopback. Output excludes generated reasoning and prose.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:8019"


def replay(row, tools):
    body = {"model": "scene-mentor", "messages": row["messages"], "tools": tools,
            "tool_choice": "auto", "temperature": 0, "max_tokens": 2000}
    request = Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    started = time.monotonic()
    try:
        with urlopen(request, timeout=430) as response:
            completion = json.load(response)
        choice = completion["choices"][0]
        calls = [{"type": c["type"], "function": c["function"]}
                 for c in choice["message"].get("tool_calls") or []]
        return {"id": row["id"], "calls": calls, "finish": choice["finish_reason"],
                "completion_tokens": completion["usage"]["completion_tokens"],
                "ms": round(1000 * (time.monotonic() - started))}
    except Exception as exc:
        return {"id": row["id"], "error": type(exc).__name__}


def main():
    packet = json.load(sys.stdin)
    deadline = time.monotonic() + 420
    while True:
        try:
            with urlopen(BASE + "/health", timeout=4) as response:
                if response.status == 200:
                    break
        except OSError:
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError("isolated server did not become ready")
        time.sleep(3)
    with ThreadPoolExecutor(max_workers=8) as workers:
        for result in workers.map(lambda row: replay(row, packet["tools"]), packet["rows"]):
            print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
