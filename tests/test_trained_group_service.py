"""Exercise the trained worker's real socket request handler without loading CUDA."""
import json
from pathlib import Path
import socket
import sys
from threading import Thread
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_trained_group_review import GroupReviewHandler


def exchange(req):
    seen = []
    def review(frame, text):
        seen.append(text)
        return {"observed_at": frame["observed_at"], "executed": False}
    a, b = socket.socketpair()
    with a, b:
        th = Thread(target=GroupReviewHandler, args=(b, None, SimpleNamespace(review=review)))
        th.start()
        a.sendall(json.dumps(req, ensure_ascii=False).encode() + b"\n")
        with a.makefile("rb") as stream:
            answer = json.loads(stream.readline())
        th.join(1)
        assert not th.is_alive()
    return answer, seen


def test_worker_preserves_text_and_requires_an_independent_inventory():
    frame = {"observed_at": "2026-12-15T07:00:00+08:00",
             "lamps": [{"name": "门灯", "label": "L1"}, {"name": "台灯", "label": "L2"}]}
    raw = "  所有灯都别打开。  "
    assert exchange({"observation": frame, "text": raw}) == (
        {"observed_at": frame["observed_at"], "executed": False}, [raw])
    for req in ({"observation": frame, "text": raw, "plan": "off"},
                {"observation": {**frame, "observed_at": "2026-12-15"}, "text": raw},
                {"observation": {**frame, "lamps": frame["lamps"] * 2}, "text": raw}):
        assert exchange(req) == ({"error": "group_review_unavailable"}, [])
