"""Exercise the trained worker's real socket request handler without loading CUDA."""
import json
from pathlib import Path
import socket
import sys
from threading import Thread
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_trained_group_review import GroupReviewHandler, load_review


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


def test_review_graph_is_opt_in_and_validated_before_serving(tmp_path, monkeypatch):
    manifest = tmp_path / "training.json"
    manifest.write_text(json.dumps({"checkpoint": "fixture", "candidate": dict.fromkeys(
        ["adapter_model.safetensors", "adapter_config.json", "scoring_head.safetensors"], "ok",
    )}))
    model = object()
    engine = SimpleNamespace(model=model, template=SimpleNamespace())
    seen = []
    deps = {
        "safetensors.torch": dict(load_file=lambda *a, **k: {}),
        "swift.model.decision_head": dict(
            get_scoring_head=lambda m: object(), maybe_load_trained_scoring_head=lambda *a: True,
        ),
        "home_joint_swift_plugin": dict(MODEL_TYPE="fixture", JointEngine=object),
        "home_target_score": dict(digest=lambda path: "ok", load_engine=lambda *a, **k: engine),
        "family_context": dict(with_family_context=object()),
        "score_power_polarity": dict(score_polarity_group=object()),
        "home_prefill_graph": dict(enable_prefill_graph=seen.append),
    }
    for name, contents in deps.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**contents))
    args = (tmp_path, manifest, tmp_path / "readout", "ok")
    assert callable(load_review(*args))
    assert seen == []
    with pytest.raises(ValueError, match="digest"):
        load_review(*args[:-1], "bad", prefill_graph=True)
    assert seen == []
    assert callable(load_review(*args, prefill_graph=True))
    assert seen == [model]

    def unsupported(_model):
        raise ValueError("unsupported kernel")

    monkeypatch.setattr(sys.modules["home_prefill_graph"], "enable_prefill_graph", unsupported)
    with pytest.raises(ValueError, match="unsupported kernel"):
        load_review(*args, prefill_graph=True)
