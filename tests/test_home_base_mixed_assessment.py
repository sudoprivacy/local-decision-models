"""Independent votes never become an execution receipt in a synthetic diagnostic."""

import importlib
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ldm.mentor import native_power, nine_wire, room_client

ROOT = Path(__file__).resolve().parents[1]


def test_masked_catalog_without_site_installer(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_bytes(room_client.catalog_bytes())
    program = """import sys
from pathlib import Path
sys.path[:0] = sys.argv[1:3]
import home_base_mixed_assessment as a
source = Path(sys.argv[3])
doc = a.provider.service.catalog(source, a.provider.service.sha(source.read_bytes()))
assert sorted(d["product_type"] for d in doc["snapshot"]["devices"]) == [3] * 4 + [6] + [7] * 2 + [13] * 4 + [138] * 2
assert 'ldm.home_setup' not in sys.modules and 'pydantic' not in sys.modules
"""
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-S",
            "-c",
            program,
            str(ROOT / "src"),
            str(ROOT / "scripts"),
            str(path),
        ],
        check=True,
        timeout=20,
    )


@pytest.mark.parametrize(
    "fault",
    [None, "not_a_scene", "other_turn", "wrong_room", "changed", "stale", "mismatch", "authorized", "third"],
)
def test_fresh_separate_calls_and_disagreement(monkeypatch, tmp_path, fault):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    exam = importlib.import_module("home_base_mixed_assessment")
    service = exam.provider.service
    source = tmp_path / "catalog.json"
    source.write_bytes(room_client.catalog_bytes())
    cat, kit = service.sha(source.read_bytes()), "d" * 64
    text = "把射灯调到60%，顺便关筒灯"
    if fault == "third":
        text += "，灯带2保持不变"
    initial = datetime.now(UTC) - timedelta(seconds=2)
    original = nine_wire.synthetic_room
    count = 0

    def sample(msg):
        nonlocal count
        row = original(msg)
        row["observed_at"] = (initial + timedelta(milliseconds=count if fault != "stale" else 0)).isoformat()
        if fault == "changed" and count:
            row["devices"][0]["state"]["power"] = True
        count += 1
        return row

    monkeypatch.setattr(nine_wire, "synthetic_room", sample)
    calls = []
    turns = []

    def score(kind, frame, raw):
        assert raw == text
        calls.append(kind)
        turns.append(frame.pop("office_turn"))
        header = dict(mode="advice", model=nine_wire.MODEL, executed=False, inference_ms=25)
        if kind == "scene.catalog":
            assert frame == exam.scene_catalog()
            return dict(
                header,
                action="delegate",
                scene_id=None,
                revision=frame["revision"] if fault != "not_a_scene" else "",
            )
        assert kind == "room.lamp_goals" and len(frame["devices"]) == 4
        return dict(
            header,
            action="clarify",
            target="clarify",
            observed_at=frame["observed_at"] if fault != "wrong_room" else "",
        )

    def pair(query):
        calls.append("pair")
        assert set(query) == {"text", "request_id", "schema", "lamps", "pair_only", "observed_at"}
        assert query["text"] == text and query["pair_only"]
        return dict(
            schema=query["schema"],
            observed_at=query["observed_at"],
            request_id="other" if fault == "other_turn" else query["request_id"],
            executed=fault == "authorized",
            review=None,
            binding=native_power._binding(query),
            evidence=dict(source="independent_pair", reason="incomplete"),
        )

    def ask(raw):
        assert raw == text
        calls.append("plan")
        query = service.packet(kit, cat, "different" if fault == "mismatch" else raw, **exam.provider.FLAGS)
        plan = dict(
            schema="home.turn.experiment.v1",
            mode="advice",
            executed=False,
            route="write",
            preserve=[],
            steps=[
                dict(operation="brightness", device="射灯", value=60),
                dict(operation="off", device="筒灯"),
            ],
            inference_ms=370,
            request_binding="a" * 64,
        )
        return query, dict(
            schema=query["schema"],
            scheduled=False,
            cloud=False,
            plan=plan,
            planner_ms=380,
            batches=1,
            scope_batches=0,
            binding=service.wire.digest([query, plan, 380, 1, 0]),
        )

    def run():
        return exam.measure(
            text, paired=True, score=score, pair=pair, ask=ask, source=source, kit=kit, catalog=cat
        )

    if fault == "third":
        record = run()
        assert calls == ["scene.catalog", "room.lamp_goals", "plan"]
        assert record["schema"] == "home.synthetic.outside-pair.v1"
        assert record["pair_request"] is record["pair_reply"] is None
        assert "pair" not in record["timings_ms"]
        assert record["plan_reply"]["evidence"]["reason"] == "ineligible"
        assert record["worker"]["packet"]["text"] == text
        return
    if fault:
        with pytest.raises(ValueError):
            run()
        assert ("plan" in calls) == (fault == "mismatch")
        return
    record = run()
    assert calls == ["scene.catalog", "room.lamp_goals", "pair", "plan"]
    assert len(set(turns)) == 1 and len(turns[0]) == 32
    assert record["pair_request"]["request_id"] != record["plan_request"]["request_id"]
    assert record["pair_reply"]["evidence"]["reason"] == "incomplete"
    assert len(record["plan_reply"]["evidence"]["steps"]) == 2
    assert all(record[k]["executed"] is False for k in ("vote", "decision", "pair_reply", "plan_reply"))
    assert json.loads(json.dumps(record)) == record
